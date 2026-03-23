import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import cm

import torch
import torch.nn as nn
import torch.optim as optim
import torch.jit as jit

from math import floor, ceil
import numbers

from time import perf_counter

from .utils import transform_to_reference
from .utils import construct_matrices
from .utils import interpolate2D
from .utils import make_weights

from .utils import make_T_1D, make_K_1D
from .utils import interpolate_curve

from .vols import VolatilityPoly, VolatilityFD, VolatilityChebPoly


class Solver(nn.Module):
    def __init__(self, vol, S0, T_ref, K_ref, C_ref, num_T, num_K, r=0., q=0., scheme_type='CrankNicolson', log_moneyness=False, dtype=torch.float32):
        super().__init__()
        
        self.dtype = dtype
        
        self.S0 = torch.tensor(S0, dtype=dtype)
        self.T_ref = torch.tensor(T_ref, dtype=dtype)
        self.K_ref = torch.tensor(K_ref, dtype=dtype)
        self.C_ref = torch.tensor(C_ref, dtype=dtype)
        
        if log_moneyness:
            self.K_ref = torch.log(self.K_ref / self.S0)
            self.S0 = 0.
        self.S0_original = S0
        
        self.T_1D = make_T_1D(self.T_ref, num_T, max_T=None, dtype=dtype) # TODO vary max_T
        # self.T_1D = torch.linspace(0.0, torch.max(self.T_ref), num_T, dtype=dtype)
        if not log_moneyness:
            min_K = 0.
            max_K = 3.0*torch.max(self.K_ref)
        else:
            min_K = -5.0 # TODO add nonuniform mesh
            max_K =  5.0 # TODO add nonuniform mesh
        # min_K = torch.min(self.K_ref)
        # max_K = torch.max(self.K_ref)
        self.K_1D = make_K_1D(self.S0, self.K_ref, num_K, min_K=min_K, max_K=max_K, dtype=dtype) # TODO vary max_K
        
        # PUT option
        if not log_moneyness:
            self.C_1D_init = torch.where(self.S0 > self.K_1D, self.S0 - self.K_1D, 0.)
        else:
            self.C_1D_init = torch.where(1. > torch.exp(self.K_1D), self.S0_original - self.S0_original * torch.exp(self.K_1D), 0.)
            
        self.T_2D, self.K_2D = torch.meshgrid(self.T_1D, self.K_1D, indexing='ij')
        
        self.num_T = self.T_1D.size()[0]
        self.num_K = self.K_1D.size()[0]
        
        if r is None:
            self.r = lambda t: 0. * torch.ones_like(t)
        elif isinstance(r, numbers.Number):
            self.r = lambda t: r * torch.ones_like(t)
        elif hasattr(r, '__call__'):
            self.r = r
        else:
            raise TypeError("what is r?")
        
        if q is None:
            self.q = lambda t: 0. * torch.ones_like(t)
        elif isinstance(q, numbers.Number):
            self.q = lambda t: q * torch.ones_like(t)
        elif hasattr(q, '__call__'):
            self.q = q
        else:
            raise TypeError("what is q?")
        
        # plot data (important)
        T_unique = np.unique(self.T_ref)
        for i in range(len(T_unique)):
            plt.plot(self.K_ref[self.T_ref == T_unique[i]], self.C_ref[self.T_ref == T_unique[i]], '-', label="T = {:.3f}".format(T_unique[i]))
        plt.plot(self.K_1D, self.C_1D_init, 'k--', label='init')
        plt.plot(min_K, self.S0_original, 'ko')
        plt.plot(max_K, 0., 'ko')
        plt.legend()
        plt.xlabel('K')
        plt.ylabel('C')
        plt.show()
        
        self.vol = vol
        self.vol.initialize_grid(self.T_1D, self.K_1D)        
        self.vol.coeffs = nn.Parameter(self.vol.coeffs, requires_grad=True)
        
        self.scheme_type = scheme_type
        if self.scheme_type not in ['IE', 'CN', 'EE']:
            raise ValueError("Scheme type is incorrect try 'IE', 'CN', 'EE'")
        
        self.log_moneyness = log_moneyness
        
        self.Identity, self.Nabla, self.Laplace = construct_matrices(self.K_1D)
        self.I = torch.diag(torch.ones(self.num_K, dtype=dtype), 0)
        
        if not log_moneyness:
            self.K_1D_squared = self.K_1D ** 2
            
        if not log_moneyness:
            self.axis_name = 'Strike'
        else:
            self.axis_name = 'Log-Moneyness'
            
    def construct_A(self, sigma_slice, r, q):
        if not self.log_moneyness:
            A = torch.diag(.5 * sigma_slice ** 2 * self.K_1D_squared) @ self.Laplace - torch.diag((r - q) * self.K_1D) @ self.Nabla - q * self.Identity
        else:
            A = torch.diag(.5 * sigma_slice ** 2) @ (self.Laplace - self.Nabla) - (r - q) * self.Nabla - q * self.Identity
        return A
        
    def forward(self):
        self.sigma_grid = self.vol()
        A = self.construct_A(self.sigma_grid[0, :], self.r(self.T_1D[0]), self.q(self.T_1D[0]))
        C_grid = torch.empty((self.num_T, self.num_K), dtype=self.dtype)
        C_1D = self.C_1D_init[:]
        C_grid[0, :] = C_1D[:]
        for i in torch.arange(1, self.num_T):
            delta_t = self.T_1D[i] - self.T_1D[i - 1]
            A_next = self.construct_A(self.sigma_grid[i, :], self.r(self.T_1D[i]), self.q(self.T_1D[i]))
            if self.scheme_type == 'IE':
                F = self.I - delta_t * A_next
                # F[0, :] = 0.
                # F[0, 0] = 1.
                # F[-1,  :] = 0.
                # F[-1, -1] = 1.
                mask = torch.ones_like(C_1D)
                # mask[0] = torch.exp(-self.q[i] * delta_t)
                C_1D_next = torch.linalg.solve(F, mask * C_1D)
            elif self.scheme_type == 'CN':
                R = (self.I + .5 * delta_t * A) @ C_1D
                F =  self.I - .5 * delta_t * A_next
                C_1D_next = torch.linalg.solve(F, R)
            elif self.scheme_type == 'EE':
                C_1D_next = (self.I + delta_t * A) @ C_1D
            C_grid[i, :] = C_1D_next
            A = A_next # TODO inplace ?
            C_1D = C_1D_next # TODO inplace ?
        return C_grid
            
    def optimize(self, opt_steps, regularization_parameter, line_search=False, weighted=False, verbose=False):
        assert self.T_1D.is_contiguous() and self.K_1D.is_contiguous()
        
        optimizer = optim.LBFGS(self.parameters(), line_search_fn='strong_wolfe' if line_search else None)
        
        if weighted:
            weights = make_weights(self.T_ref, self.K_ref, self.S0)
        else:
            weights = 1.0
        
        def closure():
            optimizer.zero_grad()
            
            C_grid = self()
            C_pred = interpolate2D(self.T_1D, self.K_1D, C_grid, self.T_ref, self.K_ref)
            loss_price = torch.sum(((C_pred - self.C_ref) * weights) ** 2) / self.C_ref.numel()
            
            dsigma_dt, dsigma_dt2, dsigma_dk, d2sigma_dk2, dsigma_dtk = self.vol.partial_derivatives()
            
            loss_mixed = torch.sum(dsigma_dt2 ** 2 + 2. * dsigma_dtk ** 2 + d2sigma_dk2 ** 2) / dsigma_dtk.numel()
            loss_neg = torch.sum(torch.where(self.sigma_grid < 0., -self.sigma_grid, 0.) ** 2) / self.sigma_grid.numel()
            # loss_coeffs = torch.sum(self.vol.coeffs ** 2) / self.vol.coeffs.numel()
            # loss_value  = torch.sum(self.sigma_grid ** 2) / self.sigma_grid.numel()
            # loss_t = torch.sum(torch.where(dsigma_dt < 0., -dsigma_dt, 0.) ** 2) / dsigma_dt.numel()
            
            # w = self.sigma_grid ** 2 * self.T_2D
            
            # dw_dt = self.sigma_grid ** 2 + self.T_2D * (2. * self.sigma_grid * dsigma_dt)
            # loss_4 = torch.sum(torch.where(dw_dt < 0., dw_dt, 0.) ** 2)
            # print('loss calendar', loss_4.detach().numpy())
            
            # dw_dk = 2. * self.T_2D * self.sigma_grid * dsigma_dk
            # d2w_dk2 = 2. * self.T_2D * (dsigma_dk ** 2 + self.sigma_grid * d2sigma_dk2)
            # g = (1. - (self.K_2D * dw_dk) / (2. * w)) ** 2 - (dw_dk ** 2 / 4.) * (1. / w + 1. / 4.) + d2w_dk2 / 2.
            # g = g[1:, :]
            # loss_4 = torch.sum(torch.where(g < 0., g, 0.) ** 2)
            
            # fig, axs = plt.subplots(1, 3, figsize=(20, 8))
            # axs[0].imshow(dsigma_dt.detach())
            # axs[1].imshow(dsigma_dk.detach())
            # axs[2].imshow(d2sigma_dk2.detach())
            # plt.show()
            
            if verbose:
                print('loss price   ', loss_price.detach().numpy())
                print('loss mixed   ', loss_mixed.detach().numpy())
                print('loss negative', loss_neg.detach().numpy())
                # print('loss coeffs  ', loss_coeffs.detach().numpy())
                # print('loss value   ', loss_value.detach().numpy())
            
            loss = loss_price + regularization_parameter * loss_mixed + regularization_parameter * loss_neg #+ 1e-2 * loss_coeffs + 1e-2 * loss_value + 1 * loss_t
            loss.backward()
            return loss
        
        train_losses = []
    
        runtime = perf_counter()
        
        for it in range(opt_steps):
            train_loss = optimizer.step(closure).detach()
            print("step {}, train loss={}".format(it, train_loss.numpy()))
            train_losses.append(train_loss.item())
            
        with torch.no_grad():
            C_grid = self()
            loss = torch.sqrt(torch.sum(((interpolate2D(self.T_1D, self.K_1D, C_grid, self.T_ref, self.K_ref) - self.C_ref) * weights) ** 2))
            
        runtime = perf_counter() - runtime
        
        if verbose:
            plt.figure(figsize=(12, 7))
            plt.semilogy(train_losses)
            plt.xlabel('Step')
            plt.ylabel('Train loss')
            plt.title('Loss')
            plt.show()
        
        return C_grid, loss, runtime
    
    def show_vol(self, fname=None):
        with torch.no_grad():
            self.vol.show(axis_name=self.axis_name, fname=fname)
            
    def show_solution(self, C_grid, data_bid=None, data_ask=None, fname=None):
        T_2D, K_2D = torch.meshgrid(self.T_1D, self.K_1D, indexing='ij')
        
        C_pred = interpolate2D(self.T_1D, self.K_1D, C_grid, self.T_ref, self.K_ref)

        absolute_abs_error = torch.abs(C_pred - self.C_ref)
        relative_abs_error = torch.abs(C_pred - self.C_ref) / torch.abs(self.C_ref)

        fig, axs = plt.subplots(1, 2, subplot_kw={"projection": "3d"}, figsize=(24, 11))

        axs[0].plot_surface(T_2D, K_2D, C_grid, color='black', alpha=0.1)
        im0 = axs[0].scatter(self.T_ref, self.K_ref, self.C_ref, cmap=cm.coolwarm, c=absolute_abs_error, s=20, alpha=1)
        plt.colorbar(im0, ax=axs[0])

        axs[0].set_xlabel('Time')
        axs[0].set_ylabel(self.axis_name)
        axs[0].set_title('Predicted price Absolute error')

        axs[1].plot_surface(T_2D, K_2D, C_grid, color='black', alpha=0.1)
        # good_idx = ~(relative_abs_error > 1e-2) # TODO better naming
        # im1 = axs[1].scatter(self.T_ref[good_idx], self.K_ref[good_idx], self.C_ref[good_idx], cmap=cm.coolwarm, c=np.log10(relative_abs_error)[good_idx], s=20, alpha=1)
        # axs[1].scatter(self.T_ref[~good_idx], self.K_ref[~good_idx], self.C_ref[~good_idx], c='g', s=20, alpha=1)
        
        im1 = axs[1].scatter(self.T_ref[:], self.K_ref[:], self.C_ref[:], cmap=cm.coolwarm, c=np.log10(relative_abs_error)[:], s=20, alpha=1)
        plt.colorbar(im1, ax=axs[1])

        axs[1].set_xlabel('Time')
        axs[1].set_ylabel(self.axis_name)
        axs[1].set_title('Predicted price log Relative error')

        axs[0].view_init(20, 160)
        axs[1].view_init(20, 160)
        
        if fname is not None:
            plt.savefig(fname + '-1.png')
        plt.show()
        
        # Multiple plots with bids and asks
        T_unique = torch.unique(self.T_ref)
        torch.sort(T_unique)
        
        if not data_bid is None:
            if self.log_moneyness:
                data_bid[:, 1] = np.log(data_bid[:, 1] / self.S0_original)
                data_ask[:, 1] = np.log(data_ask[:, 1] / self.S0_original)
            data_bid = torch.tensor(data_bid, dtype=self.dtype)
            data_ask = torch.tensor(data_ask, dtype=self.dtype)
        
        T_2D, K_2D = torch.meshgrid(T_unique, self.K_1D, indexing='ij')
        
        C_pred = interpolate2D(self.T_1D, self.K_1D, C_grid, T_2D, K_2D)
        
        N_plots = T_unique.shape[0]
        
        nrows = max(2, ceil(N_plots / 3))
        ncols = 3
        
        fig, axs = plt.subplots(nrows, ncols, figsize=(10 * ncols, 8 * nrows))
        print(N_plots)
        print(axs.shape)
        
        for i in range(N_plots):
            
            axs[i//3, i%3].plot(self.K_1D, C_pred[i, :], 'b', label='price predicted')
            axs[i//3, i%3].plot(self.K_ref[self.T_ref == T_unique[i]], self.C_ref[self.T_ref == T_unique[i]], 'm.', label='price data')
            
            if not data_bid is None:
                axs[i//3, i%3].plot(data_bid[data_bid[:, 0] == T_unique[i]][:, 1], data_bid[data_bid[:, 0] == T_unique[i]][:, 2], 'r^', label='bid')
                axs[i//3, i%3].plot(data_ask[data_ask[:, 0] == T_unique[i]][:, 1], data_ask[data_ask[:, 0] == T_unique[i]][:, 2], 'gv', label='ask')
                
            axs[i//3, i%3].set_xlim(torch.min(self.K_ref[self.T_ref == T_unique[i]]), torch.max(self.K_ref[self.T_ref == T_unique[i]]))
            
            axs[i//3, i%3].set_xlabel(self.axis_name)
            axs[i//3, i%3].set_ylabel('Price')
            axs[i//3, i%3].set_title('T = {}'.format(T_unique[i]))
            axs[i//3, i%3].legend()
            
        if fname is not None:
            plt.savefig(fname + '-2.png')
        plt.show()
        
        # Plot prices slices
        for it in range(self.T_1D.size()[0]):
            plt.plot(self.K_1D, C_grid[it, :], '-', label="T = {:.3f}".format(self.T_1D[it]))
        plt.xlabel(self.axis_name)
        plt.ylabel('Price')
        plt.title('Prices slices')
        if fname is not None:
            plt.savefig(fname + '-3.png')
        plt.show()
        