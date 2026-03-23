import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt

import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import RandomSampler

from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.model_selection import train_test_split

from math import ceil

import joblib
from tqdm import tqdm, trange

# from .lstm import LSTMForecaster as Forecaster
from .lstm_attention import LSTMAttention as Forecaster

class Scaler:
    def __init__(self, num_features):
        self.num_features = num_features
        self.std_scaler = StandardScaler()
        
    def fit(self, data):
        self.std_scaler.fit(data.reshape(-1, self.num_features))
    
    def transform(self, data):
        data = data.astype(np.float32)
        return self.std_scaler.transform(data.reshape(-1, self.num_features)).reshape(data.shape)
        # data_diff = np.diff(data, axis=1, prepend=data[:, :1, :])
        # return np.concatenate([data, data_diff], axis=2)
        # data_smooth = np.empty_like(data)
        # for i in trange(data.shape[0]):
        #     for j in range(data.shape[2]):
        #         ses_model = SimpleExpSmoothing(data[i, :, j], initialization_method="estimated").fit()
        #         data_smooth[i, :, j] = ses_model.fittedvalues
    
    def inverse_transform(self, data):
        data = data[:, :, :self.num_features]
        return self.std_scaler.inverse_transform(data.reshape(-1, self.num_features)).reshape(data.shape)
        
class SequenceDataset(Dataset):
    def __init__(self, data):
        self.data = torch.tensor(data, dtype=torch.float32)
        self.num_steps = data.shape[1]
        self.num_steps_warm = 100
        self.num_steps_future = self.num_steps - self.num_steps_warm
        self.data_mean = torch.zeros_like(self.data)
        self.data_std = self.data.std(dim=1, keepdims=True)
        self.data_augmented = self.data.clone()
        
    def augment(self):
        self.data_augmented = self.data + torch.normal(self.data_mean, self.data_std / 100)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        start = torch.randint(0, self.num_steps-self.num_steps_warm-self.num_steps_future+1, (1,))
        mid = start + self.num_steps_warm
        end = mid + self.num_steps_future
        return self.data_augmented[idx, start:end]

def load_data(filename="./datasets/train.parquet"):
    num_sequences = 517
    num_steps = 1000
    num_features = 32

    # Load data
    data = pd.read_parquet(filename).iloc[:, 3:].to_numpy()
    data = np.reshape(data, (num_sequences, num_steps, num_features))
    
    return data

def loss_r2(y_pred, y_true):
    SS_res = torch.sum((y_true - y_pred)**2, dim=(0, 1))
    y_mean = torch.mean(y_true, dim=(0, 1), keepdims=True)
    SS_tot = torch.sum((y_true - y_mean)**2, dim=(0, 1))
    loss = 1.0 - torch.mean(1.0 - SS_res / SS_tot)
    return loss

class Model:
    def __init__(self, test_size, fold=None, weights=None, model_name="model"):
        self.data = load_data()
        
        self.test_size = test_size
        if (self.test_size > 0) and (fold is None):
            self.data_train, self.data_test = train_test_split(self.data, test_size=test_size, random_state=0)
            print(" test size", self.data_test.shape)
        elif fold is not None:
            num_folds = test_size
            test_size = self.data.shape[0] // num_folds
            if fold == 0:
                self.data_test  = self.data[:test_size]
                self.data_train = self.data[test_size:]
            elif fold == num_folds - 1:
                self.data_test  = self.data[(num_folds - 1) * test_size:]
                self.data_train = self.data[:(num_folds - 1) * test_size]
            else:
                self.data_test  = self.data[fold * test_size : (fold + 1) * test_size]
                self.data_train = np.concatenate([self.data[: fold * test_size],
                                                self.data[(fold + 1) * test_size :]], axis=0)
            print(" test size", self.data_test.shape)
        else:
            self.data_train = self.data.copy()
        print("train size", self.data_train.shape)
        
        self.num_sequences = self.data.shape[0]
        self.num_steps = self.data.shape[1]
        self.num_steps_warm = 100
        self.num_steps_future = self.num_steps - self.num_steps_warm
        self.num_features = self.data.shape[2]
        
        self.scaler = Scaler(self.num_features)
        self.scaler.fit(self.data_train)
        self.data_train_transformed = self.scaler.transform(self.data_train)
        if self.test_size > 0:
            self.data_test_transformed = self.scaler.transform(self.data_test)
        self.num_features_model = self.data_train_transformed.shape[2]
        
        self.batch_size = 16
        self.dataset = SequenceDataset(self.data_train_transformed)
        # self.dataloader = DataLoader(self.dataset, batch_size=self.batch_size, shuffle=True, drop_last=True)
        self.dataloader = DataLoader(self.dataset, batch_size=self.batch_size, sampler=RandomSampler(self.dataset, replacement=True), drop_last=True,)
#                                     pin_memory=True, num_workers=4)
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print("CUDA available:", torch.cuda.is_available())
        
        self.model = Forecaster(input_dim=self.num_features_model, output_dim=self.num_features_model).to(self.device)
        print("No of parameters", sum([len(item) for item in self.model.state_dict().values()]))
        print("Model memory", 32 * sum([len(item) for item in self.model.state_dict().values()]) / 8 / 1024, "kB")
        
        self.criterion = loss_r2
        
        # self.optimizer = torch.optim.LBFGS(self.model.parameters())    
        # self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-2)
        decay_params = []
        no_decay_params = []
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                if 'attn' in name:
                    decay_params.append(param)
                else:
                    no_decay_params.append(param)
        self.optimizer = torch.optim.AdamW([{'params': decay_params, 'weight_decay': 1e-2},
                                            {'params': no_decay_params, 'weight_decay': 0.0}], lr=1e-2)
        
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=50, gamma=0.8)
        # self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=50, eta_min=1e-5)
        
        if weights is not None:
            self.model.load_state_dict(torch.load(weights, weights_only=True, map_location=self.device))
            
        self.model_name = model_name
        
    def train_model(self, epochs):
        
        self.best_score = -10_000

        self.train_loss_list = np.array([])
        self.test_loss_list = np.array([])
        self.test_score_list = np.array([])
        
        data_replacement = True
        teacher_forcing_ratio = 0

        EPOCHS = epochs
        for epoch in range(EPOCHS):
            self.model.train()
            if epoch > 150:
                self.dataset.augment()
                teacher_forcing_ratio = 0.2
            train_loss = 0.0
            # self.dataset.num_steps_warm   = 100
            # self.dataset.num_steps_future = 900
            if epoch < 50:
                self.dataset.num_steps_warm   = torch.randint(10, 20+1, (1,)).item()
                self.dataset.num_steps_future = torch.randint(10, 20+1, (1,)).item()
            elif epoch < 100:
                self.dataset.num_steps_warm   = torch.randint(10, 20+1, (1,)).item()
                self.dataset.num_steps_future = torch.randint(20, 40+1, (1,)).item()
            elif epoch < 150:
                self.dataset.num_steps_warm   = torch.randint(20, 40+1, (1,)).item()
                self.dataset.num_steps_future = torch.randint(40, 100+1, (1,)).item()
            elif epoch < 200:
                self.dataset.num_steps_warm   = torch.randint( 50, 100+1, (1,)).item()
                self.dataset.num_steps_future = torch.randint(100, 200+1, (1,)).item()
            elif epoch < 300:
                if data_replacement:
                    data_replacement = False
                    self.dataloader = DataLoader(self.dataset, batch_size=self.batch_size, shuffle=True, drop_last=True)
                self.dataset.num_steps_warm   = torch.randint( 90, 110+1, (1,)).item()
                self.dataset.num_steps_future = torch.randint(200, 1000-self.dataset.num_steps_warm+1, (1,)).item()
            else:
                self.dataset.num_steps_warm   = 100
                self.dataset.num_steps_future = 900
                
            for batch in self.dataloader: # tqdm(self.dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
                batch = batch.to(self.device)
                batch_size = batch.shape[0]
                num_steps_warm, num_steps_future = self.dataset.num_steps_warm, self.dataset.num_steps_future
                def closure():
                    self.optimizer.zero_grad()
                    Y_pred = self.model(batch, num_steps_warm, teacher_forcing_ratio)
                    Y_true = batch[:, num_steps_warm:, :]
                    Y_pred_diff = torch.diff(Y_pred, dim=1, prepend=batch[:, num_steps_warm-1:num_steps_warm, :])
                    Y_true_diff = torch.diff(Y_true, dim=1, prepend=batch[:, num_steps_warm-1:num_steps_warm, :])
                    loss = self.criterion(Y_pred, Y_true)
                    loss = loss + 0.01 * self.criterion(Y_pred_diff, Y_true_diff)
                    # loss = loss + 1e-2 * self.criterion(torch.cumsum(torch.cat([batch[:, :num_steps_warm, :], Y_pred], dim=1), dim=1), 
                    #                                     torch.cumsum(batch, dim=1)
                    #                                     )
                    corr_loss = 0.0
                    corr_loss = corr_loss + (torch.corrcoef(Y_pred[:, :, [18, 28]].reshape(-1, 2).T)[0, 1] - 1) ** 2
                    corr_loss = corr_loss + (torch.corrcoef(Y_pred[:, :, [11, 30]].reshape(-1, 2).T)[0, 1] - 1) ** 2
                    corr_loss = corr_loss + (torch.corrcoef(Y_pred[:, :, [0,  21]].reshape(-1, 2).T)[0, 1] + 1) ** 2
                    loss = loss + 0.01 * corr_loss
                    cod_loss = 0.0
                    cod_loss = cod_loss + (torch.mean(((Y_pred_diff[:, :, 18] > 0) == (Y_pred_diff[:, :, 28] > 0)).to(torch.float32)) - 1) ** 2
                    cod_loss = cod_loss + (torch.mean(((Y_pred_diff[:, :,  1] > 0) != (Y_pred_diff[:, :, 23] > 0)).to(torch.float32)) - 1) ** 2
                    cod_loss = cod_loss + (torch.mean(((Y_pred_diff[:, :, 14] > 0) != (Y_pred_diff[:, :, 31] > 0)).to(torch.float32)) - 1) ** 2
                    loss = loss + 0.01 * cod_loss
                    loss = loss / (num_steps_future * batch_size)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    loss.backward()
                    return loss
                loss = self.optimizer.step(closure)
                train_loss += loss.item() * num_steps_future
            self.scheduler.step()
                
            self.train_loss_list = np.append(self.train_loss_list, train_loss)
            print(f"Epoch [{epoch+1}/{EPOCHS}] - Train Loss: {train_loss:.4f},", end=" ")

            if self.test_size > 0:
                with torch.no_grad():
                    self.model.eval()
                    
                    test_transformed = self.data_test_transformed
                    test_transformed_torch = torch.tensor(test_transformed, dtype=torch.float32)
                    
                    Y_pred_transformed_torch = self.model(test_transformed_torch.to(self.device), 100).cpu()
                    Y_pred_transformed = Y_pred_transformed_torch.numpy()
                    Y_pred = self.scaler.inverse_transform(Y_pred_transformed)
                    
                    Y_test = self.data_test[:, 100:, :]
                    # Y_test_transformed = self.data_test_transformed[:, 100:, :]
                    # Y_test_transformed_torch = torch.tensor(Y_test_transformed)
                    
                    # test_loss = self.criterion(Y_pred_transformed_torch, Y_test_transformed_torch)
                    # self.test_loss_list = np.append(self.test_loss_list, test_loss)
                    # print(f"Test Loss: {test_loss:.4f},", end=" ")
                    
                    r2 = r2_score(Y_test.reshape(-1, self.num_features), Y_pred.reshape(-1, self.num_features))
                    self.test_score_list = np.append(self.test_score_list, r2)
                    print(f"R² score Test: {r2:.4f}", end=" ")
                    
                    # mse_loss_train = np.mean(np.square(Y_pred - Y_test))
                    # print(f"Test MSE: {mse_loss_train:.4f}", end=" ")
                    
                    if r2 > self.best_score:
                        self.best_score = r2
                        self.best_weights = self.model.state_dict()
            print()
        torch.save(self.model.state_dict(), f'./latest_weights_{self.model_name}.pt')
        if self.test_size > 0:
            torch.save(self.best_weights, f'./best_weights_{self.model_name}.pt')
        
    def plot_loss(self):
        plt.figure(figsize=(12, 7))
        plt.semilogy(self.train_loss_list / self.train_loss_list[0], label="train loss")
        if self.test_size > 0:
            plt.semilogy((1. - self.test_score_list), label="test score R^2")
            plt.semilogy([0, len(self.test_score_list)], [1 - self.best_score, 1 - self.best_score], 'k--', label="best score")
        plt.title(self.model_name)
        plt.legend()
        plt.show()
        
    def predict(self, data):
        with torch.no_grad():
            self.model.eval()
            data_transformed = self.scaler.transform(data)
            data_transformed_torch = torch.tensor(data_transformed, dtype=torch.float32)
            Y_transformed_torch = self.model(data_transformed_torch.to(self.device), 100).cpu()
            Y_transformed = Y_transformed_torch.numpy()
            Y = self.scaler.inverse_transform(Y_transformed)
        return Y
    
    def predict_mean(self, data):
        Y = np.empty((data.shape[0], data.shape[1]-100, data.shape[2]))
        for step in range(100, 1000):
            Y[:, step-100, :] = np.mean(data[:, :step, :], axis=1)
        return Y
        
    def test_model(self):
        # Overall
        Y_pred = self.predict(self.data)
        Y_true = self.data[:, 100:, :]
        r2 = r2_score(Y_true.reshape(-1, self.num_features), Y_pred.reshape(-1, self.num_features))
        print(f"Overall R² score: {r2:.4f}")
        
        if self.test_size > 0:
            # Only test
            Y_pred_test = self.predict(self.data_test)
            Y_true_test = self.data_test[:, 100:, :]
            r2_test = r2_score(Y_true_test.reshape(-1, self.num_features), Y_pred_test.reshape(-1, self.num_features))
            print(f"Test R² score: {r2_test:.4f}")
        
        scores = [r2_score(Y_true[:, :, feature].flatten(), Y_pred[:, :, feature].flatten()) for feature in range(32)]
        scores = np.array(scores)
        print(scores)
        print("Worst feature:", np.argmin(scores))
        if self.test_size > 0:
            scores_test = [r2_score(Y_true_test[:, :, feature].flatten(), Y_pred_test[:, :, feature].flatten()) for feature in range(32)]
            scores_test = np.array(scores_test)
            print("Worst feature test:", np.argmin(scores_test))
        
        width = 0.5
        plt.bar(np.arange(32), scores, width=width, label='all')
        if self.test_size > 0:
            plt.bar(np.arange(32) + width, scores_test, width=width, label='test')
        plt.legend()
        plt.xlabel("Feature")
        plt.title("Scores")
        plt.show()
        
    def test_model_short_seq(self):
        pass
    

if __name__ == "__main__":
    
    res = Model()
    res.train_model()