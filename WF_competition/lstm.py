import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt

import torch.nn as nn


class LSTMForecaster(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128, num_layers=2, dropout=0.2):
        super(LSTMForecaster, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers,
                            batch_first=True, dropout=dropout,
                            bias=True)
        self.dropout = nn.Dropout(p=dropout)

        # Fully connected layer to map hidden state to output feature space
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x, num_steps_warm, teacher_forcing_ratio=0):
        batch_size = x.size(0)
        num_steps  = x.size(1)
        
        h = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=x.device)
        c = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=x.device)
        
        preds = []
        
        input_step = x[:, :num_steps_warm-1, :]
        out, (h, c) = self.lstm(input_step, (h, c))
        
        for step in range(num_steps_warm-1, num_steps-1):
            if self.training and (torch.rand(1).item() < teacher_forcing_ratio) and (step > num_steps_warm-1):
                input_step = pred
            else:
                input_step = x[:, step:step+1, :]
            out, (h, c) = self.lstm(input_step, (h, c))
            out_drop = self.dropout(out)
            pred = self.fc(out_drop) # (batch, 1, features)
            preds.append(pred)
        res = torch.cat(preds, dim=1) # (batch, num_steps_warm, features)
        return res
        
    def zero_weights(self):
        h = torch.zeros(self.num_layers, 1, self.hidden_dim)
        c = torch.zeros(self.num_layers, 1, self.hidden_dim)
        return h, c
        
    def one_step(self, x, h, c):
        out, (h, c) = self.lstm(x, (h, c))
        pred = self.fc(out)
        return pred, h, c
    
