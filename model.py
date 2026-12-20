import torch
import torch.nn as nn
import torch.nn.functional as F
from config import ModelConfig

class RMSNorm(nn.Module):
    def __init__(self,dim,eps = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self,X):
        input_dtype = X.dtype
        X = X.to(torch.float32)
        mean_sq = torch.mean(X**2,dim=-1,keepdim=True) #B,T,1
        X_2 = X / (mean_sq + self.eps) ** 0.5
        X_3 = X_2.to(input_dtype) * self.weight
        return X_3
