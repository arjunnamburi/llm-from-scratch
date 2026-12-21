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


class SwiGLU(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.D = config.hidden_size
        self.H = config.intermediate_size
        self.gate_proj = nn.Linear(self.D,self.H,bias=False)
        self.up_proj = nn.Linear(self.D,self.H,bias=False)
        self.down_proj = nn.Linear(self.H,self.D,bias=False)

    def forward(self,X):
        return self.down_proj(F.silu(self.gate_proj(X))*self.up_proj(X))


def rotate_half(x):
    p1,p2 = torch.chunk(x,2,dim=-1)
    return torch.cat((-p2,p1),dim=-1)

def apply_rope(q, k, cos, sin):
    q_rot = q * cos + rotate_half(q) * sin
    k_rot = k * cos + rotate_half(k) * sin          
    return q_rot, k_rot

class RotaryEmbedding(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        d = config.head_dim
        base = config.rope_theta
        inv_freq = 1 / (base **(torch.arange(0,d,2).float() / d))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions):
        # positions: LongTensor of shape (T,), e.g. torch.arange(T)
        a1 = torch.outer(positions.float(),self.inv_freq)
        a2 = torch.cat((a1,a1),dim=-1)
        return torch.cos(a2),torch.sin(a2)
        # return cos, sin, each (T, head_dim)

class Attention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.n_heads = config.num_attention_heads      # 14
        self.n_kv_heads = config.num_key_value_heads   # 2
        self.head_dim = config.head_dim                # 64 (a property: hidden_size // num_attention_heads)
        self.n_rep = self.n_heads // self.n_kv_heads   # 7, the group size
        D = config.hidden_size                         # 896

        self.q_proj = nn.Linear(D,D,bias=True)
        self.k_proj = nn.Linear(D,self.head_dim*self.n_kv_heads,bias=True)
        self.v_proj = nn.Linear(D,self.head_dim*self.n_kv_heads,bias=True)
        self.o_proj = nn.Linear(D,D,bias=False)

    def forward(self, x, cos, sin):
        B,T,D = x.shape
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)
        Q = (Q.view(B,T,self.n_heads,self.head_dim)).transpose(-3,-2)
        K = (K.view(B,T,self.n_kv_heads,self.head_dim)).transpose(-3,-2)
        V = (V.view(B,T,self.n_kv_heads,self.head_dim)).transpose(-3,-2)
        Q_rot,K_rot = apply_rope(Q,K,cos,sin)
        K_rot = K_rot.repeat_interleave(self.n_rep,dim=1)
        V = V.repeat_interleave(self.n_rep,dim=1)
        a1 = (Q_rot @ K_rot.transpose(-2,-1)) / (self.head_dim)**0.5
        a2 = a1 + torch.triu(torch.full((T,T),-torch.inf,device=x.device,dtype=x.dtype),diagonal=1)
        a3 = F.softmax(a2,dim=-1)
        a4 = a3 @ V
        a5 = (a4.transpose(-3,-2)).reshape(B,T,D)
        return self.o_proj(a5)

