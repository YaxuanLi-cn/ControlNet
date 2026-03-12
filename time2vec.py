import torch
import torch.nn as nn
import math

class Time2Vec(nn.Module):
    def __init__(self, in_features: int, k: int):
        super().__init__()
        
        self.in_features = in_features
        self.k = k

        self.w0 = nn.Parameter(torch.randn(in_features))
        self.b0 = nn.Parameter(torch.zeros(1))

        self.W = nn.Parameter(torch.randn(in_features, k - 1))
        self.b = nn.Parameter(torch.zeros(k - 1))

    def forward(self, t: torch.Tensor):

        linear = (t * self.w0).sum(dim=-1, keepdim=True) + self.b0  

        periodic = t @ self.W + self.b                     
        periodic = torch.sin(periodic)              

        return torch.cat([linear, periodic], dim=-1)    

t_unix = torch.tensor([[2.0, -2.0], [1., -1.]])  
t_days = t_unix
print(t_days)
t2v = Time2Vec(in_features=2, k=16)  
z = t2v(t_days)  
print(z.shape)