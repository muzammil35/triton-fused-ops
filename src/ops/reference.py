import torch
from torch import nn


# shape of x is (num_rows, hidden_size)
def rms_norm_ref(x, weight, eps=1e-6):
    # the actual RMSNorm math goes here
    # returns y
    return_type = x.dtype
    x_f32 = x.float()
    squared = torch.square(x_f32)
    means = torch.mean(squared, dim=-1, keepdim=True)
    rms = torch.sqrt(torch.add(means, eps))
    norm = torch.div(x_f32, rms)
    y = torch.mul(norm, weight)
    y = y.to(return_type)
    
    return y

def add_rms_norm_ref(x, residual, weight, eps=1e-6):
    h = torch.add(x, residual)
    y = rms_norm_ref(h, weight, eps=eps)

    return h,y

class RMSNorm(nn.Module):

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x):
        return rms_norm_ref(x, self.weight, self.eps)
