import math
import torch
from torch import nn, einsum
from einops import rearrange


class SinusoidalPositionalEncoder(nn.Module):
    def __init__(self, d, base= 1000.0):
        super().__init__()
        if d % 2 != 0:
            raise ValueError("d must be even")
        exponent = torch.arange(0, d, 2).float() / d
        inv_freq = torch.exp(-math.log(base) * exponent)
        self.register_buffer('inv_freq', inv_freq, persistent= False)

    def forward(self, positions):
        angles = positions.unsqueeze(-1).float() * self.inv_freq
        return torch.stack((angles.sin(), angles.cos()), dim= -1).flatten(-2)


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout= 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads= 8, dim_head= 64, dropout= 0.0):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias= False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x, padding_mask= None):
        b, n, _, h = *x.shape, self.heads
        qkv = self.to_qkv(x).chunk(3, dim= -1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h= h), qkv)
        dots = einsum('b h i d, b h j d -> b h i j', q, k) * self.scale

        if padding_mask is not None:
            # padding_mask: (B, 1, 1, N) bool — True = ignore this position
            dots = dots.masked_fill(padding_mask, float('-inf'))

        attn = dots.softmax(dim= -1)

        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)

        return out


class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None

class GradientReversalLayer(nn.Module):
    def __init__(self, alpha= 1.0):
        super().__init__()
        self.alpha = alpha

    def set_alpha(self, alpha): 
        self.alpha = alpha

    def forward(self, x):
        return GradientReversal.apply(x, self.alpha)


class Projector(nn.Module):
    def __init__(self, dim, hidden_dim1, hidden_dim2, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim1),
            nn.ReLU(),
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.ReLU(),
            nn.Linear(hidden_dim2, out_dim)
        )

    def forward(self, x):
        return self.net(x)