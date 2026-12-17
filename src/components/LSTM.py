import torch
from torch import nn
from torch.nn import functional as F


class LSTMCell(nn.Module):
  def __init__(self, dim):
    super().__init__()
    self.norm = nn.RMSNorm(dim)
    self.linear = nn.Linear(dim, dim * 4)

  def forward(self, x, h, c):
    """
    x shape is (batch, hidden_dim)
    h shape is (batch, hidden_dim)
    c shape is (batch, hidden_dim)

    """
    x = x + h
    x = self.norm(x)
    x = self.linear(x)
    f, i, g, o = x.chunk(4, dim=-1)
    c = c * torch.sigmoid(f) + torch.sigmoid(i) * F.silu(g)
    h = F.silu(c) * torch.sigmoid(o)
    return h, c


class LSTM(nn.Module):
  def __init__(self, hidden_dim, depth):
    super().__init__()
    self.hidden_dim = hidden_dim
    self.depth = depth
    self.lstm = nn.ModuleList([LSTMCell(self.hidden_dim) for _ in range(self.depth)])

  def forward(self, x):
    h = [torch.zeros(x.size(0), self.hidden_dim, device=x.device, dtype=x.dtype) for _ in range(self.depth)]
    c = [torch.zeros(x.size(0), self.hidden_dim, device=x.device, dtype=x.dtype) for _ in range(self.depth)]
    accumulator = []
    for i in range(x.size(1)):
      z = x[:, i, :]
      for j in range(self.depth):
        h[j], c[j] = self.lstm[j](z, h[j], c[j])
        z = h[j] + z
      accumulator.append(z)
    return torch.stack(accumulator, dim=1)
