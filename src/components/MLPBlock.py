from torch import nn

from .SwiGLU import SwiGLU


class DeepMLP(nn.Module):
  def __init__(self, dim, depth=3, **kwargs):
    super().__init__()
    self.net = nn.ModuleList([GatedMLPBlock(dim=dim, **kwargs) for _ in range(depth)])

  def forward(self, x):
    for layer in self.net:
      x = layer(x) + x
    return x


class GatedMLPBlock(nn.Module):
  def __init__(self, dim, expansion_factor=2, dropout=0.0, activation=SwiGLU, bias=False):
    super().__init__()
    self.net = nn.Sequential(
      nn.RMSNorm(dim),
      nn.Linear(dim, dim * expansion_factor * 2, bias=bias),
      activation(),
      nn.Linear(dim * expansion_factor, dim, bias=bias),
      nn.Dropout(dropout),
    )

  def forward(self, x):
    return self.net(x)
