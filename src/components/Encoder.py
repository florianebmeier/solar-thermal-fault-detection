import torch
from einops.layers.torch import Rearrange
from torch import nn

from .LSTM import LSTM


class Encoder(nn.Module):
  def __init__(self, input_dim: int, hidden_dim: int, depth: int, scaling_factor: int) -> None:
    super().__init__()
    self.input_dim = input_dim
    self.hidden_dim = hidden_dim
    self.depth = depth
    self.scaling_factor = scaling_factor
    self.norm = nn.RMSNorm(self.hidden_dim)
    self.fold_tokens = Rearrange("b (t pt) f -> b t (pt f)", pt=self.scaling_factor)
    self.embedding = nn.Linear(self.input_dim * self.scaling_factor, self.hidden_dim)
    self.lstm = LSTM(hidden_dim=self.hidden_dim, depth=self.depth)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x = self.fold_tokens(x)
    x = self.embedding(x)
    x = self.norm(x)
    z = self.lstm(x)
    return z
