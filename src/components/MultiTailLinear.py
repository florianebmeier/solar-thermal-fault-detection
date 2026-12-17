import torch
from torch import nn

from .MLPBlock import DeepMLP


class MultiTailLinear(nn.Module):
  def __init__(self, dim: int, output_dim: int, members: int, depth: int, dropout: float = 0.1) -> None:
    super().__init__()
    self.tails = nn.ModuleList(
      [nn.Sequential(DeepMLP(dim=dim, depth=depth, dropout=dropout), nn.Linear(dim, output_dim)) for _ in range(members)]
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return torch.stack([tail(x) for tail in self.tails], dim=0)
