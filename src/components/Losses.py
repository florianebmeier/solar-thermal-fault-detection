import torch
from torch import nn


class MVBetaNLL(nn.Module):
  def __init__(self, beta: float = 0.5, eps=1e-4) -> None:
    super().__init__()
    self.beta = beta
    self.eps = eps

  def forward(self, target: torch.Tensor, mean: torch.Tensor, variance: torch.Tensor):
    variance = variance.clamp(min=self.eps)
    bnll = (0.5 * torch.log(variance) + 0.5 * ((target - mean) ** 2) / variance).clamp(max=100)
    if self.beta > 0:
      bnll = (bnll * (variance.detach() ** self.beta)).clamp(max=100)
    return bnll.mean()
