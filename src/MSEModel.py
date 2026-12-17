import torch
from torch import nn

from .BaseModel import BaseModel


class MSEModel(BaseModel):
  """MSE-beta-VAE: reconstructs the mean only, trained and scored with the squared error."""

  members = 1

  def __init__(self, **kwargs) -> None:
    super().__init__(**kwargs)
    self.loss_function = nn.MSELoss()

  def split_heads(self, heads: torch.Tensor) -> tuple[torch.Tensor]:
    return (heads[0],)

  def anomaly_score(self, target: torch.Tensor, reconstruction: torch.Tensor) -> torch.Tensor:  # ty: ignore[incompatible-method-override]
    return (target - reconstruction).pow(2).mean(dim=(1, 2))
