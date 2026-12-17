import torch

from .BaseModel import BaseModel
from .components import MVBetaNLL


class MVEModel(BaseModel):
  """MVE-beta-VAE: predicts mean and variance, trained with the beta-NLL and scored with the NLL."""

  members = 2

  def __init__(self, loss_beta: float = 0.5, **kwargs) -> None:
    super().__init__(**kwargs)
    self.loss_function = MVBetaNLL(beta=loss_beta)

  def split_heads(self, heads: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean, variance = heads
    return mean, variance.clamp(min=1e-4)

  def anomaly_score(self, target: torch.Tensor, mean: torch.Tensor, variance: torch.Tensor) -> torch.Tensor:  # ty: ignore[incompatible-method-override]
    return (0.5 * ((target - mean).pow(2) / variance + torch.log(variance))).mean(dim=(1, 2))

  def validation_metrics(self, target: torch.Tensor, mean: torch.Tensor, variance: torch.Tensor) -> dict[str, torch.Tensor]:  # ty: ignore[incompatible-method-override]
    metrics = super().validation_metrics(target, mean)
    rmv = variance.mean().sqrt()  # root mean variance
    return {**metrics, "val_nominal_rmv": rmv, "val_nominal_ssr": rmv / metrics["val_nominal_rmse"]}  # spread-skill ratio
