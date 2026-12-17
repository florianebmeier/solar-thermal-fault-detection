import torch
from einops.layers.torch import Rearrange
from torch import nn

from .LSTM import LSTM
from .MultiTailLinear import MultiTailLinear


class TailDecoder(nn.Module):
  def __init__(
    self, output_dim: int, hidden_dim: int, depth: int, dropout: float, scaling_factor: int, members: int, taildepth: int
  ) -> None:
    super().__init__()
    self.output_dim = output_dim
    self.hidden_dim = hidden_dim
    self.depth = depth
    self.dropout = dropout
    self.scaling_factor = scaling_factor
    self.lstm = LSTM(hidden_dim=self.hidden_dim, depth=self.depth)
    self.decode_tokens = MultiTailLinear(
      dim=hidden_dim, output_dim=output_dim * scaling_factor, members=members, depth=taildepth, dropout=dropout
    )
    self.unfold_tokens = Rearrange("... t (pt f) -> ... (t pt) f", pt=self.scaling_factor)

  def forward(self, latent: torch.Tensor) -> torch.Tensor:
    """latent shape = (batch, timesteps, hidden_dim) -> (members, batch, timesteps * scaling_factor, output_dim)"""
    reconstruction = self.lstm(latent)
    reconstruction = self.decode_tokens(reconstruction)
    reconstruction = self.unfold_tokens(reconstruction)
    return reconstruction
