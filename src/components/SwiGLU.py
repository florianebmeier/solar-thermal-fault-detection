import torch
import torch.nn.functional as F
from torch import nn


class SwiGLU(nn.Module):
  """
  Swish-Gated Linear Unit
  """

  def forward(self, x: torch.Tensor):
    x, gate = x.chunk(2, dim=-1)
    return x * F.silu(gate)
