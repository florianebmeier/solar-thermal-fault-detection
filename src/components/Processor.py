import torch
from torch import nn


class Processor(nn.Module):
  def __init__(self, hidden_dim: int, latent_dim: int) -> None:
    super().__init__()
    self.to_mu = nn.Linear(hidden_dim, latent_dim)
    self.to_log_var = nn.Linear(hidden_dim, latent_dim)
    self.to_hidden = nn.Linear(latent_dim, hidden_dim)

  def forward(self, x: torch.Tensor):
    """x shape = (batch, timesteps, hidden_dim)"""
    mu = self.to_mu(x)  # (batch, timesteps, latent_dim)
    log_var = self.to_log_var(x)  # (batch, timesteps, latent_dim)
    z = self.reparametrize(mu, log_var)
    z = z if self.training else mu
    z = self.to_hidden(z)
    return z, mu, log_var

  def reparametrize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    sigma = torch.exp(0.5 * log_var)
    eps = torch.randn_like(sigma, device=mu.device, dtype=mu.dtype)
    return mu + eps * sigma
