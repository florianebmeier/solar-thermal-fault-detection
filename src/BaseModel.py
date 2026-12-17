import pytorch_lightning as pl
import torch
from torch import nn

from .components import DetectionMetrics, Encoder, LSTMCell, Processor, TailDecoder


class BaseModel(pl.LightningModule):
  """LSTM-based beta-VAE on tokenised days. Subclasses define the output heads
  (`members`, `split_heads`), the reconstruction loss (`loss_function`) and the
  anomaly score (`anomaly_score`)."""

  members: int  # number of output heads of the decoder
  loss_function: nn.Module  # called as loss_function(target, *prediction)

  def __init__(
    self,
    alpha: float,
    learning_rate: float,
    depth: int,
    hidden_dim: int,
    latent_dim: int,
    dropout: float,
    scaling_factor: int,
    input_dim: int,
    taildepth: int,
    epoch_amount: int,
    **kwargs,
  ) -> None:
    super().__init__()
    self.save_hyperparameters()
    self.epoch_amount = epoch_amount
    self.learning_rate = learning_rate
    self.beta = alpha
    self.encoder = Encoder(input_dim=input_dim, hidden_dim=hidden_dim, depth=depth, scaling_factor=scaling_factor)
    self.decoder = TailDecoder(
      output_dim=input_dim,
      hidden_dim=hidden_dim,
      depth=depth,
      dropout=dropout,
      scaling_factor=scaling_factor,
      members=self.members,
      taildepth=taildepth,
    )
    self.processor = Processor(hidden_dim=hidden_dim, latent_dim=latent_dim)
    self.metrics = DetectionMetrics()
    self.apply(self._init_weights)
    self.apply(self._init_lstm)

  def split_heads(self, heads: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Turn the decoder output (members, batch, time, features) into the prediction, reconstruction first."""
    raise NotImplementedError

  def anomaly_score(self, target: torch.Tensor, *prediction: torch.Tensor) -> torch.Tensor:
    """One score per day, shape (batch,)."""
    raise NotImplementedError

  def validation_metrics(self, target: torch.Tensor, *prediction: torch.Tensor) -> dict[str, torch.Tensor]:
    return {"val_nominal_rmse": (prediction[0] - target).pow(2).mean().sqrt()}

  def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Returns (*prediction, mu, log_var)."""
    z, mu, log_var = self.processor(self.encoder(x))
    return *self.split_heads(self.decoder(z)), mu, log_var

  @staticmethod
  def kl_divergence(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    """KL divergence to the standard normal prior, summed over the latent dimensions and averaged over tokens."""
    return torch.mean(-0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=-1))

  def training_step(self, batch: torch.Tensor, batch_idx: int):
    *prediction, mu, log_var = self(batch)
    loss = self.loss_function(batch, *prediction)
    kl = self.kl_divergence(mu, log_var)
    self.log_dict({"train_loss": loss, "train_kl": kl})
    return loss + self.beta * kl

  def validation_step(self, batch: torch.Tensor, batch_idx: int):
    *prediction, mu, log_var = self(batch)
    loss = self.loss_function(batch, *prediction)
    kl = self.kl_divergence(mu, log_var)
    self.log_dict({"val_nominal_loss": loss, "val_nominal_kl": kl, **self.validation_metrics(batch, *prediction)})

  def on_test_start(self) -> None:
    self.metrics.reset()
    labels = self.trainer.datamodule.test_dataset.labels  # ty: ignore[missing-attribute]
    self._labels = torch.tensor(labels, dtype=torch.int, device=self.device)
    self._test_idx = 0

  def test_step(self, batch: torch.Tensor, batch_idx: int):
    *prediction, _, _ = self(batch)
    scores = self.anomaly_score(batch, *prediction)
    n = scores.shape[0]
    self.metrics.update(scores, self._labels[self._test_idx : self._test_idx + n])
    self._test_idx += n

  def on_test_epoch_end(self) -> None:
    result = self.metrics.compute()
    self.log_dict({"Test_f1": result["best_f1"], "Test_auprc": result["auprc"], "Test_auroc": result["auroc"]})

  def configure_optimizers(self):
    optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epoch_amount, eta_min=1e-7)
    return {"optimizer": optimizer, "lr_scheduler": lr_scheduler}

  def _init_weights(self, m):
    if isinstance(m, nn.Linear):
      nn.init.xavier_uniform_(m.weight)
      if m.bias is not None:
        nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.RMSNorm):
      nn.init.constant_(m.weight, 1.0)

  def _init_lstm(self, m):
    if isinstance(m, LSTMCell):
      nn.init.orthogonal_(m.linear.weight)
      gate_size = m.linear.bias.size(0) // 4
      m.linear.bias.data[0:gate_size].fill_(1.0)
