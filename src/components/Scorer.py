import torch
from torch import nn
from torchmetrics.classification import BinaryAUROC, BinaryAveragePrecision, BinaryPrecisionRecallCurve


class DetectionMetrics(nn.Module):
  """Stateful metric accumulator for binary anomaly detection. Use update() per
  test batch and compute() at the end. Extends nn.Module so Lightning moves it
  to the correct device automatically."""

  def __init__(self):
    super().__init__()
    self.auprc = BinaryAveragePrecision(normalization=None)
    self.auroc = BinaryAUROC(normalization=None)
    self.pr_curve = BinaryPrecisionRecallCurve(normalization=None)

  def reset(self):
    self.auprc.reset()
    self.auroc.reset()
    self.pr_curve.reset()

  def update(self, scores: torch.Tensor, labels: torch.Tensor):
    scores = scores.flatten()
    labels = labels.int().flatten().to(scores.device)
    self.auprc.update(scores, labels)
    self.auroc.update(scores, labels)
    self.pr_curve.update(scores, labels)

  def compute(self) -> dict:
    precision, recall, _ = self.pr_curve.compute()
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    return {
      "best_f1": f1.max().item(),
      "auprc": self.auprc.compute().item(),
      "auroc": self.auroc.compute().item(),
    }
