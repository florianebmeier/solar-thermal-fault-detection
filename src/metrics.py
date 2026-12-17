import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

PERCENTILES = (95, 99)


def f1_at_threshold(labels: np.ndarray, scores: np.ndarray, threshold: float) -> float:
  """F1 score of the detections `scores >= threshold`."""
  return float(f1_score(labels, scores >= threshold, zero_division=0))


def best_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
  """Threshold with the highest F1 score among all observed score values."""
  order = np.argsort(-scores, kind="stable")
  s, y = scores[order], labels[order]
  tp, fp = np.cumsum(y), np.cumsum(1 - y)
  f1 = 2 * tp / (tp + fp + tp[-1])
  f1[:-1][s[:-1] == s[1:]] = -1  # tied scores cannot be separated by a threshold
  return float(s[np.argmax(f1)])


def systemwise_f1(labels: np.ndarray, scores: np.ndarray, systems: np.ndarray, threshold: float | None = None) -> float:
  """F1 score per system, averaged over all systems.

  Without a `threshold`, every system is evaluated at the threshold that is optimal
  on all other systems. A system without any fault always has an F1 score of 0; the
  test set of the paper contains no such system."""
  f1 = []
  for system in np.unique(systems):
    held_out = systems == system
    t = best_threshold(labels[~held_out], scores[~held_out]) if threshold is None else threshold
    f1.append(f1_at_threshold(labels[held_out], scores[held_out], t))
  return float(np.mean(f1))


def detection_metrics(labels: np.ndarray, scores: np.ndarray, systems: np.ndarray, val_scores: np.ndarray) -> dict[str, float]:
  """All metrics reported in the paper for one model.

  `val_scores` are the scores on the nominal validation set, whose percentiles
  serve as label-free thresholds."""
  threshold = best_threshold(labels, scores)
  metrics = {
    "systemwise_f1": systemwise_f1(labels, scores, systems),
    "optimal_f1": f1_at_threshold(labels, scores, threshold),
    "optimal_threshold": threshold,
    "auprc": float(average_precision_score(labels, scores)),
    "auroc": float(roc_auc_score(labels, scores)),
  }
  for percentile in PERCENTILES:
    threshold = float(np.percentile(val_scores, percentile))
    metrics[f"p{percentile}_threshold"] = threshold
    metrics[f"p{percentile}_f1"] = f1_at_threshold(labels, scores, threshold)
    metrics[f"p{percentile}_systemwise_f1"] = systemwise_f1(labels, scores, systems, threshold)
  return metrics
