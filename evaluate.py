"""Detection metrics of the paper for a trained model or for the PCA baseline.

uv run python evaluate.py checkpoint=outputs/mve/<run>/checkpoints/model.ckpt
uv run python evaluate.py pca=44
"""

import numpy as np
import torch
from omegaconf import OmegaConf

from data import Datamodule, PaSTSDataset
from src import MODELS, PCAModel
from src.metrics import detection_metrics


@torch.no_grad()
def score_model(model, dataset: PaSTSDataset, batch_size: int) -> np.ndarray:
  scores = []
  for batch in dataset.data.split(batch_size):
    *prediction, _, _ = model(batch)
    scores.append(model.anomaly_score(batch, *prediction))
  return torch.cat(scores).cpu().numpy()


def score_pca(pca: PCAModel, dataset: PaSTSDataset, batch_size: int, n_components: int) -> np.ndarray:
  return np.concatenate([pca.evaluate(batch, n_components) for batch in dataset.data.split(batch_size)])


def main():
  config = OmegaConf.load("config/evaluate.yaml")
  OmegaConf.set_struct(config, True)
  config.merge_with_cli()
  if (config.checkpoint is None) == (config.pca is None):
    raise SystemExit("Set either checkpoint=<path> or pca=<number of components>")

  if config.pca is not None:
    data = Datamodule(config.data_path, config.batch_size)
    pca = PCAModel()
    pca.fit(data.train_dataset.data, config.pca)
    test_scores, val_scores = (score_pca(pca, d, config.batch_size, config.pca) for d in (data.test_dataset, data.val_dataset))
  else:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Datamodule(config.data_path, config.batch_size, device=device)
    model_type = torch.load(config.checkpoint, map_location="cpu", weights_only=False)["hyper_parameters"]["type"]
    model = MODELS[model_type].load_from_checkpoint(config.checkpoint, map_location=device).eval()
    test_scores, val_scores = (score_model(model, d, config.batch_size) for d in (data.test_dataset, data.val_dataset))

  days = data.test_dataset.days
  metrics = detection_metrics(days[f"fault_{config.labels}"].to_numpy(), test_scores, days["system"].to_numpy(), val_scores)
  for name, value in metrics.items():
    print(f"{name:20} {value:.3f}")


if __name__ == "__main__":
  main()
