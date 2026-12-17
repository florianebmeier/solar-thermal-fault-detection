from pathlib import Path

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, SequentialSampler

from .PaSTSDataset import PaSTSDataset


class Datamodule(pl.LightningDataModule):
  """Trains and validates on nominal days only, tests on all days of the test systems."""

  def __init__(self, data_path: str, batch_size: int, device: torch.device | None = None) -> None:
    super().__init__()
    self.data_path = Path(data_path)
    self.batch_size = batch_size
    self.device = device
    self.train_dataset = self._load_split("train", nominal_only=True)
    self.val_dataset = self._load_split("validation", nominal_only=True)
    self.test_dataset = self._load_split("test", nominal_only=False)

  def _load_split(self, split: str, nominal_only: bool) -> PaSTSDataset:
    data = np.load(self.data_path / f"{split}_data.npy")
    days = pd.read_csv(self.data_path / f"{split}_days.csv", dtype={"system": str})
    return PaSTSDataset(data, days, nominal_only=nominal_only, device=self.device)

  def _make_loader(self, dataset: PaSTSDataset, shuffle: bool) -> DataLoader:
    base = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
    return DataLoader(
      dataset,
      sampler=BatchSampler(base, batch_size=self.batch_size, drop_last=False),
      batch_size=None,
      num_workers=0,  # required for data on GPU
    )

  def train_dataloader(self):
    return self._make_loader(self.train_dataset, shuffle=True)

  def val_dataloader(self):
    return self._make_loader(self.val_dataset, shuffle=False)

  def test_dataloader(self):
    return self._make_loader(self.test_dataset, shuffle=False)
