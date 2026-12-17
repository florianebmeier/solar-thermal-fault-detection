import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class PaSTSDataset(Dataset):
  """Days of PaSTS, one sample has the shape (1440 minutes, 8 sensors).

  `days` has one row per sample: system, date, fault_original, fault_reannotated and merk.
  With `nominal_only`, all days with a fault label or a Merk flag are dropped."""

  def __init__(self, data: np.ndarray, days: pd.DataFrame, nominal_only: bool = False, device: torch.device | None = None):
    super().__init__()
    if len(data) != len(days):
      raise ValueError(f"{len(data)} days of sensor data, but {len(days)} rows of labels")
    if nominal_only:
      nominal = ((days["fault_reannotated"] == 0) & (days["merk"] == 0)).to_numpy()
      data, days = data[nominal], days[nominal].reset_index(drop=True)
    self.data = torch.from_numpy(data).to(device)
    self.days = days
    self.labels = days["fault_reannotated"].to_numpy()

  def __len__(self):
    return len(self.data)

  def __getitem__(self, index):
    return self.data[index]
