"""Turn the PaSTS files into the model inputs.

Writes two files per split (train, validation, test) to data/PaSTS/:
  {split}_data.npy   sensor readings, shape (days, 1440, 8), float32
  {split}_days.csv   one row per day in the same order: system, date, both fault labels, merk
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
SOURCE_DIR = HERE / "PaSTS" / "preprocessed"
REANNOTATIONS = HERE / "reannotations.csv"
TARGET_DIR = HERE.parent / "data" / "PaSTS"

MINUTES = 1440
TEMPERATURES = ["TSA1", "TSE", "TW", "TSV", "TAM"]  # z-normalised with the training statistics
CONTROLS = ["VF", "pwm", "ctr"]  # divided by the maximum of the system and smoothed


def load_system(system: str) -> tuple[np.ndarray, pd.DataFrame]:
  """Sensor readings (days, 1440, 8) of a system and one row per day with its date and Merk flag."""
  minutes = pd.read_csv(SOURCE_DIR / f"system{system}.csv", usecols=[*TEMPERATURES, *CONTROLS, "Merk", "day"])
  if len(minutes) % MINUTES != 0:
    raise ValueError(f"System {system} has incomplete days: {len(minutes)} minutes")
  for column in CONTROLS:
    maximum = minutes[column].max()
    if maximum != 0:
      minutes[column] = (minutes[column] / maximum).rolling(window=20, min_periods=1, win_type="gaussian").mean(std=10)
  data = minutes[TEMPERATURES + CONTROLS].to_numpy().reshape(-1, MINUTES, len(TEMPERATURES + CONTROLS))
  merk = (minutes["Merk"].to_numpy().reshape(-1, MINUTES) > 0).any(axis=1)
  days = pd.DataFrame({"system": system, "date": minutes["day"].to_numpy()[::MINUTES], "merk": merk.astype(int)})
  return data, days


def rescale(data: np.ndarray, scaler: StandardScaler) -> np.ndarray:
  n = len(TEMPERATURES)
  data[..., :n] = scaler.transform(data[..., :n].reshape(-1, n)).reshape(*data.shape[:2], n)
  return data.astype(np.float32)


def add_labels(days: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
  """Attach the fault labels by system and date. Fails if a day is missing in either table."""
  merged = days.merge(labels, on=["system", "date"], how="outer", validate="one_to_one", indicator=True)
  unmatched = merged[merged["_merge"] != "both"]
  if len(unmatched) > 0:
    raise ValueError(f"{len(unmatched)} days do not match {REANNOTATIONS.name}:\n{unmatched.head()}")
  merged = days.merge(labels, on=["system", "date"], how="left")  # keeps the order of the sensor data
  return merged[["system", "date", "fault_original", "fault_reannotated", "merk"]]


def main():
  labels = pd.read_csv(REANNOTATIONS, dtype={"system": str})
  TARGET_DIR.mkdir(parents=True, exist_ok=True)
  scaler = StandardScaler()
  for split in ("train", "validation", "test"):
    split_labels = labels[labels["dataset"] == split]
    data, days = [], []
    for system in split_labels["system"].unique():
      system_data, system_days = load_system(system)
      # the scaler needs all training systems, the other splits are rescaled system by system to save memory
      data.append(system_data if split == "train" else rescale(system_data, scaler))
      days.append(system_days)
    data = np.concatenate(data)
    if split == "train":
      scaler.fit(data[..., : len(TEMPERATURES)].reshape(-1, len(TEMPERATURES)))
      data = rescale(data, scaler)
    days = add_labels(pd.concat(days, ignore_index=True), split_labels)
    np.save(TARGET_DIR / f"{split}_data.npy", data)
    days.to_csv(TARGET_DIR / f"{split}_days.csv", index=False)
    print(f"{split}: {len(days)} days of {days['system'].nunique()} systems")


if __name__ == "__main__":
  main()
