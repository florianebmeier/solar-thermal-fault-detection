from collections.abc import Iterable

import einops
import numpy as np
import torch
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.preprocessing import StandardScaler


class PCAModel:
  """PCA reconstruction baseline with z-normalisation of the reconstruction error (Rescaled PCA-R)."""

  def __init__(self, max_components: int = 100, random_state: int | None = 0):
    self.max_components = max_components
    self.random_state = random_state
    self.pca = None
    self.scalers = {}  # one error scaler per number of components

  def fit(self, x: torch.Tensor, n_components: int | Iterable[int] | None = None):
    """Fit the PCA once and an error scaler for every requested number of components."""
    if n_components is None:
      n_components = self.max_components
    components = [n_components] if isinstance(n_components, int) else n_components
    flat_x = self._flatten(x)
    self.pca = SklearnPCA(n_components=self.max_components, random_state=self.random_state).fit(flat_x)
    self.scalers = {n: StandardScaler().fit(self._error(flat_x, n)) for n in components}

  def evaluate(self, x: torch.Tensor, n_components: int | None = None, aggregate: bool = True, scale: bool = True):
    if self.pca is None:
      raise ValueError("PCA model has not been fitted yet. Please call fit() first.")
    if n_components is None:
      n_components = self.max_components
    if scale and n_components not in self.scalers:
      raise ValueError(f"No error scaler for {n_components} components. Pass this number to fit().")
    error = self._error(self._flatten(x), n_components)
    if scale:
      error = self.scalers[n_components].transform(error)
    error = error.reshape(x.shape)
    return error.mean(axis=(1, 2)) if aggregate else error

  def get_explained_variance_curve(self):
    if self.pca is None:
      raise ValueError("PCA model has not been fitted yet. Please call fit() first.")
    return self.pca.explained_variance_ratio_

  @staticmethod
  def _flatten(x: torch.Tensor) -> np.ndarray:
    return einops.rearrange(x, "b t f -> b (t f)").cpu().numpy()

  def _error(self, flat_x: np.ndarray, n_components: int) -> np.ndarray:
    """Squared error of the reconstruction from the first `n_components` components."""
    if not 1 <= n_components <= self.max_components:
      raise ValueError(f"n_components must be between 1 and {self.max_components}, got {n_components}.")
    if self.pca is None:
      raise ValueError("PCA model has not been fitted yet. Please call fit() first.")
    components = self.pca.components_[:n_components]
    reconstruction = self.pca.transform(flat_x)[:, :n_components] @ components + self.pca.mean_
    return (reconstruction - flat_x) ** 2
