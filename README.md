# Fault Detection in Solar Thermal Systems using Probabilistic Reconstructions

Code for the paper [*Fault Detection in Solar Thermal Systems using Probabilistic
Reconstructions*](https://doi.org/10.1016/j.solener.2026.115474) (Ebmeier, Ludwig, Thuemmel,
Martius, Franz; Solar Energy, 2026).

The repository contains an LSTM-based β-VAE that reconstructs one day of sensor data and predicts a
mean and a variance for every value (MVE-β-VAE). Days with a low likelihood under the
reconstruction are reported as faulty. It also contains the two baselines of the paper that share
this setup: the same model without the variance (MSE-β-VAE) and a PCA reconstruction with rescaled
errors (Rescaled PCA-R). All models are trained and evaluated on
[PaSTS](https://zenodo.org/records/25322190), a dataset of domestic solar thermal systems in
operation.

## Setup

Requires Linux, [uv](https://docs.astral.sh/uv/getting-started/installation/), `wget` and
`unzip`. The data needs about 11 GB of disk space.

```bash
uv sync                       # installs Python 3.12 and all dependencies into .venv
bash preprocess/download.sh   # downloads PaSTS and writes the model inputs to data/PaSTS/
```

Run all commands from the root of the repository.

## Training

```bash
uv run python main.py                                       # MVE-β-VAE with the hyperparameters of the paper
uv run python main.py model.type=mse                        # MSE-β-VAE
uv run python main.py seed=3 model.alpha=0.1                # override any value of config/base.yaml
uv run python main.py -m seed=1,2,3 model.alpha=0.01,0.1    # several runs, one after the other
```

One run took about four hours on an NVIDIA A100. To check the installation, add
`trainer.fast_dev_run=True`, which runs a single batch.

Every run writes to its own directory in `outputs/`: the config (`.hydra/config.yaml`), the metrics
during training (`logs/metrics.csv`) and the model (`checkpoints/model.ckpt`). To use another
logger, such as Weights & Biases, replace the `CSVLogger` in `main.py`.

The paper varies two parameters, with 10 runs per value:

| Parameter | Meaning | Values |
|---|---|---|
| `model.alpha` | weight of the KL term, β = 240 · `alpha` in the paper | 0 to 0.025 in steps of 0.0025; 0.05; 0.1 to 1 in steps of 0.1 |
| `model.loss_beta` | parameter β_L of the β-NLL loss | 0 to 1 in steps of 0.1 |

## Evaluation

```bash
uv run python evaluate.py checkpoint=outputs/mve/<run>/checkpoints/model.ckpt   # a trained model
uv run python evaluate.py pca=44                                                # PCA with 44 components
uv run python evaluate.py pca=44 labels=original                                # labels before the reannotation
```

| Output | Meaning |
|---|---|
| `systemwise_f1` | F1 score per system at the threshold that is optimal on all other systems, averaged over the systems |
| `optimal_f1` | F1 score over all days at the best threshold |
| `auprc`, `auroc` | area under the precision-recall and the ROC curve |
| `p95_*`, `p99_*` | F1 scores at a threshold chosen without labels: the 95th or 99th percentile of the scores on the validation set |

Results of the paper on the reannotated labels (mean ± standard deviation over the runs):

| Method | System-wise F1 | Optimal F1 | AUC-PR | AUC-ROC |
|---|---|---|---|---|
| MVE-β-VAE  | 0.46 ± 0.01 | 0.78 ± 0.01 | 0.80 ± 0.01 | 0.90 ± < 0.01 |
| MSE-β-VAE  | 0.32 ± 0.02 | 0.72 ± 0.01 | 0.75 ± 0.01 | 0.89 ± < 0.01 |
| Rescaled PCA-R (44 components) | 0.40 | 0.76 | 0.82 | 0.91 |

The PCA results are reproduced exactly. The runs of the paper were not seeded, so newly trained
models reach similar, but not identical, values.

## Data and labels

PaSTS is split by system into 30 training, 9 validation and 44 test systems. The models are trained
and validated on days without a fault label or `Merk` flag, and tested on all days of the test
systems. A sample is one day with 1440 minutes and 8 sensors. `preprocess/preprocess.py` z-normalises
the five temperatures with the statistics of the training systems. It divides the flow rate and the
two control signals by their maximum per system and smooths them.

The fault labels of the test systems were partly revised for the paper. Both versions are in
`reannotations.csv`, which is part of version 2 of the dataset. The code uses the revised labels
unless `labels=original` is set.

## Implementation details

These details are needed to reimplement the model:

- The LSTM is a custom cell: the input and the hidden state are added and RMS-normalised, SiLU
  replaces tanh, and the layers are connected residually (`src/components/LSTM.py`).
- The mean and the variance come from two separate output heads. The variance is clamped at 1e-4.
- The negative log-likelihood of each value is clamped at 100 during training.
- The latent vector is sampled during training. For validation and testing, the mean is used.

## Repository structure

| Path | Content |
|---|---|
| `main.py`, `evaluate.py` | training and evaluation |
| `config/` | default settings of both scripts |
| `preprocess/` | download and preprocessing of PaSTS |
| `data/` | dataset and data module |
| `src/BaseModel.py` | the β-VAE: architecture, training, validation and test steps |
| `src/MVEModel.py`, `src/MSEModel.py` | output, loss and anomaly score of the two variants |
| `src/PCAModel.py` | PCA reconstruction with and without rescaled errors |
| `src/metrics.py` | detection metrics |
| `src/components/` | encoder, latent bottleneck, decoder and loss |

## Citation

```bibtex
@article{ebmeier2026fault,
  title   = {Fault Detection in Solar Thermal Systems using Probabilistic Reconstructions},
  author  = {Ebmeier, Florian and Ludwig, Nicole and Thuemmel, Jannik and Martius, Georg and Franz, Volker H.},
  journal = {Solar Energy},
  year    = {2026},
  doi     = {10.1016/j.solener.2026.115474}
}
```

## Licence

The code is released under the [MIT licence](LICENSE). PaSTS is published separately under CC BY 4.0.
