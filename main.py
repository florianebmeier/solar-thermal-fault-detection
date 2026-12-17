import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

from data import Datamodule
from src import MODELS


@hydra.main(version_base=None, config_path="config", config_name="base")
def main(config: DictConfig) -> None:
  torch.set_float32_matmul_precision("medium")
  seed_everything(config.seed)
  output_dir = HydraConfig.get().runtime.output_dir
  checkpoint_dir = f"{output_dir}/checkpoints"

  trainer = Trainer(
    logger=CSVLogger(output_dir, name=None, version="logs"),  # any other Lightning logger works here as well
    callbacks=ModelCheckpoint(dirpath=checkpoint_dir, filename="model", every_n_train_steps=500, enable_version_counter=False),
    **config.trainer,
  )
  # all data is kept on the device of the model
  datamodule = Datamodule(**config.data, device=trainer.strategy.root_device)
  epoch_amount = config.trainer.max_steps // len(datamodule.train_dataloader()) + 1
  model = MODELS[config.model.type](**config.model, epoch_amount=epoch_amount)

  trainer.fit(model, datamodule)
  trainer.save_checkpoint(f"{checkpoint_dir}/model.ckpt")
  trainer.test(model, datamodule)
  print(f"Results are in {output_dir}")


if __name__ == "__main__":
  main()
