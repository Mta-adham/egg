import logging

import lightning as L
import torch
from lightning.pytorch.callbacks import RichProgressBar
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.utilities import rank_zero_only
from omegaconf import DictConfig, OmegaConf

import wandb

from ...env import WANDB_API_KEY
from ..data.datamodule import (
    EggReconDataModule,
    EggRNNDataModule,
    EggXarrayDataModule,
    PredEmbedDataModule,
)
from ..data.datamodule.egg_rnn_datamodule import EggRNNGridDataModule
from ..litmodules.lit_bvae import LitBVAE
from ..litmodules.lit_context_transformer import LitContextTransformer
from ..litmodules.lit_daniel import LitDaniel
from ..litmodules.lit_patchy import LitPatchy
from ..litmodules.lit_perceiver import LitSpectraPerceiver
from ..litmodules.lit_spectra_transformer import LitSpectraTransformer
from ..litmodules.lit_timeshift_transformer import LitTimeshiftTransformer
from ..litmodules.load_checkpoint import CheckpointLoader

syslogger = logging.getLogger(__name__)

DATA_MODULE_MAP = {
    "EggXarrayDataModule": EggXarrayDataModule,
    "EggReconDataModule": EggReconDataModule,
    "PredEmbedDataModule": PredEmbedDataModule,
    "EggRNNDataModule": EggRNNDataModule,
    "EggRNNGridDataModule": EggRNNGridDataModule,
}

MODEL_MAP = {
    "LitBVAE": LitBVAE,
    "LitDaniel": LitDaniel,
    "LitPatchy": LitPatchy,
    "LitSpectraTransformer": LitSpectraTransformer,
    "LitSpectraPerceiver": LitSpectraPerceiver,
    "LitContextTransformer": LitContextTransformer,
    "LitTimeshiftTransformer": LitTimeshiftTransformer,
}


class Trainer:
    def __init__(self, config: DictConfig):
        self.config = config
        self._show_trainer_config()
        self.data_module = self._load_data_module(config.data_module)
        self.model = self._load_model(config.model)
        self.logger = self._load_logger()
        self._log_wandb_config()
        self.lit_trainer = self._load_lit_trainer(config.lit_trainer)

    def train(self):
        self._show_source_target_domains()
        self.lit_trainer.fit(self.model, datamodule=self.data_module)

    def _load_data_module(self, data_module_config):
        if data_module_config.data_module_name not in DATA_MODULE_MAP:
            raise ValueError(
                f"Unknown DataModule name: {data_module_config.data_module_name}"
            )
        DataModule = DATA_MODULE_MAP[data_module_config.data_module_name]
        data_module = DataModule(**data_module_config.data_module_kwargs)
        data_module.setup()
        return data_module

    def _load_model(self, model_config):
        LitModel = MODEL_MAP[model_config.model_name]
        if model_config.load_pretrained_path is None:
            syslogger.debug("Training model from scratch.")

            pos_weight = (
                self.data_module.train_dataset.pos_weight
                if self.data_module.train_dataset.pos_weight
                else 1.0
            )
            means = self.data_module.train_dataset.means
            stds = self.data_module.train_dataset.stds
            domain_map = self.data_module.val_dataset.domain_map

            if not isinstance(means, torch.Tensor):
                means = torch.from_numpy(means).to(torch.float32)
            if not isinstance(stds, torch.Tensor):
                stds = torch.from_numpy(stds).to(torch.float32)

            model = LitModel(
                means=means,
                stds=stds,
                pos_weight=pos_weight,
                domain_map=domain_map,
                **model_config.model_kwargs,
            )
        else:
            chkpt_path = model_config.load_pretrained_path
            path_type = model_config.load_pretrained_path_type
            syslogger.debug(
                f"Loading pretrained model from {chkpt_path} (path_type={path_type})"
            )
            chkpt_loader = CheckpointLoader(
                checkpoint_path=chkpt_path, path_type=path_type
            )

            model = chkpt_loader.load_checkpoint(
                LitModel, freeze=False, **model_config.model_kwargs
            )

        return model

    def _load_logger(self):
        wandb.login(key=WANDB_API_KEY)
        wandb.finish()  # in case there is an existing run
        logger = WandbLogger(
            entity="omegga_gmbh",
            name=self.config.logger.get("run_name", None),
            project=self.config.logger.project,
            log_model=self.config.logger.log_model,
            reinit=True,
        )

        return logger

    def _load_lit_trainer(self, lit_trainer_config):
        callbacks = [
            RichProgressBar(refresh_rate=1, leave=True),
        ]
        trainer = L.Trainer(
            logger=self.logger,
            callbacks=callbacks,
            **lit_trainer_config,  # type: ignore
        )
        return trainer

    def _show_trainer_config(self):
        syslogger.info(f"Trainer Config:\n{OmegaConf.to_yaml(self.config)}")

    def _show_source_target_domains(self):
        syslogger.info("========================")
        syslogger.info(f"Source Configs: (n={len(self.data_module.train_dataset)})")
        for source in self.config.data_module.data_module_kwargs.source_configs:
            syslogger.info(f"    - {source}")
        syslogger.info(f"Target Configs: (n={len(self.data_module.val_dataset)})")
        for target in self.config.data_module.data_module_kwargs.target_configs:
            syslogger.info(f"    - {target}")
        syslogger.info("========================")

    def _log_wandb_config(self):
        log_config = {
            "model_name": self.config.model.model_name,
            "model_tag": self.config.logger.model_tag,
            "load_pretrained_path": self.config.model.load_pretrained_path,
        }
        log_config.update(self.config.data_module.data_module_kwargs)
        log_config.update(self.config.lit_trainer)

        log_config.update(self.config.logger.get("extra_configs", {}))

        self.logger.experiment.config.update(log_config)
        self._log_model_script()

    @rank_zero_only
    # Externally called wandb logging should be rank zero only
    def _log_model_script(self):
        if not self.config.logger.get("scripts_to_save", None):
            for key, path in self.config.logger.scripts_to_save.items():
                syslogger.info(f"Logging model script: {key} from {path}")
                art = wandb.Artifact(key, type="code")
                art.add_file(path)
                self.logger.experiment.log_artifact(art)
