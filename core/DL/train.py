import logging

import hydra
from omegaconf import DictConfig, OmegaConf

from ..paths import set_env
from ..utils import leave_one_out_iterator
from .trainers.trainer import Trainer

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../conf/DL", config_name="train")
def main(cfg: DictConfig):
    trainer_cfg = cfg.trainer
    OmegaConf.resolve(trainer_cfg)
    logger.debug(f"LOBO enabled: {cfg.lobo}")
    if cfg.lobo:
        source_configs_ori = trainer_cfg.data_module.data_module_kwargs.source_configs
        target_configs_ori = trainer_cfg.data_module.data_module_kwargs.target_configs
        for source_configs, target_config in leave_one_out_iterator(
            list(source_configs_ori), list(target_configs_ori)
        ):
            trainer_cfg.data_module.data_module_kwargs.source_configs = source_configs
            trainer_cfg.data_module.data_module_kwargs.target_configs = [target_config]
            OmegaConf.set_struct(trainer_cfg.logger.extra_configs, False)
            trainer_cfg.logger.extra_configs.update({"target_domain": target_config})
            OmegaConf.set_struct(trainer_cfg.logger.extra_configs, True)
            # trainer_cfg.logger.extra_configs.update({"target_domain": target_config})
            logger.info(f"LOBO Iteration with target_config: {target_config}")
            logger.debug(f"\nTrainer Configs:\n{OmegaConf.to_yaml(trainer_cfg)}")

            trainer = Trainer(trainer_cfg)
            trainer.train()
    else:
        logger.debug(f"\nTrainer Configs:\n{OmegaConf.to_yaml(trainer_cfg)}")
        trainer = Trainer(trainer_cfg)
        trainer.train()


if __name__ == "__main__":
    logger.setLevel(logging.DEBUG)
    set_env("fargate")
    main()
