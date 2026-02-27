from omegaconf import DictConfig, OmegaConf
from .submitter import SubmitterConfig
import hydra


@hydra.main(config_path="../../conf", config_name="config", version_base=None)
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    config = SubmitterConfig.instantiate_config(cfg.submitter)
    print(type(config))
    # submitter = Submitter(config)
    # submitter.run()


if __name__ == "__main__":
    main()
