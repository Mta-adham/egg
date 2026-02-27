from omegaconf import DictConfig, OmegaConf
from core.aws.submit.submitter import SubmitterConfig, Submitter
import hydra


@hydra.main(config_path="core/conf", config_name="config", version_base=None)
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg.submitter))
    config = SubmitterConfig.instantiate_config(cfg.submitter)
    submitter = Submitter(config)
    submitter.run()


# # Command
# $ python submit.py submitter/task=standard_prediction submitter.push=false
if __name__ == "__main__":
    main()
