import hydra
from .submit.ecr_pusher import ECRPusherConfig, ECRPusher
from omegaconf import OmegaConf


@hydra.main(
    version_base=None,
    config_path="../conf/",
    config_name="config",
)
def main(cfg):
    ecr_pusher_config = ECRPusherConfig(**cfg.submitter.ecr_pusher)
    print(OmegaConf.to_yaml(ecr_pusher_config))
    ecr_pusher = ECRPusher(config=ecr_pusher_config)
    ecr_pusher.run()


if __name__ == "__main__":
    main()
