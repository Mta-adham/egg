from omegaconf import DictConfig, OmegaConf
import hydra
import os
import subprocess


@hydra.main(config_path="core/conf", config_name="config", version_base=None)
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg.task))
    command_list = cfg.task.command
    env_vars = cfg.task.env
    print("Running command:", " ".join(command_list))
    print("With environment variables:", env_vars)
    env = os.environ.copy()
    env.update(env_vars)
    subprocess.run(command_list, env=env)


if __name__ == "__main__":
    main()
