import logging
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import s3fs
from omegaconf import OmegaConf

from ..utils import get_time_id
from ..utils.io import load_yaml
from .schema import TimeSeriesConfig

logger = logging.getLogger(__name__)


class ConfigRouter:
    def __init__(self):
        from .. import paths

        self.configs_dir = paths.pathset["LOCAL_CONFIGS_DIR"]
        self._is_s3 = str(self.configs_dir).startswith("s3:")
        logger.debug(f"Configs directory: {self.configs_dir}")
        self.common_config = OmegaConf.create(
            load_yaml(str(self.configs_dir / "common_params.yaml"))
        )

    def get_config(self, config_name: str, **kwargs) -> dict:
        domain_pth = self.search_config_path(config_name)  # type: str
        logger.debug(f"Domain config path: {domain_pth}")
        default_pth = self.create_default_config_path(domain_pth)
        logger.debug(f"Default config path: {default_pth}")
        default_config = OmegaConf.create(load_yaml(default_pth))
        domain_config = OmegaConf.create(load_yaml(domain_pth))
        merged_config = OmegaConf.merge(
            self.common_config, default_config, domain_config
        )
        merged_supplied_config = OmegaConf.merge(merged_config, kwargs)
        # Resolve interpolated terms and reject missing values
        ts_cfg_dict_raw = OmegaConf.to_container(
            merged_supplied_config, resolve=True, throw_on_missing=True
        )

        ts_cfg_dict = cast(dict[str, Any], ts_cfg_dict_raw)  # or: Mapping[str, Any]

        ts_cfg = TimeSeriesConfig(**ts_cfg_dict)
        ts_cfg_dict = asdict(ts_cfg)
        ts_cfg_dict["config_name"] = config_name
        tag = ts_cfg_dict["config_name"] + "_" + get_time_id()
        ts_cfg_dict["tag"] = tag

        # ts_cfg_dict.update(**kwargs)  # override with kwargs
        return ts_cfg_dict

    def search_config_path(self, config_name: str) -> str:
        fs = s3fs.S3FileSystem(anon=False)
        matched_list = []

        if self._is_s3:
            # List contents of the batch directory
            dir_contents = fs.find(str(self.configs_dir))
            for pth in dir_contents:
                pathstem, ext = os.path.splitext(pth)
                cand_config_name = os.path.basename(pathstem)

                # if ext.endswith(".yaml") or ext.endswith(".yml"):
                if ext.endswith(".yaml"):
                    if cand_config_name == config_name:
                        matched_list.append(f"s3://{pth}")

        elif isinstance(self.configs_dir, Path):
            matched_list = []
            # for f in chain(
            #     self.configs_dir.rglob("*.yaml"), self.configs_dir.rglob("*.yml")
            # ):
            for f in self.configs_dir.rglob("*.yaml"):
                if f.stem == config_name:
                    matched_list.append(str(f))
        else:
            raise TypeError("configs_dir must be of type S3Path or Path")

        if len(matched_list) > 1:
            raise ValueError(
                f"Found {len(matched_list)} (not equal to exactly 1) configs:\n"
                + "\n".join(matched_list)
            )
        elif len(matched_list) == 0:
            raise FileNotFoundError(f"Config '{config_name}' not found.")

        else:
            return matched_list[0]

    def create_default_config_path(self, full_config_path: str) -> str:
        return os.path.join(os.path.dirname(full_config_path), "default.yaml")
