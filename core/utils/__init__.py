# Description: Utility functions for the prediction pipeline.
# To avoid pre-mature organization, function can be first defined here. When a category of functions grows, they can be moved to a separate module.
import hashlib
import itertools
import json
import logging
from collections.abc import Generator
from datetime import datetime
from zoneinfo import ZoneInfo

from .s3_path import S3Path

__all__ = [
    "S3Path",
    "get_combinations",
    "loop_target_source_configs",
    "get_time_id",
    "leave_one_out_iterator",
    "hash_dict",
]


logger = logging.getLogger(__name__)


def get_combinations(x):
    all_combos = []
    for r in range(1, len(x) + 1):
        combs = itertools.combinations(x, r)
        for comb in combs:
            comb_list = list(comb)
            all_combos.append(comb_list)
    return all_combos


def loop_target_source_configs(
    config_list: list[str],
) -> list[tuple[str, list[list[str]]]]:
    """
    Examples
    --------

    >>> configs = ["b87", "b88", "b89"]
    >>> combos = loop_target_source_configs(configs)
    >>> for target, source_combos in combos:
    >>>     for source_combo in source_combos:
    >>>         print(f"Source combo: {source_combo}, Target: {target}")
    Source combo: ['b88'], Target: b87
    Source combo: ['b89'], Target: b87
    Source combo: ['b88', 'b89'], Target: b87
    Source combo: ['b87'], Target: b88
    Source combo: ['b89'], Target: b88
    Source combo: ['b87', 'b89'], Target: b88
    Source combo: ['b87'], Target: b89
    Source combo: ['b88'], Target: b89
    Source combo: ['b87', 'b88'], Target: b89
    """

    combos = []
    for target_config in config_list:
        others = [c for c in config_list if c != target_config]
        all_combos = get_combinations(others)
        combos.append([target_config, all_combos])
    return combos


def get_time_id() -> str:
    berlin_tz = ZoneInfo("Europe/Berlin")
    berlin_time = datetime.now(berlin_tz)

    timeid = berlin_time.strftime("%Y-%m-%d_%H-%M-%S_%z")

    return timeid


def leave_one_out_iterator(
    sources: list[str], targets: list[str]
) -> Generator[tuple[list[str], str], None, None]:
    """
    Leave-one-out iterator for cross-validation.
    For each target, yields (remaining_sources, target).

    Args:
        sources: List of available source datasets
        targets: List of target datasets to evaluate on

    Yields:
        tuple: (train_sources, eval_target) where train_sources excludes eval_target
    """
    for target in targets:
        if target in sources:
            # Remove target from sources to get training sources
            train_sources = [src for src in sources if src != target]
            yield train_sources, target
        else:
            # If target not in sources, use all sources
            yield sources, target


def hash_dict(meta_keys: dict) -> str:
    payload = json.dumps(meta_keys, sort_keys=True, separators=(",", ":"))
    meta_keys_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return meta_keys_hash
