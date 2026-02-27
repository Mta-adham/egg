"""Batch-specific fixes and corrections."""

import logging
import pandas as pd

logger = logging.getLogger(__name__)


def batch_50_fix(df):
    logger.debug("batch_50_fix: Removing trolley 18 and shift inc_seconds by 3 days.")
    no_mask = df["trolley"] == 18
    df_out = df[~no_mask].copy()

    t_days = df_out["inc_seconds"] / 3600 / 24
    logger.debug(
        f"batch_50_fix: t_days before fix: min={t_days.min():0.2f}, max={t_days.max():0.2f}"
    )
    df_out["inc_seconds"] = df_out["inc_seconds"] + 3 * 60 * 60 * 24

    new_t_days = df_out["inc_seconds"] / 3600 / 24
    logger.debug(
        f"batch_50_fix: t_days after fix: min={new_t_days.min():0.2f}, max={new_t_days.max():0.2f}"
    )
    return df_out


def batch_51_fix(df):
    logger.debug("batch_51_fix: Shift inc_seconds by 3 days.")
    t_days = df["inc_seconds"] / 3600 / 24
    logger.debug(
        f"batch_51_fix: t_days before fix: min={t_days.min():0.2f}, max={t_days.max():0.2f}"
    )
    df["inc_seconds"] = df["inc_seconds"] + 3 * 60 * 60 * 24

    new_t_days = df["inc_seconds"] / 3600 / 24
    logger.debug(
        f"batch_51_fix: t_days after fix: min={new_t_days.min():0.2f}, max={new_t_days.max():0.2f}"
    )
    return df


def batch_67_fix(df):
    logger.debug(
        "batch_67_fix: Applying batch 67 fix: Using only robot_serial_number=one-000001."
    )
    # invalid_mask = df["robot_serial_number"] == "000000"
    new_robot_mask = df["robot_serial_number"] == "one-000001"
    df = df[new_robot_mask].copy()
    return df


def batch_68_fix(df):
    # tray mappings for trolleys 1-5
    tray_map = {
        "366": 253,
        "344": 254,
        "308": 279,
        "249": 264,
        "30": 250,
        "301": 362,
        "256": 265,
        "149": 351,
        "128": 274,
        "261": 354,
        "305": 98,
        "248": 115,
        "303": 381,
        "238": 300,
        "227": 378,
        "289": 318,
        "150": 332,
        "252": 324,
        "27": 376,
        "14": 371,
        "92": 375,
        "57": 142,
        "341": 156,
        "64": 60,
        "70": 245,
        "180": 231,
        "82": 83,
        "85": 148,
        "177": 374,
        "367": 267,
        "368": 123,
        "340": 109,
        "342": 377,
        "299": 302,
        "25": 120,
    }
    tray_map_int = {int(k): v for k, v in tray_map.items()}

    # tray mappings for trolleys 6-10, these were flipped incorrectly because of miscommunication
    tray_flip_mapping = {
        300: 134,
        375: 327,
        83: 323,
        302: 320,
        265: 133,
        142: 329,
        374: 356,
        254: 278,
        253: 262,
        351: 365,
        378: 178,
        362: 241,
        381: 242,
        371: 257,
        376: 124,
        231: 169,
        377: 321,
        250: 315,
        115: 121,
        324: 296,
        245: 239,
        109: 322,
        123: 243,
        264: 106,
        98: 88,
        354: 335,
        332: 22,
        60: 360,
        267: 334,
        279: 173,
        274: 364,
        318: 219,
        156: 330,
        148: 319,
        120: 317,
    }

    logger.debug(
        "batch_68_fix:  Applying mapping of between tray_ids and between tray_ids and trolley."
    )
    cycle_mask = df["cycle_id"] <= 78
    trolley_mask = df["trolley"] <= 5
    selection_mask_left = cycle_mask & trolley_mask
    selection_mask_right = cycle_mask & ~trolley_mask
    df.loc[selection_mask_left, "tray_id"] = df.loc[
        selection_mask_left, "tray_id"
    ].replace(tray_map_int)
    df.loc[selection_mask_right, "tray_id"] = df.loc[
        selection_mask_right, "tray_id"
    ].replace(tray_flip_mapping)
    return df


class BatchFixManager:
    """Manages batch-specific fixes and corrections."""

    def apply_fixes(self, df: pd.DataFrame, batch: int) -> pd.DataFrame:
        """Apply batch-specific fixes to the dataframe."""

        # # Example fixes for specific batches (uncomment and implement as needed)
        # if batch == 40:
        #     logger.debug("Applying batch 40 tray_id fix")
        #     df = batch_40_tray_id_fix(df)
        # if batch == 42:
        #     logger.debug("Applying batch 42 tray_id fix")
        #     df = batch_42_tray_id_fix(df)
        logger.debug(f"{self.__class__.__name__}: Before the fix, df shape: {df.shape}")
        if batch == 67:
            df = batch_67_fix(df)
        elif batch == 68:
            df = batch_68_fix(df)
        elif batch == 50:
            df = batch_50_fix(df)
        elif batch == 51:
            df = batch_51_fix(df)

        logger.debug(f"{self.__class__.__name__}: After the fix, df shape: {df.shape}")

        return df
