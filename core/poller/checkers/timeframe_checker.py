import logging

import dask.dataframe as ddf
import numpy as np
import pandas as pd

from ...utils.wrangling import concat_egg_id

logger = logging.getLogger(__name__)


class TimeframeChecker:
    def __init__(self, s3_dir: str):
        self.s3_dir = s3_dir

        self.columns = [
            "batch",
            "trolley",
            "tray_id",
            "row",
            "column",
            "inc_seconds",
        ]

        self.df = self._load_dataframe()

    def _load_dataframe(self) -> pd.DataFrame:
        df = ddf.read_parquet(self.s3_dir, columns=self.columns).compute()
        df["egg_id"] = concat_egg_id(df)
        df["t"] = df["inc_seconds"] / 3600 / 24

        return df

    def _get_timeframe(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        grouped = self.df.groupby("egg_id")["t"]
        min_ts = grouped.min().rename("t_min")
        max_ts = grouped.max().rename("t_max")

        start_max = np.max(min_ts).item()
        start_mdn = np.median(min_ts).item()
        start_min = np.min(min_ts).item()
        end_max = np.max(max_ts).item()
        end_mdn = np.median(max_ts).item()
        end_min = np.min(max_ts).item()

        return (start_min, start_mdn, start_max), (end_min, end_mdn, end_max)

    def get_timeframe(self):
        try:
            start_stats, end_stats = self._get_timeframe()
            return start_stats, end_stats
        except FileNotFoundError:
            raise FileNotFoundError(f"No data found in {self.s3_dir}.")
        except Exception as e:
            logger.error(
                f"Error checking timeframe for {self.s3_dir}: {e}", exc_info=True
            )
            raise e

    def check_early_timeframe_passed(self):
        try:
            start_stats, end_stats = self._get_timeframe()
            end_min = end_stats[0]
            info_msg = f"Current Timeframe end = {end_min:0.2f} days."
            if end_min >= 6.8:
                msg = f"✅ EARLY (day 6.8) timeframe passed. {info_msg}"
                return True, msg
            else:
                msg = f"⏳ EARLY (day 6.8) timeframe not yet passed. {info_msg} Wait for more data to arrive."

                return False, msg
        except FileNotFoundError:
            info_msg = f"No data found in {self.s3_dir}."
            msg = f"⏳ EARLY (day 6.8) timeframe not yet passed. {info_msg} Wait for data to arrive."
            return False, msg

        except Exception as e:
            logger.error(
                f"Error checking timeframe for {self.s3_dir}: {e}", exc_info=True
            )
            return (
                False,
                f"❌ Error checking timeframe for {self.s3_dir}: {e}. Please investigate.",
            )
