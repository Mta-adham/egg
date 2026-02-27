from ...configs import ConfigRouter
from ...time_series.io import TimeSeriesDataManager
import logging

logger = logging.getLogger(__name__)


class TimeSeriesChecker:
    def __init__(self, batch: int, mode: str):
        self.batch = batch
        self.config_name = f"b{batch}_8ms_avgteflon"
        if mode not in ["early", "full"]:
            raise ValueError("Mode must be either 'early' or 'full'")
        self.mode = mode  # "early" or "full"
        if self.mode == "early":
            self.ts_config_kwargs = {
                "t_start_day": 4.3,
                "t_end_day": 6.8,
                "t_step_hour": 3,
            }
        else:
            self.ts_config_kwargs = {
                "t_start_day": 4.5,
                "t_end_day": 10.5,
                "t_step_hour": 3,
            }

    def check_time_series_config_exists(self):
        try:
            config_router = ConfigRouter()
            _ = config_router.get_config(self.config_name, **self.ts_config_kwargs)
            msg = f"✅ Found Time-series config {self.config_name} for {self.mode.upper()} timeframe."
            return True, msg
        except FileNotFoundError:
            msg = f"❌ Failed to find Time-series config {self.config_name} for {self.mode.upper()} timeframe. Please define it at s3://omegga-time-series-data/configs/"
            return False, msg

        except Exception as e:
            logger.error(
                f"Error retrieving config for batch {self.batch}: {e}", exc_info=True
            )
            msg = f"❌ Error encountered when retrieving Time-series config {self.config_name} for {self.mode.upper()} timeframe. Please check logs and investigate. Error: {e}"
            return False, msg

    def check_time_series_data_exists(self):
        config_router = ConfigRouter()
        config_dict = config_router.get_config(
            self.config_name, **self.ts_config_kwargs
        )
        tsdm = TimeSeriesDataManager()

        existing_dataset_path = tsdm.find_existing_dataset(config_dict)

        found = existing_dataset_path is not None

        if found:
            msg = f"✅ Time-series data for config {self.config_name} ({self.mode.upper()} timeframe) exists at {existing_dataset_path}."
            launch_processing = False
        else:
            msg = f"⏳ Time-series data for config {self.config_name} ({self.mode.upper()} timeframe) does not exist yet. Launch reprocessing to generate it. Please wait for the next update."
            launch_processing = True
        return found, msg, launch_processing
