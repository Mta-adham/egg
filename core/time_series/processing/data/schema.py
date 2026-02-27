"""Schema manager for defining required columns based on batch and configuration."""

import logging

logger = logging.getLogger(__name__)


class ColumnSchemaManager:
    """Manages required columns based on batch number and configuration."""

    def __init__(self, config: dict):
        self.config = config

    def get_required_columns(self) -> list[str]:
        """Get required columns based on batch and configuration."""
        required_columns = [
            "valid_transmission_range_flag",
            "no_valid_integrations_flag",
            "low_auc_flag",
            "is_high_500_flag",
            "datetime",
            "inc_seconds",
            "batch",
            "cycle_id",
            "integration_time_ms",
            "egg_breed",
            "trolley",
            "tray_id",
            "row",
            "column",
            "x_trimmed",
            "y_trans",
            "sub_measure",
            "robot_serial_number",
            "lilo_serial_number",
        ]

        avgteflon_cols = [
            "y_agg_trimmed",
            "y_agg_trimmed_teflon",
            "y_agg_trimmed_teflon_darknoise",
            "y_agg_trimmed_egg_darknoise",
        ]

        if self.config["batch"] >= 40:
            required_columns.append("is_no_measurement")
        if self.config["filter_nonzero_offset_error"]:
            required_columns.append("estimated_measurement_offset")
        if self.config["avgteflon_denoising"]:
            required_columns.extend(avgteflon_cols)

        logger.debug(f"Required columns to be loaded: {required_columns}")
        return required_columns
