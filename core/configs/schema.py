from typing import List, Literal

from pydantic.dataclasses import dataclass


@dataclass
class TimeSeriesConfig:
    batch: int
    data_path: str
    filter_is_no_measurement: bool
    egg_breed: str | None
    integration_time_ms: int
    filter_nonzero_offset_error: Literal["zero", "nonzero"] | None
    max_inc_days: int
    trim_auc_start_nm: int
    trim_auc_end_nm: int
    min_auc: float
    max_auc: float
    min_number_of_measurements: int
    label_exist: bool
    wl_axis_min_nm: int
    wl_axis_max_nm: int
    select: (
        Literal[
            "bio",
            "conven",
            "convensmaller",
            "remove_trolley_18",
            "remove_trolley_5_and_10",
            "b53_special_trays",
        ]
        | None
    )
    select_trolleys: list[int] | None
    skip_transmission_filter: bool = False
    avgteflon_denoising: bool = False
