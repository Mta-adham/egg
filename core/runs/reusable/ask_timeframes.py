import zoneinfo

import numpy as np
import pandas as pd
from dask import dataframe as ddf

from core.utils.wrangling import concat_egg_id


def ask_day_range(df: pd.DataFrame):
    t_day_mins = df.groupby("egg_id")["t_days"].min()
    t_day_maxs = df.groupby("egg_id")["t_days"].max()
    min_t_start = np.around(t_day_mins.min(), 2).item()
    mid_t_start = np.around(t_day_mins.quantile(0.5), 2).item()
    max_t_start = np.around(t_day_mins.max(), 2).item()

    min_t_end = np.around(t_day_maxs.min(), 2).item()
    mid_t_end = np.around(t_day_maxs.quantile(0.5), 2).item()
    max_t_end = np.around(t_day_maxs.max(), 2).item()

    min_time_str = df["datetime"].min().strftime("%Y-%m-%d %H:%M:%S %Z")
    max_time_str = df["datetime"].max().strftime("%Y-%m-%d %H:%M:%S %Z")
    return (
        (min_t_start, mid_t_start, max_t_start),
        (min_t_end, mid_t_end, max_t_end),
        (min_time_str, max_time_str),
    )


query_columns = [
    "batch",
    "trolley",
    "tray_id",
    "row",
    "column",
    "egg_breed",
    "datetime",
    "inc_seconds",
    "integration_time_ms",
    "robot_serial_number",
]

for batch in np.arange(85, 89):
    data_dir = f"s3://omegga-processed-data/data/{batch}/relative_transmission/"

    df = ddf.read_parquet(data_dir, columns=query_columns).compute()
    df["egg_id"] = concat_egg_id(df)
    df["t_days"] = (df["inc_seconds"] / 3600 / 24).round(4)
    df["datetime"] = df["datetime"].dt.tz_convert(zoneinfo.ZoneInfo("Europe/Berlin"))
    (
        (min_t_start, mid_t_start, max_t_start),
        (min_t_end, mid_t_end, max_t_end),
        (min_time_str, max_time_str),
    ) = ask_day_range(df)
    print(f"========== Batch {batch} ===========")
    print(f"Time range (start): {min_t_start} - {max_t_start}  (mdn = {mid_t_start})")
    print(f"Time range (end): {min_t_end} - {max_t_end}  (mdn = {mid_t_end})")
    print(f"Datetime range: {min_time_str} - {max_time_str}")
    print(df["robot_serial_number"].value_counts())
    print(df["egg_breed"].value_counts())
