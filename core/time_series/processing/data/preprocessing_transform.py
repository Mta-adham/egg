import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def replace_nan_arrays(arr):
    if isinstance(arr, np.ndarray) and np.any(np.isnan(arr)):
        return np.zeros_like(arr)
    return arr


def recalculate_relative_transmission_avgteflon(
    df: pd.DataFrame, chunk_size: int = 10000
) -> pd.DataFrame:
    original_index = df.index.copy()

    logger.debug("Recalculating relative transmission using avgteflon denoising")

    # Step 1: Calculate averages efficiently (only keep what we need)
    logger.debug("Computing teflon denoised averages")
    y_teflon_denoised = (
        df["y_agg_trimmed_teflon"] - df["y_agg_trimmed_teflon_darknoise"]
    )

    avg_series = y_teflon_denoised.groupby(
        [df["lilo_serial_number"], df["inc_seconds"]]
    ).transform("mean")

    del y_teflon_denoised  # Free memory immediately

    # Step 2: Process in chunks
    results = []
    total_rows = len(df)

    for start_idx in range(0, total_rows, chunk_size):
        end_idx = min(start_idx + chunk_size, total_rows)

        chunk_number = start_idx // chunk_size

        # Log progress every 10 chunks
        if chunk_number % 10 == 0:
            logger.debug(
                f"Processing chunk {start_idx}-{end_idx} of {total_rows} (chunk {chunk_number + 1})"
            )

        # Create chunk with only needed columns
        chunk_df = df.iloc[start_idx:end_idx][
            [
                "lilo_serial_number",
                "inc_seconds",
                "y_agg_trimmed",
                "y_agg_trimmed_egg_darknoise",
                "y_agg_trimmed_teflon_darknoise",
            ]
        ].copy()

        # Add other columns that need to be preserved (if any)
        for col in df.columns:
            if col not in [
                "y_agg_trimmed",
                "y_agg_trimmed_teflon",
                "y_agg_trimmed_teflon_darknoise",
                "y_agg_trimmed_egg_darknoise",
            ]:
                chunk_df[col] = df.iloc[start_idx:end_idx][col]

        # Calculate transmission - Master
        chunk_df["y_trans"] = (
            chunk_df["y_agg_trimmed"] - chunk_df["y_agg_trimmed_egg_darknoise"]
        ) / avg_series.iloc[start_idx:end_idx]

        # Calculate transmission - Contingency for Brown Eggs Batch 87.
        # Use master if the NaN problems in "y_agg_trimmed_egg_darknoise" has been solved.
        # chunk_df["y_trans"] = (
        #     chunk_df["y_agg_trimmed"] - chunk_df["y_agg_trimmed_teflon_darknoise"]
        # ) / avg_series.iloc[start_idx:end_idx]

        chunk_df["y_trans"] = chunk_df["y_trans"].apply(replace_nan_arrays)

        # Drop unnecessary columns
        chunk_df.drop(
            columns=[
                "y_agg_trimmed",
                "y_agg_trimmed_egg_darknoise",
                "y_agg_trimmed_teflon_darknoise",
            ],
            inplace=True,
        )

        results.append(chunk_df)

    df_out = pd.concat(results, ignore_index=True)
    df_out.index = original_index

    return df_out
