from itertools import product

import pandas as pd
import pytest

from ..time_series_processing.wrangling import subsample_cycles


@pytest.fixture
def create_sample_dataframe():
    def _create_sample_dataframe(
        batches=["29"],
        cycle_ids=list(range(10)),
        trolleys=[1, 2, 3],
        tray_ids=[10, 20, 30],
        rows=list(range(15)),
        columns=list(range(10)),
        lilo_serial_numbers=["SN1", "SN2"],
        sub_measures=list(range(4)),
        integration_times_ms=[8],
    ):
        data = [
            d
            for d in product(
                batches,
                cycle_ids,
                trolleys,
                tray_ids,
                rows,
                columns,
                lilo_serial_numbers,
                integration_times_ms,
            )
        ]

        data = pd.DataFrame(
            data,
            columns=[
                "batch",
                "cycle_id",
                "trolley",
                "tray_id",
                "row",
                "column",
                "lilo_serial_number",
                "integration_time_ms",
            ],
        )
        data["inc_seconds"] = data.reset_index().index + 3e6
        data["sub_measure"] = data.apply(lambda a: sub_measures, axis=1)
        data = data.explode("sub_measure", ignore_index=True)
        df = pd.DataFrame(data)
        return df

    return _create_sample_dataframe


def test_subsample_cycles():
    egg_ids = ["a", "b"]
    cycle_ids = list(range(10))
    sample_data = product(egg_ids, cycle_ids)
    sample_df = pd.DataFrame(sample_data, columns=["egg_id", "cycle_id"])

    expected_data = list(product(["a"], cycle_ids[::2])) + list(
        product(["b"], cycle_ids[1::2])
    )
    expected_df = pd.DataFrame(expected_data, columns=["egg_id", "cycle_id"])

    result_df = subsample_cycles(
        sample_df, factor=2, cycle_id="cycle_id", egg_id=["egg_id"]
    )
    result_df.reset_index(drop=True, inplace=True)
    pd.testing.assert_frame_equal(result_df, expected_df, check_index_type=False)
