from typing import Optional

import pandas as pd


def generate_sheet_url(sheet_id: str, sheet_name: Optional[str] = None) -> str:
    """Generates a google sheets url which can be loaded by pandas. One important thing to note is if you don't specify the sheet you might end up loading the wrong data.


    Args:
        sheet_id (str): ID for the google doc you want to load, see url for an idea where you find it in the url.
        sheet_name (Optional[str], optional): Optional sheet name for google sheets with multiple sheets in document. Defaults to None.

    Returns:
        str: the url to be passed to pandas
    """
    if sheet_name is None:
        url = (
            f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid=0"
        )
    else:
        url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq?tqx=out:csv&sheet={sheet_name}"
    return url


def load_pre_incubation_measurements(
    sheet_id: str, sheet_name: str, **kwargs
) -> pd.DataFrame:
    url = generate_sheet_url(sheet_id, sheet_name)
    df = pd.read_csv(url, **kwargs)
    return df
