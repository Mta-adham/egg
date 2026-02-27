import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def load_fetched_sex_labels(batch: int):
    load_df_pth = f"s3://omegga-sexed-data/sex_labels/batch{batch}_labels.csv"
    logger.debug(f"Loading sex labels from {load_df_pth}")
    df = pd.read_csv(load_df_pth)
    return df


parent_dir = Path(os.path.abspath(__file__)).parent
POSLABEL_NAME_MAP = {"sex": "female", "unfert": "unfert"}
ROW_COLUMN_MAP = pd.read_csv(str(parent_dir / "row_column_eggnumber_map.csv"))
DEFAULT_WL_AXIS_FULL = np.arange(450, 730 + 1, 1).astype(float)
DEFAULT_WL_AXIS_TRIMMED = np.arange(510, 725 + 1, 1).astype(float)
