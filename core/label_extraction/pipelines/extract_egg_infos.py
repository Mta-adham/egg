from ..sheets.extract_results import ExtractResultSheet
from ..constants import sexing_google_sheet_infos
import logging
import time

logger = logging.getLogger(__name__)

all_batches = [b for b in sexing_google_sheet_infos.keys()]


def extract_egg_infos(batch: int, push: bool) -> None:
    er = ExtractResultSheet(batch)
    dfer = er.get_table()
    if push:
        save_pth = f"s3://omegga-sexed-data/egg_infos/b{batch}.csv"
        logger.debug(f"Saving egg info to {save_pth}")
        dfer.to_csv(save_pth, index=False)


def extract_egg_infos_all_batches(push: bool) -> None:
    for b in all_batches:
        logger.debug(f"===== Extracting egg info for batch {b} =====")
        extract_egg_infos(b, push)

        logger.debug("Sleeping for 10 seconds to avoid rate limiting...")
        time.sleep(10)  # Sleep to avoid rate limiting
