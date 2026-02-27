import argparse
import logging
import os
from pathlib import Path

from ..utils import S3Path
from ..utils.io import push_file

logger = logging.getLogger(__name__)

argparser = argparse.ArgumentParser()
argparser.add_argument(
    "-b",
    type=str,
)
args = argparser.parse_args()

push_s3_dir = S3Path("s3://omegga-time-series-data/configs/")
source_dir = Path(__file__).parent.resolve()


for f in source_dir.rglob("*.yaml"):
    dest_path = S3Path(
        os.path.dirname(str(push_s3_dir / str(f.relative_to(source_dir))))
    )

    if args.b is None:
        logger.info(f"Submitted {f} to {dest_path}")
        push_file(f, dest_path, None)

    elif args.b in str(f):
        logger.info(f"Submitted {f} to {dest_path}")
        push_file(f, dest_path, None)
    else:
        continue
        # print(f"Skipping {f}")
