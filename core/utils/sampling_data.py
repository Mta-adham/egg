import random

import polars as pl
import s3fs


def sample_s3_parquets(s3_dir: str, k: int | None = None, seed: int = 0) -> list[str]:
    fs = s3fs.S3FileSystem(anon=False)  # anon=True if public bucket
    all_paths = fs.glob(s3_dir.rstrip("/") + "/**/*.parquet")
    # turn back into s3:// urls
    all_paths = ["s3://" + str(p) for p in all_paths]
    if k is not None:
        sampled_paths = random.Random(seed).sample(all_paths, k=min(k, len(all_paths)))
    else:
        sampled_paths = all_paths
    return sampled_paths


def sample_column_unique_values(s3_dir: str, column: str) -> list:
    unique_values_list = []
    for seed in range(2):
        sampled_paths = sample_s3_parquets(s3_dir, k=10, seed=seed)
        lz = pl.scan_parquet(sampled_paths)
        unique_values = lz.select(pl.col(column).unique().sort()).collect()
        unique_values_list.append(unique_values)

    if not unique_values_list[0].equals(unique_values_list[1]):
        print(
            f"Sampled unique values for column {column} do not match between runs. Doing Full scan."
        )
        sampled_paths = sample_s3_parquets(s3_dir, k=None)
        lz = pl.scan_parquet(sampled_paths)
        unique_values = lz.select(pl.col(column).unique().sort()).collect()
    else:
        print(
            f"Sampled unique values for column {column} match between runs. Use the sampled result."
        )
        unique_values = unique_values_list[0]
    unique_values_list = unique_values[column].to_list()
    return unique_values_list
