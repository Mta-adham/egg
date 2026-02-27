#!/usr/bin/env python3
"""
Main entry point for the sex label extraction pipeline.
"""

import argparse
from .pipelines.extract_sex_labels import extract_sex_labels
from .pipelines.extract_egg_infos import (
    extract_egg_infos,
    extract_egg_infos_all_batches,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract sex labels from Google Sheets and process them"
    )

    parser.add_argument("--batch", type=int, help="Batch ID to process (integer)")

    parser.add_argument(
        "--push", action="store_true", help="Push results to S3 (default: False)"
    )

    parser.add_argument(
        "--mode",
        help="Processing mode. 0 = sex label extraction. 1 = egg info extraction.",
        type=int,
        default=0,
        choices=[0, 1],
    )

    parser.add_argument(
        "--all_batches",
        action="store_true",
        help="If set, process all batches (only valid for egg info extraction mode).",
    )

    args = parser.parse_args()
    return args


def main():
    args = parse_args()

    if args.mode == 0:
        # Run the extraction pipeline

        extract_sex_labels(batch=args.batch, push=args.push)
    elif args.mode == 1:
        if args.all_batches:
            extract_egg_infos_all_batches(push=args.push)
        else:
            extract_egg_infos(batch=args.batch, push=args.push)
    else:
        raise ValueError(f"Invalid mode: {args.mode}")


if __name__ == "__main__":
    main()
