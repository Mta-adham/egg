# Argument parser
import argparse


def get_parsed_args():
    parser = argparse.ArgumentParser(
        description="Adjust prediction results based on prior and threshold."
    )
    parser.add_argument(
        "-c",
        "--csv_path",
        type=str,
        required=True,
        help="Path to the input CSV file (S3Path compatible).",
    )

    parser.add_argument(
        "-p",
        "--prior_correction_steps",
        type=int,
        default=1,
        required=False,
        help="Number of prior correction steps to apply to the prediction probabilities.",
    )

    parser.add_argument("-tn", type=str, required=False, help="Dummy task name")

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = get_parsed_args()

    print(args.csv_path)
    print(args.prior_correction_steps)
