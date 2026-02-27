#!/bin/bash

# Check if argument is provided
if [ $# -eq 0 ]; then
    echo "Usage: $0 <s3_path>"
    echo "Example: $0 s3://omegga-time-series-data/data/egg_ds/b34_8ms.zarr/"
    exit 1
fi

# Get the S3 path from the first argument
s3_path="$1"

# Check if the path starts with s3://
if [[ ! "$s3_path" =~ ^s3:// ]]; then
    echo "Error: Path must start with 's3://'"
    exit 1
fi

# Replace s3:// with /data/ to create the destination path
dest_path="${s3_path/s3:\/\//\/data\/}"

# Print the command that will be executed
echo "Syncing from: $s3_path"
echo "Syncing to: $dest_path"
echo "Running: aws s3 sync \"$s3_path\" \"$dest_path\""

# Create the destination directory if it doesn't exist
mkdir -p "$(dirname "$dest_path")"

# Execute the AWS S3 sync command
aws s3 sync "$s3_path" "$dest_path"
