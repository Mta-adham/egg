LOCAL_DATA_ROOT="/data"
FOLDER_NAME="good_bad_eggs"
aws s3 sync "s3://omegga-sexed-data/everything/analysis_results/$FOLDER_NAME" "$LOCAL_DATA_ROOT/omegga-sexed-data/everything/analysis_results/$FOLDER_NAME"
