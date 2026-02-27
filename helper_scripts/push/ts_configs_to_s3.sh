LOCAL_PROJECT_ROOT="/workspaces/eggseer"
LOCAL_TSCONFIG_ROOT="$LOCAL_PROJECT_ROOT/core/configs"
aws s3 cp "$LOCAL_TSCONFIG_ROOT/" "s3://omegga-time-series-data/configs/" --recursive
