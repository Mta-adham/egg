LOCAL_DATA_ROOT="/data"
aws s3 sync s3://omegga-time-series-data/eggdf/ "$LOCAL_DATA_ROOT/omegga-time-series-data/eggdf/"
