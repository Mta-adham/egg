LOCAL_DATA_ROOT="/data"
aws s3 sync s3://omegga-sexed-data/everything/data_check/ "$LOCAL_DATA_ROOT/omegga-sexed-data/everything/data_check/"
