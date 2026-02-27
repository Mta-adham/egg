# Sync logs to local every N seconds
while true; do
  aws s3 sync s3://omegga-testdata/DL/all_logs/sexing/ModelComparison/ ./all_logs/sexing/ModelComparison/
  sleep 60
done
