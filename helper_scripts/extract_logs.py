import time
import boto3
import argparse

# Define the log group and stream name
# Parse command-line arguments
parser = argparse.ArgumentParser(description="Extract logs from AWS CloudWatch.")
parser.add_argument("-t", "--task_id", required=True, help="Task ID to fetch logs for")
args = parser.parse_args()

task_id = args.task_id
task_id = "426915613ed94bef816b86f373fb7acd"
container_name = "eggseer"
log_group_name = "/ecs/eggseer_prediction"  # Updated log group name
log_stream_name = f"ecs/{container_name}/{task_id}"

# Fetch logs from CloudWatch
logs_client = boto3.client("logs", region_name="eu-west-1")
current_time_log = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
try:
    response = logs_client.get_log_events(
        logGroupName=log_group_name, logStreamName=log_stream_name, startFromHead=True
    )
    print("\nTask Logs:")
    log_fn = f"./aws_logs/task_{current_time_log}_{task_id}.txt"
    with open(log_fn, "w") as log_file:
        for event in response["events"]:
            message = event["message"]
            print(message)
            log_file.write(message + "\n")
    print(f"Logs saved to {log_fn}")
except logs_client.exceptions.ResourceNotFoundException:
    print(f"Log stream {log_stream_name} not found in log group {log_group_name}.")
