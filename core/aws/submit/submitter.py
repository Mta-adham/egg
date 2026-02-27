import logging
import pprint as pp
import subprocess
import time
from dataclasses import dataclass, field
from typing import Literal

import boto3
from omegaconf import DictConfig, OmegaConf

from ...env import ENV_DICT
from .ecr_pusher import ECRPusher, ECRPusherConfig

logger = logging.getLogger(__name__)


@dataclass
class TaskConfig:
    task_name: str
    command: list[str]
    env: dict[str, str] = field(default_factory=dict)


@dataclass
class ECSConfig:
    region_name: str = "eu-west-1"
    cluster_name: str = "arn:aws:ecs:eu-west-1:739526891852:cluster/omegga_dev"
    task_definition: str = "eggseer_prediction:22"
    subnets: list[str] = field(
        default_factory=lambda: [
            "subnet-0fddcb1b66c6912c9",
            "subnet-0d7a44ce0d4fa10b4",
            "subnet-0ba503b8d01fe0417",
        ]
    )
    security_groups: list[str] = field(default_factory=lambda: ["sg-0afe08cdf0c4be54e"])
    awslogs_group: str = "/ecs/eggseer_prediction"
    awslogs_stream_prefix: str = "ecs"
    container_name: str = "eggseer"
    launchType: Literal["FARGATE", "EC2"] = "FARGATE"
    assignPublicIp: bool = False


@dataclass
class SubmitterConfig:
    ecs: ECSConfig
    task: TaskConfig
    ecr_pusher: ECRPusherConfig
    push: bool = True
    follow_log: bool = True

    @staticmethod
    def instantiate_config(cfg_submitter: DictConfig) -> "SubmitterConfig":
        return SubmitterConfig(
            ecs=ECSConfig(**OmegaConf.to_container(cfg_submitter.ecs)),  # type: ignore
            task=TaskConfig(**OmegaConf.to_container(cfg_submitter.task)),  # type: ignore
            ecr_pusher=ECRPusherConfig(
                **OmegaConf.to_container(cfg_submitter.ecr_pusher)  # type: ignore
            ),
            push=cfg_submitter.push,
            follow_log=cfg_submitter.follow_log,
        )


class Submitter:
    def __init__(self, config: SubmitterConfig):
        self.config = config
        self.region = config.ecs.region_name
        self.ecs_client = boto3.client("ecs", region_name=self.region)
        self.ecr_pusher = ECRPusher(self.config.ecr_pusher)

    def run(self):
        if self.config.push:
            self.ecr_pusher.run()
        response = self.submit_task()
        if self.config.follow_log:
            self.follow_log(response)
        logger.info("Submitter run completed.")
        return response

    def submit_task(self):
        # Define the parameters
        container_name = self.config.ecs.container_name

        command_txt = " ".join(self.config.task.command)
        logger.info(f"Command overrides: {command_txt}")
        # Prepare container overrides
        container_overrides = {
            "name": container_name,
            "command": self.config.task.command,
        }
        if self.config.task.env:
            env_vars = [
                {"name": key, "value": value}
                for key, value in self.config.task.env.items()
            ]
            # env_vars.extend(
            #     [{"name": key, "value": value} for key, value in ENV_DICT.items()]
            # )
            container_overrides["environment"] = env_vars
            logger.info(f"Environment variables: {self.config.task.env}")

        # Run the ECS task
        response = self.ecs_client.run_task(
            cluster=self.config.ecs.cluster_name,
            launchType=self.config.ecs.launchType,
            taskDefinition=self.config.ecs.task_definition,
            networkConfiguration={
                "awsvpcConfiguration": {
                    "subnets": self.config.ecs.subnets,
                    "securityGroups": self.config.ecs.security_groups,
                    "assignPublicIp": "ENABLED"
                    if self.config.ecs.assignPublicIp
                    else "DISABLED",
                }
            },
            overrides={"containerOverrides": [container_overrides]},
            startedBy=self.config.task.task_name,
        )

        logger.info("Run task response:")
        pp.pprint(response)
        return response

    def follow_log(self, response: dict):
        task_arn = response["tasks"][0]["taskArn"]
        logger.info(f"Task ARN: {task_arn}")
        task_id = task_arn.split("/")[-1]
        log_following_command = [
            "aws",
            "logs",
            "tail",
            self.config.ecs.awslogs_group,
            "--region",
            self.region,
            "--log-stream-names",
            f"{self.config.ecs.awslogs_stream_prefix}/{self.config.ecs.container_name}/{task_id}",
            "--follow",
            "--format",
            "short",
        ]

        # Poll the task status
        time_pass = 0
        while True:
            response = self.ecs_client.describe_tasks(
                cluster=self.config.ecs.cluster_name, tasks=[task_arn]
            )
            task = response["tasks"][0]
            last_status = task["lastStatus"]
            current_time = time.strftime("%H:%M:%S", time.localtime())
            logger.info(
                f"[{current_time}] Task status: {last_status}. Time passed = {time_pass / 60:0.4f} mins."
            )
            if last_status == "RUNNING":
                logger.info("Task is running")

                if self.config.ecs.assignPublicIp:
                    public_ip = self.get_task_public_ip(
                        cluster=self.config.ecs.cluster_name, task_arn=task_arn
                    )
                    logger.info(f"Task public IP: {public_ip}:8501")
                    logger.info(f"Server URL: http://{public_ip}:8501")

                break
            if last_status in ["STOPPED", "DEPROVISIONING"]:
                logger.info("Task has exited or is stopped.")
                break

            time.sleep(10)  # Wait for 10 seconds before polling again
            time_pass += 10

        logger.info(
            f"Running the subprocess to follow logs for task {task_id}:\n{' '.join(log_following_command)}"
        )
        subprocess.run(log_following_command)
        logger.info("Task completed. Exiting the script.")

    def get_task_public_ip(self, cluster: str, task_arn: str) -> str | None:
        """
        Return the public IPv4 of a RUNNING ECS task.
        Assumes awsvpc + assignPublicIp=ENABLED.
        """
        ec2_client = boto3.client("ec2", region_name=self.config.ecs.region_name)

        # Describe task to find its ENI
        task = self.ecs_client.describe_tasks(cluster=cluster, tasks=[task_arn])[
            "tasks"
        ][0]
        eni_id = next(
            (
                d["value"]
                for a in task.get("attachments", [])
                if a.get("type") == "ElasticNetworkInterface"
                for d in a.get("details", [])
                if d.get("name") == "networkInterfaceId"
            ),
            None,
        )
        if not eni_id:
            return None

        # Describe ENI to read the public IP
        ni = ec2_client.describe_network_interfaces(NetworkInterfaceIds=[eni_id])[
            "NetworkInterfaces"
        ][0]
        return ni.get("Association", {}).get("PublicIp")
