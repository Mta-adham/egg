import subprocess
from dataclasses import dataclass


@dataclass
class ECRPusherConfig:
    account_id: str = "739526891852"
    region: str = "eu-west-1"
    repo_name: str = "eggseer"
    tag: str = "latest"
    dockerfile_pth: str | None = None


class ECRPusher:
    def __init__(self, config: ECRPusherConfig):
        self.config = config

    def build_docker(self):
        command = []
        if self.config.dockerfile_pth:
            command += [
                "docker",
                "build",
                "-t",
                f"{self.config.repo_name}:{self.config.tag}",
                "-f",
                self.config.dockerfile_pth,
                ".",
            ]
        else:
            command += [
                "docker",
                "build",
                "-t",
                f"{self.config.repo_name}:{self.config.tag}",
                ".",
            ]
        return command

    def login_ecr(self):
        command = [
            "aws",
            "ecr",
            "get-login-password",
            "--region",
            self.config.region,
            "|",
            "docker",
            "login",
            "--username",
            "AWS",
            "--password-stdin",
            f"{self.config.account_id}.dkr.ecr.{self.config.region}.amazonaws.com",
        ]
        return command

    def tag_repo(self):
        command = [
            "docker",
            "tag",
            f"{self.config.repo_name}:{self.config.tag}",
            f"{self.config.account_id}.dkr.ecr.{self.config.region}.amazonaws.com/{self.config.repo_name}:{self.config.tag}",
        ]
        return command

    def push_repo(self):
        command = [
            "docker",
            "push",
            f"{self.config.account_id}.dkr.ecr.{self.config.region}.amazonaws.com/{self.config.repo_name}:{self.config.tag}",
        ]

        return command

    def run(self):
        cmd1 = self.build_docker()
        cmd2 = self.login_ecr()
        cmd3 = self.tag_repo()
        cmd4 = self.push_repo()

        for cmd in [cmd1, cmd2, cmd3, cmd4]:
            cmd_str = self._cmd_to_string(cmd)
            print(f"Running commands: {cmd_str}")
            if "|" in cmd_str:  # Handle pipe commands specially
                subprocess.run(cmd_str, shell=True, check=True)
            else:
                subprocess.run(cmd, check=True)

    def _cmd_to_string(self, cmd: list[str]) -> str:
        return " ".join(cmd)
