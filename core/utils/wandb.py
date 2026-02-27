import pandas as pd
import wandb

from ..env import WANDB_API_KEY


class WandbClient:
    def __init__(self):
        wandb.login(key=WANDB_API_KEY, relogin=False)
        self.entity = "omegga_gmbh"
        self.api = wandb.Api()

    def get_all_runs_from_project(self, project: str):
        runs = self.api.runs(f"{self.entity}/{project}")
        runs_list = []
        for r in runs:
            run_id = r.id
            run_name = r.name
            state = r.state
            created_at = r.created_at
            heartbeatAt = r.heartbeatAt
            epoch = r.summary["epoch"]
            max_epochs = r.config.get("max_epochs", None)
            source_configs = r.config.get("source_configs", [])
            deploy_target_batch = r.config.get("deploy_target_batch", None)

            runs_list.append(
                {
                    "run_id": run_id,
                    "run_name": run_name,
                    "state": state,
                    "created_at": created_at,
                    "heartbeatAt": heartbeatAt,
                    "epoch": epoch,
                    "max_epochs": max_epochs,
                    "source_configs": source_configs,
                    "deploy_target_batch": deploy_target_batch,
                }
            )
        df_runs = pd.DataFrame(runs_list)

        df_runs["created_at"] = pd.to_datetime(df_runs["created_at"])
        df_runs["heartbeatAt"] = pd.to_datetime(df_runs["heartbeatAt"])
        df_runs["completed"] = (df_runs["state"] == "finished") & (
            df_runs["epoch"] == (df_runs["max_epochs"] - 1)
        )
        df_runs["running"] = (df_runs["state"] == "running") & (
            df_runs["epoch"] < (df_runs["max_epochs"] - 1)
        )

        return df_runs, runs

    def get_all_artifacts_from_run(self, project: str, run_id: str):
        run = self.api.run(f"{self.entity}/{project}/{run_id}")
        artifacts = run.logged_artifacts()

        artifacts_list = []
        for artifact in artifacts:
            artifacts_list.append(
                {
                    "artifact_id": artifact.id,
                    "artifact_name": artifact.name,
                    "artifact_type": artifact.type,
                    "artifact_version": artifact.version,
                }
            )
        df_artifacts = pd.DataFrame(artifacts_list)
        return df_artifacts
