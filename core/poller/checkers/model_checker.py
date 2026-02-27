import logging
from ...utils.wandb import WandbClient


logger = logging.getLogger(__name__)


class ModelChecker:
    def __init__(self, deploy_target_batch: int):
        self.deploy_target_batch = deploy_target_batch
        self.wandb_client = WandbClient()

    def check_existing_model_for_deploy_target_batch(
        self, project: str = "EmbeddingModel"
    ):
        df_runs, runs = self.wandb_client.get_all_runs_from_project(project=project)

        completed_runs = df_runs[
            (df_runs["deploy_target_batch"] == self.deploy_target_batch)
            & (df_runs["completed"] == True)
        ]
        running_runs = df_runs[
            (df_runs["deploy_target_batch"] == self.deploy_target_batch)
            & (df_runs["running"] == True)
        ]

        if not completed_runs.empty:
            run_idx = completed_runs["heartbeatAt"].argmax().item()
            latest_run_id = completed_runs.iloc[run_idx]["run_id"]
            to_launch = False
            to_exit = False  # Proceed to the next step
            msg = f"✅ Embedding model has been trained (run_id={latest_run_id})."

        elif not running_runs.empty:
            run_idx = running_runs["heartbeatAt"].argmax().item()
            row = running_runs.iloc[run_idx]
            latest_run_id = row["run_id"]
            epoch, max_epochs = row["epoch"], row["max_epochs"]
            to_launch = False
            to_exit = True  # Exit polling and wait for the next update
            msg = f"⏳ Embedding model is still being trained (run_id={latest_run_id}, {epoch}/{max_epochs} Epoch). Wait for the next update."

        else:
            latest_run_id = None
            to_launch = True  # Launch a new run for training
            to_exit = False  # Proceed to the next step
            msg = "⏳ No embedding model found. Launching a new task for training."

        return latest_run_id, to_launch, to_exit, msg

    def check_latest_pretrained_embed_model(self, project: str = "BaseEmbeddingModel"):
        df_runs, runs = self.wandb_client.get_all_runs_from_project(project=project)
        run_idx = df_runs[df_runs["completed"]]["heartbeatAt"].argmax().item()
        row = df_runs.iloc[run_idx]
        run_id = row["run_id"]
        df_art = self.wandb_client.get_all_artifacts_from_run(
            project=project, run_id=run_id
        )

        artifact_name = df_art[df_art["artifact_type"] == "model"].iloc[0][
            "artifact_name"
        ]
        chkpt_path = f"{self.wandb_client.entity}/{project}/{artifact_name}"
        source_configs = row["source_configs"]

        return chkpt_path, source_configs
