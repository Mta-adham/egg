import s3fs
import torch

import wandb


def download_s3_file(s3_path: str, local_path: str):
    """Download file from S3 to local filesystem"""
    fs = s3fs.S3FileSystem()
    fs.download(s3_path, local_path)
    return local_path


def load_bvae_from_checkpoint(chkpt_pth: str, path_type: str, freeze: bool = True):
    from .lit_bvae import LitBVAE

    chkpt_loader = CheckpointLoader(chkpt_pth, path_type)
    model = chkpt_loader.load_checkpoint(LitBVAE, freeze=freeze)
    return model


class CheckpointLoader:
    def __init__(self, checkpoint_path: str, path_type: str = "wandb"):
        self.checkpoint_path = checkpoint_path
        self.path_type = path_type

        if self.path_type not in ["local", "s3", "wandb"]:
            raise ValueError(f"Unknown path_type: {self.path_type}")

    def load_checkpoint(self, model_cls, freeze: bool = True, **kwargs):
        chkpt_pth = self._download_checkpoint()
        if torch.cuda.is_available():
            checkpoint = torch.load(chkpt_pth)
        else:
            checkpoint = torch.load(chkpt_pth, map_location="cpu")

        means = checkpoint["state_dict"]["means"]
        stds = checkpoint["state_dict"]["stds"]
        model = model_cls.load_from_checkpoint(
            chkpt_pth, means=means, stds=stds, **kwargs
        )
        if freeze:
            for param in model.parameters():
                param.requires_grad = False
            model.eval()
        return model

    def _download_checkpoint(self) -> str:
        if self.path_type == "local":
            return self.checkpoint_path
        elif self.path_type == "s3":
            return self._download_from_s3()
        elif self.path_type == "wandb":
            return self._download_from_wandb()
        else:
            raise ValueError(f"Unknown path_type: {self.path_type}")

    def _download_from_s3(self) -> str:
        local_path = "temp_checkpoint.ckpt"
        download_s3_file(self.checkpoint_path, local_path)
        return local_path

    def _download_from_wandb(self) -> str:
        api = wandb.Api()
        artifact = api.artifact(self.checkpoint_path, type="model")
        artifact_dir = artifact.download()
        return artifact_dir + "/model.ckpt"
