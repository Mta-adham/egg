from numpy.typing import NDArray
import torch
from core.DL.litmodules.load_checkpoint import CheckpointLoader
from core.DL.litmodules import LitTransformerVAE
from core.DL.data.datamodule import EggRNNDataModule
from lightning import Trainer
import pandas as pd
import umap
import logging
import numpy as np

logger = logging.getLogger("core")
logger.setLevel(logging.DEBUG)


def load_model(checkpoint_path: str):
    checkpoint_loader = CheckpointLoader(
        checkpoint_path=checkpoint_path,
        path_type="wandb",
    )
    model = checkpoint_loader.load_checkpoint(LitTransformerVAE)
    return model


def load_ds():
    data_module = EggRNNDataModule(
        source_configs=["b31_8ms_avgteflon"],
        target_configs=[
            "b31_8ms_avgteflon",
            "b32_8ms_avgteflon",
            "b33_8ms_avgteflon",
            "b34_8ms_avgteflon",
            "b35_8ms_avgteflon",
            "b36_8ms_avgteflon",
            "b38_8ms_avgteflon",
            "b37_8ms_avgteflon",
            "b40_8ms_avgteflon",
            "b41_8ms_avgteflon",
            "b42_8ms_DKW_avgteflon",
            "b42_8ms_LSL_CLASSIC_avgteflon",
            "b43_8ms_LSL_CLASSIC_zero_avgteflon",
            "b44_8ms_SANDY_zero_avgteflon",
            "b47_8ms_avgteflon",
            "b48_8ms_avgteflon",
            "b49_8ms_avgteflon",
            "b50_8ms_avgteflon",
            "b51_8ms_avgteflon",
            "b54_8ms_combined_avgteflon",
            "b59_8ms_avgteflon",
            "b60_8ms_avgteflon",
            "b63_8ms_avgteflon",
            "b65_8ms_avgteflon",
            "b66_8ms_avgteflon",
            "b67_8ms_avgteflon",
            "b68_8ms_avgteflon",
            "b70_8ms_avgteflon",
        ],
        norm_axis=(0, 2),
        feature_shape="NCW",
        filter_sex=False,
        batch_size=64,
        num_workers=0,
    )
    return data_module


def get_trainer():
    trainer = Trainer(logger=None, accelerator="auto")
    return trainer


def predict(trainer, model, datamodule) -> pd.DataFrame:
    predictions = trainer.predict(model, datamodule=datamodule)
    mus, domains, egg_factorized_ids = zip(*predictions)
    all_mus = torch.cat(mus, dim=0).cpu().numpy()
    all_domains = torch.cat(domains, dim=0).cpu().numpy()
    all_egg_ids = torch.cat(egg_factorized_ids, dim=0).cpu().numpy()
    domain_map = datamodule.val_dataset.domain_map
    df = pd.DataFrame(
        {
            "egg_factorized_id": all_egg_ids,
            "domain": all_domains,
            "mu": list(all_mus),
        }
    )
    df["config"] = df["domain"].replace(domain_map)

    agg_dict = {
        "mu": lambda x: np.stack(x).mean(axis=0),
        "domain": "first",
        "config": "first",
    }

    df = df.groupby("egg_factorized_id").agg(agg_dict).reset_index()

    return df


def reduce(mu: NDArray) -> NDArray:
    logger.info("Reducing dimensions with UMAP...")
    reducer = umap.UMAP(n_components=2, random_state=42)
    embedding = reducer.fit_transform(mu)
    return embedding


def main():
    # model_path = "omegga_gmbh/TransformerEmbedding/model-giw6b3cu:v193"
    model_path = "omegga_gmbh/TransformerEmbedding/model-zxh5sh7j:v199"
    save_path = "s3://omegga-sexed-data/everything/analysis_results/universal_embeddings/From31to70_TransformerVAE/beta1e-4.parquet"
    model = load_model(model_path)
    data_module = load_ds()
    trainer = get_trainer()

    df = predict(trainer, model, data_module)
    mu = np.stack(df["mu"].to_list())
    embedding = reduce(mu)

    logger.info("Creating DataFrame...")
    df["umap1"] = embedding[:, 0]
    df["umap2"] = embedding[:, 1]

    logger.info(f"Saving to {save_path}")
    df.to_parquet(save_path, index=False)


if __name__ == "__main__":
    main()
    logger.info("Done.")
