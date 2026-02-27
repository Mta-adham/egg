import logging

import pandas as pd
import torch
import umap
import xarray as xr
from numpy.typing import NDArray

from core import paths
from core.DL.litmodules.load_checkpoint import (
    load_bvae_from_checkpoint,
)
from core.prediction.lib.hoi_feature_extractor import HoiFeatureExtractor
from core.time_series.io.manager import TimeSeriesDataManager

paths.pathset = paths.pathdict["fargate"]
logger = logging.getLogger(__name__)

logger.setLevel(logging.DEBUG)

bvae_chkpt_path = "s3://omegga-deep-learning/all_logs/Recon/UnlabeledEmbeddings/From32to74_AvgTeflon_LitBVAE_Latent128_Beta1e-03_BCE0e+00_lr=2e-04_alpha=1e-01_seed=0/version_0/checkpoints/epoch=499-step=1487000.ckpt"
save_path = "s3://omegga-sexed-data/everything/analysis_results/universal_embeddings/From32to74_AvgTeflon_LitBVAE_Latent128_Beta1e-03_BCE0e+00_lr=2e-04_alpha=1e-01_seed=0.parquet"


def load_ds():
    source_configs = [
        # "b31_8ms_avgteflon",  # SANDY, EARLY
        "b32_8ms_avgteflon",  # SANDY, EARLY
        "b33_8ms_avgteflon",  # SANDY, EARLY
        "b34_8ms_avgteflon",  # DKW, FULL
        "b35_8ms_avgteflon",  # DKW, FULL
        "b36_8ms_avgteflon",  # DKW, FULL
        "b37_8ms_avgteflon",  # DKW, FULL
        "b38_8ms_avgteflon",  # DKW, EARLY
        "b40_8ms_avgteflon",  # DKW, FULL
        "b41_8ms_avgteflon",  # DKW, FULL
        "b42_8ms_DKW_avgteflon",  # DKW, FULL
        "b42_8ms_LSL_CLASSIC_avgteflon",  # LSL, FULL
        "b43_8ms_LSL_CLASSIC_zero_avgteflon",  # LSL, FULL
        "b44_8ms_SANDY_zero_avgteflon",  # SANDY, FULL
        "b47_8ms_avgteflon",  # SANDY, EARLY
        "b48_8ms_avgteflon",  # SANDY, EARLY
        "b49_8ms_avgteflon",  # SANDY, EARLY
        "b50_8ms_avgteflon",  # DKW, EARLY
        "b51_8ms_avgteflon",  # DKW, EARLY
        "b54_8ms_combined_avgteflon",  # SANDY, EARLY
        "b59_8ms_avgteflon",  # SANDY, EARLY
        "b60_8ms_avgteflon",  # SANDY, EARLY
        "b63_8ms_avgteflon",  # SANDY, EARLY
        "b65_8ms_avgteflon",  # SANDY, FULL
        "b66_8ms_avgteflon",  # VALO, FULL
        "b67_8ms_avgteflon",  # VALO, FULL
        "b68_8ms_avgteflon",  # DKW, FULL
        "b70_8ms_avgteflon",  # DKW, FULL
        "b73_8ms_avgteflon",  # LSL, FULL
        "b74_8ms_avgteflon",  # DKW, FULL
    ]
    config_kwargs = {"t_start_day": 4.3, "t_end_day": 6.8, "t_step_hour": 3}

    config_names = source_configs
    domain_to_config_map = {i: c for i, c in enumerate(config_names)}
    reprocess = False
    forced_reload = False
    tsdm = TimeSeriesDataManager()
    ds = tsdm.get_multiple_datasets(
        config_names, reprocess, forced_reload, **config_kwargs
    )

    return ds, domain_to_config_map


def load_model():
    logger.info("Loading model...")
    model = load_bvae_from_checkpoint(bvae_chkpt_path)
    return model


def process(ds: xr.Dataset) -> torch.Tensor:
    logger.info("Processing dataset...")
    X = ds.eggs.data
    feature_extractor = HoiFeatureExtractor(mode="NCTW", snv_axis=(2,))
    X_feat, _ = feature_extractor.transform_standalone(X)
    X_feat = torch.from_numpy(X_feat).to(torch.float32)
    return X_feat


def reduce(mu: NDArray) -> NDArray:
    logger.info("Reducing dimensions with UMAP...")
    reducer = umap.UMAP(n_components=2, random_state=42)
    embedding = reducer.fit_transform(mu)
    return embedding


def main():
    ds, domain_to_config_map = load_ds()

    model = load_model()
    X_feat = process(ds)
    with torch.no_grad():
        mu = model.predict_embed(X_feat).detach().cpu().numpy()
    embedding = reduce(mu)

    logger.info("Creating DataFrame...")
    df = pd.DataFrame(
        {
            "egg_id": ds.egg_id.data,
            "domain": ds.domain.data,
            "mu": list(mu),
            "umap_1": embedding[:, 0],
            "umap_2": embedding[:, 1],
            "sex": ds.sex.data,
            "sex_annotation": ds.sex_annotation.data,
        }
    )

    df["config"] = df["domain"].replace(domain_to_config_map)

    logger.info(f"Saving to {save_path}")
    df.to_parquet(save_path, index=False)


if __name__ == "__main__":
    main()
    logger.info("Done.")
