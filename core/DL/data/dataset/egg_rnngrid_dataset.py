import logging

import numpy as np
import pandas as pd
import torch
import xarray as xr
from numpy.typing import NDArray
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from tqdm import tqdm

from ....prediction.lib.hoi_feature_extractor import HoiFeatureExtractor
from ....prediction.lib.rnn import process_rnn_dataset_1d
from ....time_series.io import create_time_grid
from ....time_series.processing.transforms.interpolate import interpolate_all_eggs_numba
from .egg_rnn_dataset import drop_uniform_token

logger = logging.getLogger(__name__)


def create_interpolated_data(
    ds: xr.Dataset,
    filter_sex: bool,
    t_start_day: float,
    t_end_day: float,
    t_step_hour: float,
) -> tuple[NDArray, NDArray[np.str_]]:
    time_grid = create_time_grid(t_start_day, t_end_day, t_step_hour)
    da = ds.eggs
    if filter_sex:
        sex_mask = ds.sex.isin(["m", "f"]).data
        X = da.data[sex_mask]
        egg_id_lilo = da.egg_id_lilo.data[sex_mask]
        t = da.t.data[sex_mask]
    else:
        X = da.data
        egg_id_lilo = da.egg_id_lilo.data
        t = da.t.data
    X_interp, unique_egg_id_lilos = interpolate_all_eggs_numba(
        X, egg_id_lilo, t, time_grid
    )
    feature_extractor = HoiFeatureExtractor(mode="NCTW", snv_axis=(2,))
    X_interp_feat, _ = feature_extractor.transform_standalone(X_interp)
    return X_interp_feat, unique_egg_id_lilos


class EggRNNGridDataset(Dataset):
    def __init__(
        self,
        config_names: list[str],
        norm_axis: tuple[int, ...] = (0, 2),
        feature_shape: str = "NCW",
        filter_sex: bool = True,
        uniform_token_drop: bool = False,
        max_t: float | None = None,
        **kwargs,
    ):
        """
        Args:
            config_names (list[str]): List of dataset config names.
            norm_axis (tuple[int, ...]):
                Dimensions to reduce. If norm_axis=(0, 2) and feature_shape = "NCW", the stats will have shape (1, C, 1). Recommended for VAE.
                if norm=(0, ) and feature_shape="NCW", the stats will have shape (1, C, W). Recommended for sexing models.
                Recommend norm_axis=(0, 2) for SpectraTransformerVAE, and norm_axis=(0,) for Transie (mean and std shape = (1, C, W)).
            feature_shape (str):
                Either NCW or NF. F = C*W as flattened features. N is actually the time steps (L) of an egg_lilo.
                Please use "NCW" for all times. Use "NF" only for specific experiments.
            filter_sex (bool): If False, non-sexed eggs will have y = np.nan. If True, non-sexed eggs are filtered out.
        """
        self.norm_axis = norm_axis
        if feature_shape not in ["NCW", "NF"]:
            raise ValueError("feature_shape needs to be either NCW or NF.")
        self.feature_shape = feature_shape
        self.filter_sex = filter_sex
        self.uniform_token_drop = uniform_token_drop
        self.max_t = max_t
        self._load_multiple_datasets(config_names)
        self._organize_into_arrays()
        self._build_index_map()

    def __len__(self) -> int:
        """Return number of unique egg_id_lilo samples."""
        return len(self.unique_egg_id_lilo)

    def __getitem__(self, idx: int):
        """
        Get sample by index.

        Args:
            idx: sample index (0 to len(dataset)-1)

        Returns:
            X (torch.Tensor): (L, C, W) or (L, F), torch.float32, input features
            t (torch.Tensor): (L, ), torch.float32, time steps
            y (torch.Tensor): (L, ), torch.float32, labels
            domain (int): torch.int64, domain index
            egg_factorized_ids (int): torch.int64, factorized egg id

        Notes:
            After Dataload with collate_fn, the batch will be:


        """
        # Get row indices for this sample
        row_indices = self.index_map[idx]
        interp_idx = self.to_interp_map[idx]
        if self.uniform_token_drop:
            L = len(row_indices)
            if L > 2:
                inds_to_keep = drop_uniform_token(L)
                row_indices = row_indices[inds_to_keep]

        X = self.X[row_indices]  # (L, F)
        X_interp = self.X_interp_feat_cat[interp_idx]
        y = self.y[row_indices]  # (L,)
        t = self.t[row_indices]  # (L,)
        domain = self.domain[row_indices[0]]  # single domain per egg
        egg_factorized_ids = self.egg_factorized_ids[row_indices[0]]
        return X, X_interp, t, y, domain, egg_factorized_ids

    def _load_multiple_datasets(self, config_names: list[str]):
        ds_list = []
        X_interp_feat_list = []
        egg_id_lilos_interp_list = []

        self.domain_map = {}
        for i, config_name in enumerate(config_names):
            data_pth = f"s3://omegga-time-series-data/rnn_data/{config_name}.zarr/"
            logger.debug(f"Processing dataset: {data_pth}")
            ds_tmp = xr.open_zarr(data_pth).compute()
            if self.max_t is not None:
                ds_tmp = ds_tmp.isel(egg_id_lilo_trank=ds_tmp["t"] <= self.max_t)

            X_interp_feat, egg_id_lilos_interp = create_interpolated_data(
                ds_tmp,
                filter_sex=self.filter_sex,
                t_start_day=4.3,
                t_end_day=6.8,
                t_step_hour=3.0,
            )

            ds_tmp_processed = process_rnn_dataset_1d(
                ds_tmp,
                filter_sex=self.filter_sex,
                domain=i,
                feature_shape=self.feature_shape,
            )
            ds_list.append(ds_tmp_processed)
            X_interp_feat_list.append(X_interp_feat)
            egg_id_lilos_interp_list.append(egg_id_lilos_interp)
            self.domain_map[i] = config_name
        ds_cat = xr.concat(ds_list, dim="egg_id_lilo_trank").astype(np.float32)
        # No need to normalize X_interp. X_interp is to be normalized by the embedding model
        self.X_interp_feat_cat = torch.from_numpy(
            np.concatenate(X_interp_feat_list, axis=0)
        ).float()
        self.egg_id_lilos_interp_cat = np.concatenate(egg_id_lilos_interp_list, axis=0)
        if len(self.egg_id_lilos_interp_cat) != len(set(self.egg_id_lilos_interp_cat)):
            raise ValueError("Non-unique egg_id_lilo values found after concatenation.")

        self.egg_id_lilos_interp_str2id_map = {
            v: k for k, v in enumerate(self.egg_id_lilos_interp_cat)
        }

        self.ds = ds_cat

    def _organize_into_arrays(self):
        num_unique_eggs = np.unique(self.ds.egg_id).shape[0]
        logger.debug(
            f"After DS concatenation: Number of unique eggs = {num_unique_eggs}"
        )

        self.X = torch.from_numpy(self.ds.eggs.data).float()
        self.t = torch.from_numpy(self.ds["t"].data).float()
        self.y = torch.from_numpy(self.ds["y"].data).float()
        self.domain = torch.from_numpy(self.ds["domain"].data).long()
        self._compute_means_stds()
        self.pos_weight = ((self.y == 0.0).sum() / (self.y == 1.0).sum()).item()
        egg_factorized_ids, unique_egg_ids = pd.factorize(self.ds["egg_id"].data)
        self.egg_factorized_ids = torch.from_numpy(egg_factorized_ids).long()
        self.factid_to_strid_map = {
            fact_id: str_id for fact_id, str_id in enumerate(unique_egg_ids)
        }
        logger.debug(f"X: Shape = {self.X.shape}, dtype = {self.X.dtype}")
        logger.debug(f"t: Shape = {self.t.shape}, dtype = {self.t.dtype}")
        logger.debug(f"y: Shape = {self.y.shape}, dtype = {self.y.dtype}")
        logger.debug(
            f"domain: Shape = {self.domain.shape}, dtype = {self.domain.dtype}"
        )
        logger.debug(f"Computed pos_weight = {self.pos_weight:.3f}")

    def _compute_means_stds(self):
        self.means = self.X.mean(dim=self.norm_axis, keepdim=True)
        self.stds = self.X.std(dim=self.norm_axis, keepdim=True) + 1e-10
        logger.debug(
            f"{self.__class__.__name__}: Computed means {self.means.shape} and stds {self.stds.shape}, axis={self.norm_axis}"
        )

    def _build_index_map(self):
        # Get unique egg_id_lilo values
        self.unique_egg_id_lilo = np.unique(self.ds["egg_id_lilo"].data)

        df_index = pd.DataFrame(
            {
                "egg_id_lilo": self.ds["egg_id_lilo"].data,
            }
        )
        self.index_map = {}
        self.to_interp_map = {}
        for sample_idx, (egg_id_lilo, group) in tqdm(
            enumerate(df_index.groupby("egg_id_lilo")), desc="Building index map"
        ):
            self.index_map[sample_idx] = torch.from_numpy(group.index.to_numpy())
            self.to_interp_map[sample_idx] = self.egg_id_lilos_interp_str2id_map[
                egg_id_lilo
            ]

        # Print some statistics
        sequence_lengths = [len(indices) for indices in self.index_map.values()]
        logger.debug(
            f"Sequence length stats: min={min(sequence_lengths)}, max={max(sequence_lengths)}, mean={np.mean(sequence_lengths):.1f}"
        )


def collate_fn_RNNGrid(batch):
    # suppose each item is (x, y) where
    # x shape (L, F), y shape (L,) labels per time step
    xs, xs_interp, ts, ys, domains, egg_factorized_ids = zip(*batch)

    lengths = torch.tensor([x.shape[0] for x in xs], dtype=torch.long)
    xs_interp_batch = torch.stack(xs_interp)  # (N, 2, T, W)
    # pad to longest sequence in batch
    x_padded = pad_sequence(xs, batch_first=True, padding_value=0.0)  # type: ignore # (N, L_max, F) or (N, L_max, C, W)
    t_padded = pad_sequence(ts, batch_first=True, padding_value=0.0)  # type: ignore
    y_padded = pad_sequence(ys, batch_first=True, padding_value=0.0)  # type: ignore # (N, L_max)

    # attention mask for padding
    N = x_padded.size(0)
    L_max = x_padded.size(1)
    idxs = torch.arange(L_max).unsqueeze(0).expand(N, L_max)
    padding_mask = idxs >= lengths.unsqueeze(1)  # True where position is padding

    return (
        x_padded,
        xs_interp_batch,
        t_padded,
        y_padded,
        padding_mask,
        lengths,
        torch.tensor(domains),
        torch.tensor(egg_factorized_ids),
    )
