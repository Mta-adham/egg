import logging

import numpy as np
import pandas as pd
import torch
import xarray as xr
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from tqdm import tqdm

from ....prediction.lib.rnn import process_rnn_dataset_1d
from ....utils import hash_dict

logger = logging.getLogger(__name__)


def drop_uniform_token(L: int) -> torch.Tensor:
    # Keep at least 2 tokens, maximally keeping all tokens
    L_to_keep = torch.randint(2, L, (1,)).item()
    inds_to_keep = torch.randperm(L)[:L_to_keep]
    return inds_to_keep


class EggRNNDataset(Dataset):
    def __init__(
        self,
        config_names: list[str],
        norm_axis: tuple[int, ...] = (0, 2),
        feature_shape: str = "NCW",
        filter_sex: bool = True,
        uniform_token_drop: bool = False,
        max_t: float | None = None,
        t_noise_std: float | None = None,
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
        self.max_t = max_t
        self.meta_keys = {
            "config_names": list(config_names),
            "feature_shape": str(feature_shape),
            "filter_sex": bool(filter_sex),
            "max_t": max_t,
        }
        self.hash_key = hash_dict(self.meta_keys)
        self.cached_path = (
            f"s3://omegga-time-series-data/rnn_data/cached/{self.hash_key}.zarr"
        )
        if feature_shape not in ["NCW", "NF"]:
            raise ValueError("feature_shape needs to be either NCW or NF.")
        self.feature_shape = feature_shape
        self.filter_sex = filter_sex
        self.uniform_token_drop = uniform_token_drop
        self.t_noise_std = t_noise_std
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
        if self.uniform_token_drop:
            L = len(row_indices)
            if L > 2:
                inds_to_keep = drop_uniform_token(L)
                row_indices = row_indices[inds_to_keep]

        X = self.X[row_indices]  # (L, F)
        y = self.y[row_indices]  # (L,)
        t = self.t[row_indices]  # (L,)
        if (self.t_noise_std is not None) and (self.t_noise_std > 0.0):
            t = t + torch.rand(1) * self.t_noise_std
        domain = self.domain[row_indices[0]]  # single domain per egg
        egg_factorized_ids = self.egg_factorized_ids[row_indices[0]]
        return X, t, y, domain, egg_factorized_ids

    def _load_multiple_datasets(self, config_names: list[str]):
        if self._cached_path_exists():
            logger.debug(
                f"Loading cached dataset from {self.cached_path} with hash {self.hash_key}"
            )
            ds_cached = xr.open_zarr(self.cached_path).compute()
            self.ds = ds_cached
            self.domain_map = {
                i: config_name for i, config_name in enumerate(config_names)
            }
        else:
            logger.debug(
                f"No cached dataset found at {self.cached_path}. Processing raw datasets."
            )

            ds_list = []
            self.domain_map = {}
            for i, config_name in enumerate(config_names):
                data_pth = f"s3://omegga-time-series-data/rnn_data/{config_name}.zarr/"
                logger.debug(f"Processing dataset: {data_pth}")
                ds_tmp = xr.open_zarr(data_pth).compute()
                if self.max_t is not None:
                    ds_tmp = ds_tmp.isel(egg_id_lilo_trank=ds_tmp["t"] <= self.max_t)
                ds_tmp_processed = process_rnn_dataset_1d(
                    ds_tmp,
                    filter_sex=self.filter_sex,
                    domain=i,
                    feature_shape=self.feature_shape,
                )
                ds_list.append(ds_tmp_processed)
                self.domain_map[i] = config_name
            ds_cat = xr.concat(ds_list, dim="egg_id_lilo_trank").astype(np.float32)
            ds_cat.attrs["meta_keys"] = self.meta_keys
            ds_cat.attrs["meta_keys_hash"] = self.hash_key
            self.ds = ds_cat  # store for reference
            logger.debug(f"Saving cached dataset to {self.cached_path}")
            self.ds.to_zarr(str(self.cached_path), mode="w")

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
        self.pos_weight = (self.y == 0.0).sum() / ((self.y == 1.0).sum()).item() + 1e-8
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
        for sample_idx, (egg_id_lilo, group) in tqdm(
            enumerate(df_index.groupby("egg_id_lilo")), desc="Building index map"
        ):
            self.index_map[sample_idx] = torch.from_numpy(group.index.to_numpy())

        # Print some statistics
        sequence_lengths = [len(indices) for indices in self.index_map.values()]
        logger.debug(
            f"Sequence length stats: min={min(sequence_lengths)}, max={max(sequence_lengths)}, mean={np.mean(sequence_lengths):.1f}"
        )

    def _cached_path_exists(self) -> bool:
        import s3fs

        fs = s3fs.S3FileSystem()
        return fs.exists(self.cached_path)


class EggRNNInferenceDataset(EggRNNDataset):
    def __init__(
        self,
        ds: xr.Dataset,
        config_name: str,
        norm_axis: tuple[int, ...] = (0, 2),
        feature_shape: str = "NCW",
    ):
        self.ds = ds
        self.norm_axis = norm_axis
        if feature_shape not in ["NCW", "NF"]:
            raise ValueError("feature_shape needs to be either NCW or NF.")
        self.feature_shape = feature_shape
        self.filter_sex = False
        self.uniform_token_drop = False
        self.t_noise_std = None
        self._load_inference_dataset(ds, config_name)
        self._organize_into_arrays()
        self._build_index_map()

    def _load_inference_dataset(self, ds: xr.Dataset, config_name: str):
        self.domain_map = {0: config_name}
        ds_processed = process_rnn_dataset_1d(
            ds=ds, filter_sex=self.filter_sex, domain=0, feature_shape="NCW"
        )
        self.ds = ds_processed.astype(np.float32)


def collate_fn(batch):
    # suppose each item is (x, y) where
    # x shape (L, F), y shape (L,) labels per time step
    xs, ts, ys, domains, egg_factorized_ids = zip(*batch)

    lengths = torch.tensor([x.shape[0] for x in xs], dtype=torch.long)
    # pad to longest sequence in batch
    x_padded = pad_sequence(xs, batch_first=True, padding_value=0.0)  # type: ignore # (N, L_max, F)
    t_padded = pad_sequence(ts, batch_first=True, padding_value=0.0)  # type: ignore
    y_padded = pad_sequence(ys, batch_first=True, padding_value=0.0)  # type: ignore # (N, L_max)

    # attention mask for padding
    N = x_padded.size(0)
    L_max = x_padded.size(1)
    idxs = torch.arange(L_max).unsqueeze(0).expand(N, L_max)
    padding_mask = idxs >= lengths.unsqueeze(1)  # True where position is padding

    return (
        x_padded,
        t_padded,
        y_padded,
        padding_mask,
        lengths,
        torch.tensor(domains),
        torch.tensor(egg_factorized_ids),
    )
