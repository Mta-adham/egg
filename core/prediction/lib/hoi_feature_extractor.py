import logging

import numpy as np
from numpy.typing import NDArray
from scipy.signal import savgol_filter

logger = logging.getLogger(__name__)


def downsample(spec_snv: NDArray, n_down: int, aver: bool) -> NDArray:
    """Downsample the spectral data by averaging or skipping values

    Args:
        spec_snv (NDArray): spectral data with shape (NumEggs, NumTimeSteps, NumWavelengths)
        n_down (int): number of values to downsample
        aver (bool): whether to downsample by averaging or skipping

    Returns:
        NDArray: downsampled spectral data with shape (NumEggs, NumTimeSteps, NumWavelengths // n_down)
    """

    # Slice the array s.t. it can be rectangular after reshape
    wl_len = spec_snv.shape[2]
    K = wl_len // n_down
    slice_len = K * n_down
    remain = wl_len % n_down
    spec_snv_sliced = spec_snv[:, :, :slice_len]

    # Use reshape to downsample
    spec_snv_sliced_rs = spec_snv_sliced.reshape(
        spec_snv_sliced.shape[0], spec_snv_sliced.shape[1], K, n_down
    )
    if aver:  # down sample by averaging
        spec_snv_sliced_down = spec_snv_sliced_rs.mean(axis=3)
        if remain > 0:  # if there are remaining values, average them and append
            remainder_arr = spec_snv[:, :, slice_len:]
            remainder_val = remainder_arr.mean(axis=2, keepdims=True)
            spec_snv_sliced_down = np.concatenate(
                [spec_snv_sliced_down, remainder_val], axis=2
            )

    else:  # down sample by taking the first value (skipping)
        spec_snv_sliced_down = spec_snv_sliced_rs[:, :, :, 0]
        if remain > 0:  # if there are remaining values, append the first one
            remainder_arr = spec_snv[:, :, [slice_len]]
            spec_snv_sliced_down = np.concatenate(
                [spec_snv_sliced_down, remainder_arr], axis=2
            )

    return spec_snv_sliced_down


def extract_spectra(
    spectra: NDArray[np.float64],
    mode: str = "NCTW",
    snv_axis: tuple = (2,),
    norm_deriv: bool = False,
) -> NDArray[np.float64]:
    """
    Extract features from spectral data.
    Args:
        spectra: (N, T, W) array of spectral data
        mode: "NF" for flattened features, "NCTW" for 2D features
        snv_axis: axes over which to compute Standard Normal Variate (SNV) normalization over (N, T, W). Use (2, ) in most cases.
        norm_deriv: whether to normalize the spectral derivative. False in most cases unless you want to experiment.
    Returns:
        X: (N, F) array of extracted features if mode=="NF"
           (N, 2, T', W') array of extracted features if mode=="NCTW"
    """

    # Normalize spectra
    means = spectra.mean(axis=snv_axis, keepdims=True)
    stds = spectra.std(axis=snv_axis, keepdims=True) + 1e-10
    spectra_norm = (spectra - means) / stds

    # Temporal Derivative
    t1 = savgol_filter(spectra_norm, 17, polyorder=2, deriv=0, axis=2)

    # Spectral Derivative
    s1 = savgol_filter(spectra, 17, polyorder=2, deriv=1, axis=2)
    if norm_deriv:
        logger.debug("Applying normalization to spectral derivative")
        s1_means = s1.mean(axis=snv_axis, keepdims=True)
        s1_stds = s1.std(axis=snv_axis, keepdims=True) + 1e-10
        s1 = (s1 - s1_means) / s1_stds

    # Downsample all features by a factor of 4
    t1_ds = downsample(t1, n_down=4, aver=True)
    s1_ds = downsample(s1, n_down=4, aver=True)

    if mode == "NCTW":
        X = np.stack([t1_ds, s1_ds], axis=1)  # -> (N, 2, T, W // 4)
    elif mode == "NF":
        xtmp1 = t1_ds.reshape(t1_ds.shape[0], -1)
        xtmp2 = s1_ds.reshape(s1_ds.shape[0], -1)
        X = np.concatenate([xtmp1, xtmp2], axis=1)  # (N, F)
    else:
        raise ValueError(f"Invalid mode: {mode}. Supported modes are 'NF' and 'NCTW'.")
    return X


class HoiFeatureExtractor:
    """
    Hoi's feature extractor for spectral data.
    """

    def __init__(
        self,
        separate_means: bool = False,
        mode: str = "NCTW",
        snv_axis: tuple = (2,),
        norm_deriv: bool = False,
    ):
        logger.debug(
            f"HoiFeatureExtractor: Initializing with separate_means={separate_means}, mode={mode}, snv_axis={snv_axis}, norm_deriv={norm_deriv}"
        )
        self.separate_means = separate_means
        self.mode = mode
        self.snv_axis = snv_axis

        self.norm_deriv = norm_deriv

    def transform_both(self, spectra_source: NDArray, spectra_target: NDArray):
        logger.debug("HoiFeatureExtractor: Transforming both source and target spectra")
        X_source = extract_spectra(
            spectra_source,
            mode=self.mode,
            snv_axis=self.snv_axis,
            norm_deriv=self.norm_deriv,
        )
        X_target = extract_spectra(
            spectra_target,
            mode=self.mode,
            snv_axis=self.snv_axis,
            norm_deriv=self.norm_deriv,
        )
        return X_source, X_target

    def transform_standalone(
        self, spectra_target: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], None]:
        logger.debug("HoiFeatureExtractor: Transforming standalone target spectra")
        X_target = extract_spectra(
            spectra_target,
            mode=self.mode,
            snv_axis=self.snv_axis,
            norm_deriv=self.norm_deriv,
        )
        return X_target, None
