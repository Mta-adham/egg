import numba as nb
import numpy as np
import pandas as pd
import xarray as xr
from numpy.typing import NDArray


@nb.njit(cache=True)
def _lower_bound(a, x):
    """First index i such that a[i] >= x, for 1D sorted a."""
    lo = 0
    hi = a.size
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


@nb.njit(parallel=True, fastmath=False, cache=True)
def interp_eggs_linear_const_extrap(t_sorted, X_sorted, starts, counts, t_ax, out):
    """
    For each egg segment (starts[e] : starts[e]+counts[e]) in sorted arrays,
    interpolate each of the 216 channels onto t_ax.
    Constant extrapolation outside [t0, t_last].
    """
    n_eggs = starts.size
    m = t_ax.size
    w = X_sorted.shape[1]

    for e in nb.prange(n_eggs):
        s = starts[e]
        c = counts[e]
        if c <= 0:
            continue

        t0 = t_sorted[s]
        tN = t_sorted[s + c - 1]

        if c == 1:
            # Only one sample, output constant everywhere
            for j in range(m):
                for k in range(w):
                    out[e, j, k] = X_sorted[s, k]
            continue

        for j in range(m):
            tj = t_ax[j]

            # Constant extrapolation
            if tj <= t0:
                for k in range(w):
                    out[e, j, k] = X_sorted[s, k]
                continue
            if tj >= tN:
                for k in range(w):
                    out[e, j, k] = X_sorted[s + c - 1, k]
                continue

            # Find right bracket index r such that t[r-1] < tj <= t[r]
            r = _lower_bound(t_sorted[s : s + c], tj) + s

            # Safety. With the bounds above, r should be in [s+1, s+c-1].
            if r <= s:
                for k in range(w):
                    out[e, j, k] = X_sorted[s, k]
                continue
            if r >= s + c:
                for k in range(w):
                    out[e, j, k] = X_sorted[s + c - 1, k]
                continue

            left = r - 1
            tl = t_sorted[left]
            tr = t_sorted[r]
            denom = tr - tl

            if denom == 0.0:
                # Duplicate timestamps, fall back to left value
                for k in range(w):
                    out[e, j, k] = X_sorted[left, k]
                continue

            a = (tj - tl) / denom
            for k in range(w):
                xl = X_sorted[left, k]
                xr = X_sorted[r, k]
                out[e, j, k] = xl + a * (xr - xl)


def interpolate_all_eggs_numba(
    X: NDArray[np.float64],
    egg_ids: NDArray[np.str_],
    t: NDArray[np.float64],
    t_ax: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.str_]]:
    """
    Parameters
    - X: (M, 216) float64
    - egg_ids: (M,) array-like of strings
    - t: (M,) float64
    - t_ax: (T,) float64 regular grid

    Returns
    - Y: (N, T, 216) float64
    - unique_egg_ids: (N,) array of original egg_id strings matching Y's first axis
    """
    X = np.ascontiguousarray(X, dtype=np.float64)
    t = np.ascontiguousarray(t, dtype=np.float64)
    t_ax = np.ascontiguousarray(t_ax, dtype=np.float64)

    # Map string egg_ids -> integer codes (0..N-1)
    unique_egg_ids, egg_code = np.unique(np.asarray(egg_ids), return_inverse=True)
    egg_code = egg_code.astype(np.int64)

    # Sort by (egg_code, t)
    order = np.lexsort((t, egg_code))
    egg_code_s = egg_code[order]
    t_s = t[order]
    X_s = X[order]

    # Build starts, counts per egg (contiguous groups)
    n_eggs = unique_egg_ids.size
    counts = np.bincount(egg_code_s, minlength=n_eggs).astype(np.int64)
    starts = np.empty(n_eggs, dtype=np.int64)
    starts[0] = 0
    np.cumsum(counts[:-1], out=starts[1:])

    # Output
    Y = np.empty((n_eggs, t_ax.size, X.shape[1]), dtype=np.float64)

    # Run interpolation
    interp_eggs_linear_const_extrap(t_s, X_s, starts, counts, t_ax, Y)

    return Y, unique_egg_ids


def interpolate_aggregate_from_RNN_dataset(
    da: xr.DataArray, time_grid: NDArray
) -> xr.DataArray:
    """Interpolate and aggregate time series data for each egg. Everything is in float64

    Args:
        da (xarray.DataArray): Input data array containing time series data.
        time_grid (NDArray): Array of time points to interpolate onto.
    Returns:
        xarray.DataArray: Interpolated and aggregated data array.

    """
    # Extract necessary data
    # These are the data required for da
    X = da.data
    egg_id = da.egg_id.data
    egg_id_lilo = da.egg_id_lilo.data
    t = da.t.data
    wavelength = da.wavelength.data
    sex = da.sex.data
    sex_annotation = da.sex_annotation.data

    # Perform interpolation
    Y, unique_egg_id_lilos = interpolate_all_eggs_numba(X, egg_id_lilo, t, time_grid)

    # Map back to egg_id
    egg_id_lilo_map = pd.DataFrame(
        {
            "egg_id": egg_id,
            "egg_id_lilo": egg_id_lilo,
            "sex": sex,
            "sex_annotation": sex_annotation,
        }
    )

    df_eggagg = pd.DataFrame({"egg_id_lilo": unique_egg_id_lilos, "x": list(Y)})
    df_eggagg = df_eggagg.merge(egg_id_lilo_map, on="egg_id_lilo", how="left")

    # Aggregate over lilo serial numbers
    out = (
        df_eggagg.groupby("egg_id")
        .agg({"x": "mean", "sex": "first", "sex_annotation": "first"})
        .reset_index()
    )

    # Construct new DataArray
    da_interp_new = xr.DataArray(
        data=np.stack(out["x"].to_list()),
        coords={
            "egg_id": out["egg_id"].to_list(),
            "time": time_grid,
            "wavelength": wavelength,
            "sex": ("egg_id", out["sex"].to_list()),
            "sex_annotation": ("egg_id", out["sex_annotation"].to_list()),
        },
        dims=["egg_id", "time", "wavelength"],
    )
    return da_interp_new
