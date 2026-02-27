import matplotlib.pyplot as plt
import numpy as np
import xarray as xr


def plot_rt_vs_wl(spectra, t_ax, w_ax, ax, ylim):
    # Create colormap - coolwarm goes from blue (cool) to red (warm)
    n_times = len(t_ax)
    cmap = plt.cm.coolwarm
    colors = cmap(np.linspace(0, 1, n_times))

    # Plot each time point with color coding
    line_collection = []
    for i in range(n_times):
        line = ax.plot(w_ax, spectra[i, :], color=colors[i], alpha=0.7, linewidth=1)
        line_collection.extend(line)

    # Create colorbar
    sm = plt.cm.ScalarMappable(
        cmap=cmap, norm=plt.Normalize(vmin=t_ax[0], vmax=t_ax[-1])
    )
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label("Time (days)", rotation=270, labelpad=20)

    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Intensity")
    ax.set_title(
        f"Spectral Evolution Over Time (t_day: {t_ax[0]:.1f} → {t_ax[-1]:.1f})"
    )
    ax.grid(True, alpha=0.3)
    ax.set_ylim(*ylim)


def plot_rt_vs_times(spectra, t_ax, w_ax, ax, ylim):
    # Create colormap - coolwarm goes from blue (cool) to red (warm)
    n_wls = len(w_ax)
    cmap = plt.cm.coolwarm
    colors = cmap(np.linspace(0, 1, n_wls))

    # Plot each time point with color coding
    line_collection = []
    for i in range(n_wls):
        line = ax.plot(t_ax, spectra[:, i], color=colors[i], alpha=0.7, linewidth=1)
        line_collection.extend(line)

    # Create colorbar
    sm = plt.cm.ScalarMappable(
        cmap=cmap, norm=plt.Normalize(vmin=w_ax[0], vmax=w_ax[-1])
    )
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label("Wavelength (nm)", rotation=270, labelpad=20)

    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Intensity")
    ax.set_title(
        f"Spectral Evolution Over Time (t_day: {t_ax[0]:.1f} → {t_ax[-1]:.1f})"
    )
    ax.grid(True, alpha=0.3)
    ax.set_ylim(*ylim)


class SingleEggRTPlotter:
    def __init__(
        self,
        da: xr.DataArray,
        selected_wls: list[int] | None,
        norm_mode: str,
        raw_ylim=None,
    ):
        self.da = da
        self.raw_ylim = raw_ylim
        self.selected_wls = (
            selected_wls if selected_wls is not None else [520, 580, 620, 690, 720]
        )
        self.norm_mode = norm_mode.lower()

    def plot(self, pyplot_objs: tuple | None = None):
        if pyplot_objs is None:
            fig, axes = plt.subplots(2, 1, figsize=(8, 8))
        else:
            fig, axes = pyplot_objs

        if self.norm_mode == "snv":
            da_norm = (self.da - self.da.mean(dim="wavelength")) / self.da.std(
                dim="wavelength"
            )
        elif self.norm_mode == "raw":
            da_norm = self.da
        else:
            raise ValueError(f"Unknown norm_mode: {self.norm_mode}")

        t_ax = da_norm.time
        w_ax = da_norm.wavelength
        if self.norm_mode == "raw":
            if self.raw_ylim is None:
                ylim = (0, 2)
            else:
                ylim = self.raw_ylim
        else:
            ylim = (-2, 2)
        plot_rt_vs_wl(da_norm.data, t_ax, w_ax, axes[0], ylim=ylim)

        da_norm2 = da_norm.sel(wavelength=self.selected_wls, method="nearest")
        w_ax2 = da_norm2.wavelength
        plot_rt_vs_times(da_norm2.data, t_ax, w_ax2, axes[1], ylim=ylim)
        fig.tight_layout()
        return fig, axes
