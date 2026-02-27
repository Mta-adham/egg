from ..analysis.clustering_feature_map import main as clustering_feature_map_main
from ..analysis.fast_classification import main as fast_classification_main
from ..analysis.snr_analysis import main as snr_analysis_main
from .plot_raw_transmission_inttimes_quantiles import (
    plot_raw_transmission_inttimes_quantiles,
)
from .polars_process import polars_process


def main():
    # polars_process()
    # plot_raw_transmission_inttimes_quantiles()
    fast_classification_main()
    # snr_analysis_main()
    # clustering_feature_map_main()


if __name__ == "__main__":
    main()
