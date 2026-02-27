"""
UMAP-based unfertilized prediction implementation.
"""

import logging
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import umap
from matplotlib.ticker import MultipleLocator
from numpy.typing import NDArray
from sklearn.cluster import DBSCAN

from ...utils import S3Path
from ...utils.io import push_fig as push_fig_

logger = logging.getLogger(__name__)


class UMAPUnfertPredictor:
    """
    UMAP-based unfertilized prediction method.

    This implements the predict_unfert_umap function from the original prediction module.
    """

    def __init__(
        self,
        umap_n_components: int = 2,
        umap_random_state: int = 42,
        dbscan_eps: float = 0.5,
        dbscan_min_samples: int = 10,
    ):
        self.umap_n_components = umap_n_components
        self.umap_random_state = umap_random_state
        self.dbscan_eps = dbscan_eps
        self.dbscan_min_samples = dbscan_min_samples
        self.results = {}

    def predict(self, X_target: NDArray) -> Tuple[NDArray, NDArray]:
        """
        Predict unfertilized eggs using UMAP + DBSCAN clustering.

        Args:
            X_target: Target domain feature data, shape (n_target, n_features)

        Returns:
            Tuple of (unfert_mask, X_target_umap) where:
            - unfert_mask: Boolean array indicating unfertilized eggs, shape (n_target,)
            - X_target_umap: UMAP-transformed data, shape (n_target, n_components)
        """
        logger.debug("Predicting unfertilized eggs using UMAP method")

        # UMAP transformation
        umap_model = umap.UMAP(
            n_components=self.umap_n_components,
            random_state=self.umap_random_state,
        )
        X_target_umap = umap_model.fit_transform(X_target)
        X_target_umap = np.asarray(X_target_umap)

        self.results["X_target_umap"] = X_target_umap

        logger.debug(f"UMAP transformation completed. Shape: {X_target_umap.shape}")

        # # Clustering by algorithm
        unfert_target_pred = self._dbscan_clustering(X_target_umap)

        # # # Clustering by hand
        # unfert_target_pred = self._manual_clustering(X_target_umap)

        # Print Unfert statistics
        self.results["unfert_target_pred"] = unfert_target_pred

        n_unfert = np.sum(unfert_target_pred)
        unfert_rate = n_unfert / len(unfert_target_pred)
        logger.debug(
            f"Predicted {n_unfert}/{len(unfert_target_pred)} ({unfert_rate:.2%}) as unfertilized"
        )
        return unfert_target_pred, X_target_umap

    def _dbscan_clustering(self, X_target_umap: NDArray) -> NDArray:
        # DBSCAN clustering
        dbscan = DBSCAN(eps=self.dbscan_eps, min_samples=self.dbscan_min_samples)
        labels = dbscan.fit_predict(X_target_umap)

        # Find the biggest cluster (excluding noise label -1)
        unique, counts = np.unique(labels[labels != -1], return_counts=True)
        if len(counts) > 0:
            biggest_cluster_label = unique[np.argmax(counts)]
            logger.debug(
                f"Biggest cluster label: {biggest_cluster_label} with {np.max(counts)} samples"
            )
        else:
            biggest_cluster_label = None  # No clusters found
            logger.warning("No clusters found in DBSCAN")

        # Set unfert_target_pred = True for samples outside the biggest cluster
        if biggest_cluster_label is not None:
            unfert_target_pred = labels != biggest_cluster_label
        else:
            unfert_target_pred = np.ones_like(
                labels, dtype=bool
            )  # All are outside if no cluster found

        return unfert_target_pred

    def _manual_clustering(self, X_target_umap: NDArray) -> NDArray:
        logger.warning("Manual selection of unfert cluster is activated.")
        fert_mask = (X_target_umap[:, 0] < 10) & (X_target_umap[:, 1] > -3)
        unfert_target_pred = ~fert_mask
        return unfert_target_pred

    def plot(self):
        unfert_rate = self.results["unfert_target_pred"].mean()
        N_measured = len(self.results["unfert_target_pred"])
        N_unfert = np.sum(self.results["unfert_target_pred"])
        # Plot umap prediction
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(
            self.results["X_target_umap"][:, 0],
            self.results["X_target_umap"][:, 1],
            c=self.results["unfert_target_pred"],
            cmap="coolwarm",
            alpha=0.5,
            marker=".",
        )
        ax.set_title(
            f"UMAP projection. Unfertilized egg rate = {N_unfert}/{N_measured} ({unfert_rate:.2%})"
        )

        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.xaxis.set_major_locator(MultipleLocator(1.0))
        ax.yaxis.set_major_locator(MultipleLocator(1.0))
        ax.grid(True, which="major", alpha=0.7)
        ax.xaxis.set_minor_locator(MultipleLocator(0.5))
        ax.yaxis.set_minor_locator(MultipleLocator(0.5))
        ax.grid(True, which="minor", alpha=0.3)
        self.results["umap_fig"] = fig
        self.results["umap_ax"] = ax

    @staticmethod
    def push_fig(fig, s3_dir: S3Path, fn: str | None = None) -> None:
        fn = "umap_unfertilized_prediction.png" if fn is None else fn
        push_fig_(fig, fn, s3_dir)
