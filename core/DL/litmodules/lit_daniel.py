from core.DL.networks import DanielLR

from .base_binary_module import BaseBinaryModule


class LitDaniel(BaseBinaryModule):
    def __init__(
        self,
        means,
        stds,
        T,
        W,
        lr=2e-4,
        lr_epoch_step=100,
        weight_decay=0.0,
        pos_weight=1.0,
        seed=None,
        **kwargs,
    ):
        self.T = T
        self.W = W
        super().__init__(
            means=means,
            stds=stds,
            lr=lr,
            lr_epoch_step=lr_epoch_step,
            weight_decay=weight_decay,
            pos_weight=pos_weight,
            seed=seed,
            **kwargs,
        )

    def _build_model(self):
        model = DanielLR(T=self.T, W=self.W)
        return model
