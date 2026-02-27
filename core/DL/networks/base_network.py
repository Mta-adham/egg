from typing import Literal
import torch
import torch.nn as nn


class BaseNetwork(nn.Module):
    def __init__(
        self,
        init_type: Literal["xavier", "kaiming"] = "xavier",
        nonlinearity: Literal[
            "leaky_relu", "relu", "linear"
        ] = "leaky_relu",  # for kaiming gain
        kaiming_mode: Literal["fan_in", "fan_out"] = "fan_in",
    ):
        super().__init__()
        self.init_type = init_type
        self.nonlinearity = nonlinearity
        self.kaiming_mode = kaiming_mode
        # Do not initialize here. Call self.apply(...) after all layers exist.

    def init_weights_(self):
        self.apply(self._weight_init_fn)

    def _weight_init_fn(self, m: nn.Module):
        with torch.no_grad():
            if isinstance(m, (nn.Conv2d, nn.Linear, nn.ConvTranspose2d)):
                if self.init_type == "xavier":
                    gain = nn.init.calculate_gain(self.nonlinearity)

                    nn.init.xavier_normal_(m.weight, gain=gain)
                else:
                    # Kaiming for ReLU-like activations
                    nn.init.kaiming_normal_(
                        m.weight,
                        mode=self.kaiming_mode,
                        nonlinearity=self.nonlinearity,
                    )
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

            elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

            elif isinstance(m, (nn.LayerNorm,)):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
