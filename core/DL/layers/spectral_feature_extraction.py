import torch
import torch.nn as nn
from .savgol_filters import SGInterpLayer
from .norms import SNVLayer, MeanCenterLayer
from .pooling import AvgPoolPadded


class SpectralFeatureExtraction(nn.Module):
    def __init__(self, T: int, W: int, flatten: bool = True):
        """
        Parameters
        ----------
        T: int, number of time steps
        W: int, number of wavelengths
        flatten: bool, if True, output will be flattened to (N, 2 * T * W//4)
                 if False, output will be (N, T, 2 * W//4)
        """
        super(SpectralFeatureExtraction, self).__init__()
        self.flatten = flatten
        self.T = T  # Number of time steps
        self.W = W  # Number of wavelengths
        self.SG0 = SGInterpLayer(window_length=17, polyorder=2, deriv=0, T=T)
        self.SG1 = SGInterpLayer(window_length=17, polyorder=2, deriv=1, T=T)
        self.snv_layer = SNVLayer(normalized_shape=W)
        self.mean_center_layer = MeanCenterLayer(shape=(T, W), momentum=0.01)
        self.down_layer = AvgPoolPadded(down_factor=4)
        self.output_dim = 2 * (W // 4) * T if flatten else (T, 2 * (W // 4))

    def forward(self, x):
        """
        Parameters:
        ----------
        x: Tensor of shape (N, T, W) float32

        Returns:
        -------
        out: Tensor of shape (N, T, 2 * W//4) if flatten=False
              or (N, 2 * T * W//4) if flatten=True
        """
        # x's shape = (N, T, W)
        s0 = self.SG0(x)  # -> (N, T, W)
        s1 = self.SG1(x)  # -> (N, T, W)
        spectra_snv = self.snv_layer(s0)  # -> (N, T, W)
        spectra_snv = self.mean_center_layer(spectra_snv)  # -> (N, T, W)
        snv_down = self.down_layer(spectra_snv)  # -> (N, T, W//4)
        s1_down = self.down_layer(s1)  # -> (N, T, W//4)

        if self.flatten:
            snv_down = snv_down.flatten(start_dim=1)  # -> (N, T * W//4)
            s1_down = s1_down.flatten(start_dim=1)  # -> (N, T * W//4)
            out = torch.cat([snv_down, s1_down], dim=1)  # -> (N, 2 * T * W//4)
        else:
            out = torch.cat([snv_down, s1_down], dim=2)  # -> (N, T, 2 * W//4)

        return out


class Conv1DAcrossW(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )

    def forward(self, x):
        # x shape: (N, T, W)
        N, T, W = x.shape

        # Reshape to (N*T, 1, W) so we can apply Conv1d across W
        x = x.reshape(N * T, 1, W)

        # Apply convolution
        x = self.conv(x)  # shape: (N*T, out_channels, W*)

        # Reshape back to (N, T, W*, out_channels)
        x = x.permute(0, 2, 1)  # (N*T, W*, out_channels)
        W_new = x.shape[1]
        x = x.reshape(N, T, W_new, -1)  # (N, T, W*, out_channels)

        return x


class SpectralFeatureExtractionOpt(nn.Module):
    def __init__(self, T, W):
        """
        Parameters
        ----------
        T: int, number of time steps
        W: int, number of wavelengths
        flatten: bool, if True, output will be flattened to (N, 2 * T * W//4)
                 if False, output will be (N, T, 2 * W//4)
        """
        super().__init__()
        self.T = T  # Number of time steps
        self.W = W  # Number of wavelengths
        self.conv = Conv1DAcrossW(
            in_channels=1, out_channels=3, kernel_size=5, stride=1, padding=2
        )
        self.down_layer = AvgPoolPadded(down_factor=4)
        self.output_dim = (W // 4) * T

    def forward(self, x):
        """
        Parameters:
        ----------
        x: Tensor of shape (N, T, W) float32

        Returns:
        -------
        out: Tensor of shape (N, T, 2 * W//4) if flatten=False
              or (N, 2 * T * W//4) if flatten=True
        """
        # x's shape = (N, T, W)
        x = self.conv(x)  # -> (N, T, W, out_channels)
        x = x.mean(dim=-1)  # -> (N, T, W) by averaging across out_channels
        x = self.down_layer(x)  # -> (N, T, W//4)
        x = x.flatten(start_dim=1)  # -> (N, T * W//4)
        return x
