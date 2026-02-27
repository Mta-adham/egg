import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import savgol_coeffs


class SavitzkyGolayLayer(nn.Module):
    def __init__(self, window_length, polyorder, deriv=0, channels=1):
        super(SavitzkyGolayLayer, self).__init__()
        self.window_length = window_length
        self.pad = window_length // 2
        self.channels = channels

        # Compute SG filter coefficients
        coeffs = savgol_coeffs(window_length, polyorder, deriv=deriv)
        # print(coeffs.shape)
        coeffs = coeffs[::-1].copy()

        coeffs = torch.tensor(coeffs, dtype=torch.float32).view(1, 1, -1)

        # Create fixed convolution layer
        self.conv = nn.Conv1d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=window_length,
            groups=channels,
            bias=False,
            padding=0,  # we pad manually
        )
        with torch.no_grad():
            self.conv.weight.copy_(coeffs.repeat(channels, 1, 1))
        self.conv.weight.requires_grad = False

    def forward(self, x):
        # x: [batch_size, channels, time_steps]
        x_padded = F.pad(x, (self.pad, self.pad), mode="replicate")
        return self.conv(x_padded)


class SGInterpLayer(nn.Module):
    def __init__(
        self,
        window_length: int,
        polyorder: int,
        deriv: int = 0,
        T: int = 1,
        delta: float = 1.0,
    ):
        super().__init__()
        assert window_length % 2 == 1, "window_length must be odd"
        self.W = window_length
        self.P = window_length // 2
        self.D = deriv
        self.T = T
        self.delta = delta

        # Central SG kernel
        coeffs = savgol_coeffs(window_length, polyorder, deriv=deriv, delta=delta)
        if deriv > 0:
            coeffs = coeffs[::-1].copy()

        self.register_buffer(
            "kernel",
            torch.tensor(coeffs, dtype=torch.float32)
            .view(1, 1, window_length)
            .repeat(T, 1, 1),
        )

        # Design matrix for left padding
        xs_left = torch.arange(window_length, dtype=torch.float32)
        self.register_buffer(
            "X_left",
            torch.vander(xs_left, N=polyorder + 1, increasing=True),  # [W, P+1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: Tensor of shape (B, T, Wdim)
        out: Tensor of shape (B, T, Wdim)
        SG filter across the Wdim axis with linear extrapolation on both sides (same as scipy's savgol_filter with default mode='interp')
        """
        B, T, Wdim = x.shape
        assert T == self.T
        flat = x.reshape(B * T, Wdim)  # [B*C, Wdim]

        # LEFT extrapolation
        Yl = flat[:, : self.W]  # [B*C, W]
        cl = torch.linalg.lstsq(self.X_left, Yl.T).solution.T  # [B*C, P+1]

        xl = torch.arange(-self.P, 0, device=x.device, dtype=torch.float32)
        Vl = torch.vander(xl, N=cl.shape[1], increasing=True)  # [P, P+1]
        pad_l = (cl @ Vl.T).reshape(B, T, self.P)  # [B,C,P]

        # RIGHT extrapolation
        xr_fit = torch.arange(self.W, dtype=torch.float32)  # x = 0..W-1
        Xr = torch.vander(xr_fit, N=cl.shape[1], increasing=True)  # [W, P+1]
        Yr = flat[:, -self.W :]  # last W values
        cr = torch.linalg.lstsq(Xr, Yr.T).solution.T  # [B*C, P+1]

        xr = torch.arange(
            self.W, self.W + self.P, device=x.device, dtype=torch.float32
        )  # x = W..W+P-1
        Vr = torch.vander(xr, N=cl.shape[1], increasing=True)  # [P, P+1]
        pad_r = (cr @ Vr.T).reshape(B, T, self.P)

        # Concatenate and convolve
        x_prep = torch.cat([pad_l, x, pad_r], dim=2)  # [B,C,F+2P]
        y = F.conv1d(x_prep, self.kernel, bias=None, stride=1, padding=0, groups=T)
        return y
