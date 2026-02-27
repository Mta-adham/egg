from typing import Tuple
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=2, p=1):
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=True
        )
        self.act = nn.LeakyReLU(inplace=True)

    def forward(self, x):
        return self.act(self.conv(x))


class DeconvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=2, p=1, op: Tuple[int, int] = (0, 0)):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(
            in_ch,
            out_ch,
            kernel_size=k,
            stride=s,
            padding=p,
            output_padding=op,
            bias=True,
        )
        self.act = nn.LeakyReLU(inplace=True)

    def forward(self, x):
        return self.act(self.deconv(x))


class Encoder(nn.Module):
    def __init__(self, latent_dim=128, in_channels=2, ch1=8, ch2=16, ch3=16, ch4=32):
        super().__init__()

        # Expected input size: (N, 2, 21, 54)
        self.enc = nn.Sequential(
            ConvBlock(
                in_channels, ch1, k=3, s=2, p=1
            ),  # (N, 2, 21, 54) -> (N, 8, 11, 27)
            ConvBlock(ch1, ch2, k=3, s=2, p=1),  # (N, 8, 11, 27) -> (N, 16, 6, 14)
            ConvBlock(ch2, ch3, k=3, s=2, p=1),  # (N, 16, 6, 14) -> (N, 16, 3, 7)
            ConvBlock(ch3, ch4, k=3, s=2, p=1),  # (N, 16, 3, 7) -> (N, 32, 2, 4)
            nn.Flatten(start_dim=1),  # (N, 32, 2, 4) -> (N, 256)
        )

        self.enc_out_h, self.enc_out_w = 2, 4
        self.enc_out_dim = ch4 * self.enc_out_h * self.enc_out_w  # 32 by 2 by 4 = 256

        self.fc_mu = nn.Linear(
            self.enc_out_dim, latent_dim
        )  # (N, enc_out_dim=256) -> (N, latent_dim=128)
        self.fc_logvar = nn.Linear(
            self.enc_out_dim, latent_dim
        )  # (N, enc_out_dim=256) -> (N, latent_dim=128)

    def forward(self, x):
        """
        Args:
            x: (N, 2, 21, 54)
        Returns:
            enc_out: (N, 256)
        """
        out = self.enc(x)
        mu = self.fc_mu(out)
        logvar = self.fc_logvar(out)
        return mu, logvar


class Reparameterizer(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, mu, logvar):
        """
        Args:
            mu: (N, latent_dim)
            logvar: (N, latent_dim)
        Returns:
            z: (N, latent_dim)
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z


class Decoder(nn.Module):
    def __init__(
        self,
        latent_dim=128,
        enc_out_dim=256,
        input_channels=2,
        ch1=8,
        ch2=16,
        ch3=16,
        ch4=32,
    ):
        super().__init__()
        self.dec = nn.Sequential(
            nn.Linear(
                latent_dim, enc_out_dim
            ),  # (N, latent_dim=128) -> (N, enc_out_dim=256)
            nn.Unflatten(1, (ch4, 2, 4)),  # (N, enc_out_dim=256) -> (N, 32, 2, 4)
            DeconvBlock(
                ch4, ch3, k=3, s=2, p=1, op=(0, 0)
            ),  # (N, 32, 2, 4) -> (N, 16, 3, 7)
            DeconvBlock(
                ch3, ch2, k=3, s=2, p=1, op=(1, 1)
            ),  # (N, 16, 3, 7) -> (N, 16, 6, 14)
            DeconvBlock(
                ch2, ch1, k=3, s=2, p=1, op=(0, 0)
            ),  # (N, 16, 6, 14) -> (N, 8, 11, 27)
            nn.ConvTranspose2d(
                ch1,
                input_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=(0, 1),
            ),  #  (N, 8, 11, 27) ->  (N, 2, 21, 54)
        )

    def forward(self, x):
        """
        Args:
            x: (N, latent_dim=128)
        Returns:
            dec_out: (N, 2, 21, 54)
        """
        dec_out = self.dec(x)
        return dec_out


class BVAE(nn.Module):
    def __init__(self, latent_dim=128, in_channels=2, ch1=8, ch2=16, ch3=16, ch4=32):
        super().__init__()
        self.encoder = Encoder(latent_dim, in_channels, ch1, ch2, ch3, ch4)
        self.reparameterizer = Reparameterizer()
        self.decoder = Decoder(
            latent_dim, self.encoder.enc_out_dim, in_channels, ch1, ch2, ch3, ch4
        )
        self._init_weights()

    def forward(self, x):
        """
        Args:
            x: (N, 2, 21, 54)
        Returns:
            dec_out: (N, 2, 21, 54)
            mu: (N, latent_dim)
            logvar: (N, latent_dim)
            z: (N, latent_dim)
        """
        mu, logvar = self.encoder(x)
        z = self.reparameterizer(mu, logvar)
        x_hat = self.decoder(z)
        return x_hat, mu, logvar, z

    def encode(self, x):
        mu, logvar = self.encoder(x)
        return mu, logvar

    def decode(self, z):
        x_hat = self.decoder(z)
        return x_hat

    def _init_weights(self):
        """Initialize weights for all layers in the decoder"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="leaky_relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="leaky_relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="leaky_relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)


if __name__ == "__main__":
    pass
