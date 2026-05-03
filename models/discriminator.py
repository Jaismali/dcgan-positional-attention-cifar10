"""
models/discriminator.py — Critic with InstanceNorm. No sigmoid (required for WGAN-GP).

Spatial progression: 32→16→8→4→2 → flatten → scalar score
"""
import torch, torch.nn as nn


class DownBlock(nn.Module):
    """Conv2d → [InstanceNorm] → LeakyReLU  (halves spatial size)."""
    def __init__(self, in_c, out_c, use_norm=True):
        super().__init__()
        layers = [nn.Conv2d(in_c, out_c, 4, 2, 1, bias=False)]
        if use_norm:
            layers.append(nn.InstanceNorm2d(out_c, affine=True))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)
    def forward(self, x): return self.block(x)


class Discriminator(nn.Module):
    def __init__(self, features=64, channels=3):
        super().__init__()
        F = features
        self.encoder = nn.Sequential(
            DownBlock(channels,  F,    use_norm=False),  # 32→16  no norm on first layer
            DownBlock(F,       2*F),                     # 16→8
            DownBlock(2*F,     4*F),                     # 8→4
            DownBlock(4*F,     8*F),                     # 4→2
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(8*F*2*2, 1),   # raw score — NO sigmoid
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None: nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.InstanceNorm2d) and m.affine:
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias,   0.0)

    def forward(self, x):
        return self.head(self.encoder(x))


if __name__ == "__main__":
    import sys; sys.path.insert(0, "..")
    import config
    D = Discriminator(config.FEATURES_D, config.NUM_CHANNELS)
    x = torch.randn(4, config.NUM_CHANNELS, config.IMAGE_SIZE, config.IMAGE_SIZE)
    print("Critic output:", D(x).shape)   # torch.Size([4, 1])
