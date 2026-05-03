"""
models/generator.py — Generator with InstanceNorm + positional Self-Attention.

Spatial progression: 2→4→8→16→32
Attention is inserted at one of three positions controlled by config.ATTENTION_POS:
  "early" → after 2→4 block   (4x4  feature map)
  "mid"   → after 4→8 block   (8x8  feature map)   ← default
  "late"  → after 8→16 block  (16x16 feature map)
  "none"  → no attention at all (baseline ablation run)

WHY InstanceNorm OVER BatchNorm:
  BatchNorm statistics depend on the whole batch — noisy at small batch sizes.
  InstanceNorm normalises per sample per channel, fully batch-size independent.
"""
import torch, torch.nn as nn
from .attention import SelfAttention


class UpBlock(nn.Module):
    """ConvTranspose2d → InstanceNorm → ReLU  (doubles spatial size)."""
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(in_c, out_c, 4, 2, 1, bias=False),
            nn.InstanceNorm2d(out_c, affine=True),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.block(x)


class Generator(nn.Module):
    def __init__(self, latent_dim=128, features=64, channels=3, attention_pos="mid"):
        super().__init__()
        F = features
        self.project = nn.Sequential(
            nn.Linear(latent_dim, 8 * F * 2 * 2, bias=False),
            nn.ReLU(inplace=True),
        )
        # Four upsampling blocks
        self.b1 = UpBlock(8*F, 4*F)   # 2  → 4
        self.b2 = UpBlock(4*F, 2*F)   # 4  → 8
        self.b3 = UpBlock(2*F,   F)   # 8  → 16
        self.b4 = UpBlock(  F, F//2)  # 16 → 32

        # Place ONE self-attention layer based on attention_pos
        # "none" disables attention entirely for the no-attention ablation baseline
        self.attn_pos = attention_pos
        if attention_pos != "none":
            attn_channels = {"early": 4*F, "mid": 2*F, "late": F}
            self.attn = SelfAttention(attn_channels[attention_pos])
        else:
            self.attn = None

        self.out = nn.Sequential(
            nn.Conv2d(F//2, channels, 3, 1, 1, bias=False),
            nn.Tanh(),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
                nn.init.normal_(m.weight, 0.0, 0.02)
            elif isinstance(m, nn.InstanceNorm2d) and m.affine:
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias,   0.0)

    def forward(self, z):
        x = self.project(z).view(z.size(0), -1, 2, 2)
        x = self.b1(x)
        if self.attn_pos == "early": x = self.attn(x)
        x = self.b2(x)
        if self.attn_pos == "mid":   x = self.attn(x)
        x = self.b3(x)
        if self.attn_pos == "late":  x = self.attn(x)
        x = self.b4(x)
        return self.out(x)


if __name__ == "__main__":
    import sys; sys.path.insert(0, "..")
    import config
    G = Generator(config.LATENT_DIM, config.FEATURES_G,
                  config.NUM_CHANNELS, config.ATTENTION_POS)
    z = torch.randn(4, config.LATENT_DIM)
    print("Generator output:", G(z).shape)   # torch.Size([4, 3, 32, 32])
