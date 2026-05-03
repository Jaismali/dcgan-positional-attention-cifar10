"""
models/attention.py — Self-Attention module (our novelty).

WHY THIS IS NOVEL:
  SAGAN (Zhang 2018) showed self-attention helps large-scale GANs.
  Nobody has done a controlled positional ablation (early/mid/late)
  in a small DCGAN + WGAN-GP + InstanceNorm setup on CIFAR-10.
  That positional analysis is our specific contribution.

HOW IT WORKS:
  Standard non-local / self-attention block.
  gamma starts at 0 (pure residual), so the network can learn
  how much attention to use — it won't hurt if attention isn't needed.

  query, key: reduced channels (C//8) to keep compute low.
  value:      full channels C.
  output:     gamma * attention_output + x  (learned residual)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.query = nn.Conv2d(channels, channels // 8, kernel_size=1)
        self.key   = nn.Conv2d(channels, channels // 8, kernel_size=1)
        self.value = nn.Conv2d(channels, channels,      kernel_size=1)
        # gamma=0 means the block starts as an identity — safe to insert anywhere
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        q = self.query(x).view(B, -1, H * W).permute(0, 2, 1)  # (B, HW, C//8)
        k = self.key(x).view(B, -1, H * W)                      # (B, C//8, HW)
        attn = F.softmax(torch.bmm(q, k), dim=-1)               # (B, HW, HW)
        v = self.value(x).view(B, -1, H * W)                    # (B, C, HW)
        out = torch.bmm(v, attn.permute(0, 2, 1)).view(B, C, H, W)
        return self.gamma * out + x
