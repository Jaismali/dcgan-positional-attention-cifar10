# Positional Analysis of Self-Attention in DCGAN with Instance Normalization and WGAN-GP

**ICAN 2026 | CMT Paper ID: 688**
Dr. Rudresh Shirwaikar, Jai Mali, Rohan Mandlik, Parth Kapare, Dr. Shradha Chavan — Symbiosis Skills and Professional University

---

## Overview

This repository contains the PyTorch implementation for our paper submitted to ICAN 2026. We improve the textbook DCGAN (Ahirwar 2019, Ch. 4) with three targeted modifications and conduct a positional ablation study of self-attention across four generator configurations on CIFAR-10.

**Three improvements over the textbook baseline:**
1. **Instance Normalization** replaces Batch Normalization — per-sample stability, required for WGAN-GP correctness
2. **WGAN-GP** replaces Binary Cross-Entropy — eliminates mode collapse, provides continuous gradient signal
3. **Positional Self-Attention ablation** — evaluates early (4×4), mid (8×8), and late (16×16) feature map positions alongside a no-attention baseline

---

## Results on CIFAR-10 (32×32, 90 epochs, seed 42)

| Configuration | Attn Position | FID ↓ | IS ↑ |
|---|---|---|---|
| Textbook DCGAN (BCE + BN) [baseline] | None | ~70–100 | ~3.0–4.5 |
| **Ours: WGAN-GP + IN, No Attention** | None | **47.37** | 5.92 ± 0.13 |
| Ours: + Self-Attention | Early (4×4) | 56.44 | 5.43 ± 0.11 |
| Ours: + Self-Attention | Mid (8×8) | 58.23 | 5.57 ± 0.18 |
| Ours: + Self-Attention | Late (16×16) | 50.24 | **6.18 ± 0.18** |

**Key finding:** WGAN-GP + Instance Normalization alone achieves the best FID. Self-attention does not improve FID at 32×32 resolution but improves IS at the late position — consistent with a receptive field analysis showing local convolutions already cover ~79% of output spatial extent at this scale.

Evaluated using `torch-fidelity v0.3.0` over 10,000 generated samples.

---

## Generated Samples (Epoch 90, Mid Attention)

![Generated samples at epoch 90](samples/samples_0090.png)

All 10 CIFAR-10 categories visible. Zero mode collapse.

---

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/dcgan-positional-attention-cifar10
cd dcgan-positional-attention-cifar10
pip install -r requirements.txt
```

CIFAR-10 downloads automatically on first run.

---

## Training

```bash
# No attention (best FID baseline)
python train.py --attn none

# Positional ablation
python train.py --attn early   # 4x4 feature maps
python train.py --attn mid     # 8x8 feature maps
python train.py --attn late    # 16x16 feature maps

# Resume from checkpoint
python train.py --attn mid --resume checkpoints/mid/ckpt_0050.pt
```

All runs save checkpoints to `checkpoints/<attn>/` and samples to `samples/<attn>/` every 10 epochs.

> **Note:** `NUM_WORKERS = 0` in `config.py` is required on Windows. Change to 4 on Linux/Mac.

---

## Evaluation

```bash
# Evaluate single checkpoint
python evaluate.py --checkpoint checkpoints/mid/ckpt_0090.pt --attn mid

# Full ablation (all 4 positions at once)
python evaluate.py --ablation
```

---

## Configuration

All hyperparameters are in `config.py`. Key settings:

| Parameter | Value | Notes |
|---|---|---|
| `LATENT_DIM` | 128 | Latent vector dimension |
| `FEATURES_G` | 128 | Generator base filters |
| `FEATURES_D` | 128 | Critic base filters (matched) |
| `EPOCHS` | 100 | Training epochs |
| `BATCH_SIZE` | 64 | Batch size |
| `N_CRITIC` | 5 | Critic updates per generator update |
| `LAMBDA_GP` | 10 | Gradient penalty coefficient |
| `LR_G` | 0.0001 | Generator learning rate |
| `LR_D` | 0.0002 | Critic learning rate (2:1 ratio) |
| `ATTENTION_POS` | "mid" | Change to "early", "late", or "none" |

---

## Architecture

```
Generator:  z(128) → ConvT+IN+ReLU × 4 → [Self-Attention] → Conv+Tanh → 3×32×32
Critic:     3×32×32 → Conv+IN+LeakyReLU × 4 → Flatten → Linear(1) [no sigmoid]
```

Self-attention uses C/8 channels for Q/K projections and γ initialized to 0 (pure identity at training start).

---

## Hardware & Reproducibility

- GPU: NVIDIA RTX 4060 8GB
- OS: Windows 11
- Framework: PyTorch
- Random seed: 42 (set in `config.py`)
- Training time: ~8 hours per configuration
- Evaluation: `torch-fidelity v0.3.0`

---

## Citation

```bibtex
@inproceedings{mali2026positional,
  title={Positional Analysis of Self-Attention in DCGAN with Instance Normalization and WGAN-GP},
  author={Mali, Jai and Mandlik, Rohan and Kapare, Parth},
  booktitle={6th International Conference on Artificial Intelligence-driven Computing, Analytics and Networks (ICAN 2026)},
  year={2026},
  organization={Chitkara University}
}
```

---

## References

- Ahirwar, K. (2019). *Generative Adversarial Networks Projects*, Ch. 4. Packt Publishing.
- Gulrajani et al. (2017). Improved Training of Wasserstein GANs. *NeurIPS*.
- Zhang et al. (2019). Self-Attention Generative Adversarial Networks. *ICML*.
- Ulyanov et al. (2016). Instance Normalization. *arXiv:1607.08022*.
- Lucic et al. (2018). Are GANs Created Equal? *NeurIPS*.
