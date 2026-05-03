"""config.py — all hyperparameters in one place."""
import os, torch

# Dataset
DATASET      = "cifar10"   # "cifar10" or "celeba"
IMAGE_SIZE   = 32
NUM_CHANNELS = 3
DATA_DIR     = "./data"

# Architecture
LATENT_DIM = 128
FEATURES_G = 128           # doubled from 64 — fixes blur
FEATURES_D = 128           # was 64 — must match generator capacity

# Training
EPOCHS       = 100         # was 50 — CIFAR-10 needs longer to converge
BATCH_SIZE   = 64          # safe for RTX 4060 even with larger generator
NUM_WORKERS  = 0           # Must be 0 on Windows

# WGAN-GP
N_CRITIC   = 5
LAMBDA_GP  = 10

# Optimizers
LR_G, LR_D         = 0.0001, 0.0002   # 2:1 ratio — safer for single important run
BETA1_G, BETA2_G    = 0.5, 0.999
BETA1_D, BETA2_D    = 0.5, 0.999

# Self-Attention position: "early"=4x4, "mid"=8x8, "late"=16x16, "none"=no attention
# Run three separate experiments changing only this line to find the best position.
# For the no-attention ablation baseline run, set this to "none"
ATTENTION_POS = "none"     # "early" | "mid" | "late" | "none"

# Logging
SAVE_INTERVAL  = 10        # saves every 10 epochs
CHECKPOINT_DIR = "./checkpoints"
SAMPLE_DIR     = "./samples"
LOG_DIR        = "./logs"

for d in [CHECKPOINT_DIR, SAMPLE_DIR, LOG_DIR, DATA_DIR]:
    os.makedirs(d, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[config] device={DEVICE}  attention_pos={ATTENTION_POS}")
