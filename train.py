"""
train.py — WGAN-GP training loop with InstanceNorm + Self-Attention generator.

Usage:
    python train.py                                    # fresh run
    python train.py --resume checkpoints/ckpt_0025.pt  # resume
    python train.py --attn early                       # ablation: attention position

The three attention positions to run for the ablation study:
    python train.py --attn none    → saves to samples/none/   (no-attention baseline)
    python train.py --attn early   → saves to samples/early/
    python train.py --attn mid     → saves to samples/mid/
    python train.py --attn late    → saves to samples/late/
Then evaluate each with evaluate.py to find the best position.

Training loop per batch:
  [Critic × N_CRITIC]
    loss_c = E[D(fake)] - E[D(real)] + LAMBDA_GP * GP
  [Generator × 1]
    loss_g = -E[D(G(z))]
"""
import argparse, os, torch
import config
from models import Generator, Discriminator, critic_loss, generator_loss, gradient_penalty
from utils  import get_loader, save_samples, save_checkpoint, load_checkpoint, plot_losses


def train(resume_path=None, attn_pos=None):
    pos   = attn_pos or config.ATTENTION_POS
    dev   = config.DEVICE
    s_dir = os.path.join(config.SAMPLE_DIR, pos)
    c_dir = os.path.join(config.CHECKPOINT_DIR, pos)
    os.makedirs(s_dir, exist_ok=True); os.makedirs(c_dir, exist_ok=True)

    print(f"\n{'='*55}")
    print(f"  WGAN-GP | device={dev} | attn={pos} | epochs={config.EPOCHS}")
    print(f"{'='*55}\n")

    loader = get_loader(config.DATA_DIR, config.IMAGE_SIZE,
                        config.BATCH_SIZE, config.NUM_WORKERS)

    G = Generator(config.LATENT_DIM, config.FEATURES_G,
                  config.NUM_CHANNELS, pos).to(dev)
    D = Discriminator(config.FEATURES_D, config.NUM_CHANNELS).to(dev)

    opt_g = torch.optim.Adam(G.parameters(), config.LR_G, (config.BETA1_G, config.BETA2_G))
    opt_d = torch.optim.Adam(D.parameters(), config.LR_D, (config.BETA1_D, config.BETA2_D))

    start_epoch = 0
    if resume_path:
        start_epoch = load_checkpoint(resume_path, G, D, opt_g, opt_d, dev)

    fixed_noise = torch.randn(64, config.LATENT_DIM, device=dev)
    g_losses, c_losses = [], []

    G.train(); D.train()
    for epoch in range(start_epoch, config.EPOCHS):
        for i, (real, _) in enumerate(loader):
            real = real.to(dev)
            B    = real.size(0)

            # ── Critic ─────────────────────────────────────────────────────
            for _ in range(config.N_CRITIC):
                z    = torch.randn(B, config.LATENT_DIM, device=dev)
                fake = G(z).detach()
                gp   = gradient_penalty(D, real, fake, dev)
                lc   = critic_loss(D(real), D(fake)) + config.LAMBDA_GP * gp
                opt_d.zero_grad(); lc.backward(); opt_d.step()

            # ── Generator ──────────────────────────────────────────────────
            z    = torch.randn(B, config.LATENT_DIM, device=dev)
            fake = G(z)
            lg   = generator_loss(D(fake))
            opt_g.zero_grad(); lg.backward(); opt_g.step()

            g_losses.append(lg.item()); c_losses.append(lc.item())
            if i % 100 == 0:
                print(f"  Ep[{epoch+1:3d}/{config.EPOCHS}] "
                      f"Batch[{i:4d}/{len(loader)}]  "
                      f"G={lg.item():+.4f}  C={lc.item():+.4f}  GP={gp.item():.3f}")

        if (epoch + 1) % config.SAVE_INTERVAL == 0:
            save_samples(G, fixed_noise, epoch + 1, s_dir)
            save_checkpoint(G, D, opt_g, opt_d, epoch + 1, c_dir)

    save_samples(G, fixed_noise, config.EPOCHS, s_dir)
    save_checkpoint(G, D, opt_g, opt_d, config.EPOCHS, c_dir)
    plot_losses(g_losses, c_losses, config.LOG_DIR)
    print(f"\nDone. Samples → {s_dir}   Checkpoints → {c_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--attn",   type=str, default=None,
                   choices=["none", "early", "mid", "late"],
                   help="Override attention position (for ablation study)")
    args = p.parse_args()
    train(resume_path=args.resume, attn_pos=args.attn)
