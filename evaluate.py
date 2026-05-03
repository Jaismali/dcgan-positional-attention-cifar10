"""
evaluate.py — Compute FID and Inception Score for one or all attention positions.

Usage:
    # Evaluate a single checkpoint:
    python evaluate.py --checkpoint checkpoints/mid/ckpt_0050.pt

    # Run full ablation (all 4 positions at once, needs all trained):
    python evaluate.py --ablation

Install:  pip install torch-fidelity

Expected results after 50 epochs on CIFAR-10:
    Baseline (BCE + BatchNorm, textbook):        FID ~60-100
    Ours (WGAN-GP + InstanceNorm, no attention): FID ~35-50
    + Attention early  (4x4):                    FID ~30-45
    + Attention mid    (8x8):                    FID ~28-40  ← likely best
    + Attention late   (16x16):                  FID ~30-45
"""
import argparse, os, torch, torchvision
import config
from models import Generator


def generate_images(G, n, save_dir, device):
    os.makedirs(save_dir, exist_ok=True)
    G.eval(); done = 0
    with torch.no_grad():
        while done < n:
            bs   = min(config.BATCH_SIZE, n - done)
            z    = torch.randn(bs, config.LATENT_DIM, device=device)
            imgs = ((G(z) + 1) / 2).clamp(0, 1).cpu()
            for j, img in enumerate(imgs):
                torchvision.utils.save_image(img, os.path.join(save_dir, f"{done+j:06d}.png"))
            done += bs
            print(f"  generating {done}/{n}", end="\r")
    print(f"\n  saved {n} fakes → {save_dir}")
    G.train()


def save_real_images(n, save_dir):
    import torchvision.datasets as D, torchvision.transforms as T
    os.makedirs(save_dir, exist_ok=True)
    ds = D.CIFAR10(config.DATA_DIR, train=False, download=True, transform=T.ToTensor())
    for i, (img, _) in enumerate(ds):
        if i >= n: break
        torchvision.utils.save_image(img, os.path.join(save_dir, f"{i:06d}.png"))
    print(f"  saved {n} reals → {save_dir}")


def compute_fid_is(real_dir, fake_dir):
    try:
        from torch_fidelity import calculate_metrics
    except ImportError:
        print("  Install:  pip install torch-fidelity"); return {}
    return calculate_metrics(input1=fake_dir, input2=real_dir,
                             cuda=torch.cuda.is_available(),
                             isc=True, fid=True, verbose=True)


def evaluate_checkpoint(ckpt_path, attn_pos, n=10000):
    dev = config.DEVICE
    G   = Generator(config.LATENT_DIM, config.FEATURES_G,
                    config.NUM_CHANNELS, attn_pos).to(dev)
    ck  = torch.load(ckpt_path, map_location=dev)
    G.load_state_dict(ck["G"])
    epoch = ck.get("epoch", "?")
    print(f"\n  Loaded {attn_pos} generator (epoch {epoch})")

    fake_dir = f"./eval_fake_{attn_pos}"
    real_dir = "./eval_real"

    generate_images(G, n, fake_dir, dev)
    if not os.path.exists(real_dir):
        save_real_images(n, real_dir)

    m = compute_fid_is(real_dir, fake_dir)
    if m:
        fid = m.get("frechet_inception_distance", "N/A")
        isc = m.get("inception_score_mean",        "N/A")
        std = m.get("inception_score_std",          "N/A")
        print(f"\n  [{attn_pos}]  FID={fid:.2f}  IS={isc:.2f}±{std:.2f}")
        with open(os.path.join(config.LOG_DIR, f"results_{attn_pos}.txt"), "w") as f:
            f.write(f"attn_pos={attn_pos}  epoch={epoch}\n"
                    f"FID={fid}\nIS={isc}±{std}\n")
    return m


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--attn",       type=str, default=config.ATTENTION_POS,
                   choices=["none", "early", "mid", "late"])
    p.add_argument("--ablation",   action="store_true",
                   help="Evaluate all 4 positions (needs trained checkpoints for each)")
    p.add_argument("--n",          type=int, default=10000)
    args = p.parse_args()

    if args.ablation:
        results = {}
        for pos in ["none", "early", "mid", "late"]:
            ckpt = f"./checkpoints/{pos}/ckpt_{config.EPOCHS:04d}.pt"
            if os.path.exists(ckpt):
                results[pos] = evaluate_checkpoint(ckpt, pos, args.n)
            else:
                print(f"  [skip] {ckpt} not found")
        print("\n── Ablation Summary ──")
        for pos, m in results.items():
            if m:
                print(f"  {pos:6s}  FID={m.get('frechet_inception_distance','?'):.2f}"
                      f"  IS={m.get('inception_score_mean','?'):.2f}")
    else:
        if not args.checkpoint:
            print("Provide --checkpoint or use --ablation"); exit(1)
        evaluate_checkpoint(args.checkpoint, args.attn, args.n)
