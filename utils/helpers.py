"""utils/helpers.py — image saving, checkpoints, loss plotting."""
import os, torch
import torchvision.utils as vutils
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_samples(G, fixed_noise, epoch, save_dir):
    G.eval()
    with torch.no_grad():
        imgs = ((G(fixed_noise) + 1) / 2).clamp(0, 1).cpu()
        grid = vutils.make_grid(imgs, nrow=8, padding=2)
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.imshow(grid.permute(1, 2, 0).numpy()); ax.axis("off")
        ax.set_title(f"Epoch {epoch}")
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"samples_{epoch:04d}.png"), dpi=100)
        plt.close()
    G.train()


def save_checkpoint(G, D, og, od, epoch, ckpt_dir):
    path = os.path.join(ckpt_dir, f"ckpt_{epoch:04d}.pt")
    torch.save({"epoch": epoch, "G": G.state_dict(), "D": D.state_dict(),
                "og": og.state_dict(), "od": od.state_dict()}, path)
    print(f"  [ckpt] saved → {path}")


def load_checkpoint(path, G, D, og, od, device):
    c = torch.load(path, map_location=device)
    G.load_state_dict(c["G"]); D.load_state_dict(c["D"])
    og.load_state_dict(c["og"]); od.load_state_dict(c["od"])
    print(f"  [ckpt] resumed epoch {c['epoch']} from {path}")
    return c["epoch"]


def plot_losses(g_losses, c_losses, log_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].plot(g_losses, color="steelblue"); axes[0].set_title("Generator Loss")
    axes[1].plot(c_losses, color="tomato");    axes[1].set_title("Critic Loss (Wasserstein)")
    for ax in axes: ax.set_xlabel("Iteration"); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(log_dir, "losses.png"), dpi=100)
    plt.close()
    print(f"  [plot] losses → {log_dir}/losses.png")
