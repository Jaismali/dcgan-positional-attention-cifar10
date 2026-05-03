"""
models/losses.py — WGAN-GP loss functions.

WHY WGAN-GP OVER BCE:
  BCE → vanishing gradients when discriminator is too strong → mode collapse.
  Wasserstein distance → smooth gradients always → no mode collapse.
  Gradient penalty → enforces 1-Lipschitz constraint (replaces weight clipping).

Reference: Gulrajani et al., NeurIPS 2017.
"""
import torch
import torch.autograd as autograd


def critic_loss(real_scores, fake_scores):
    """Wasserstein critic loss (without GP). Minimise: E[fake] - E[real]."""
    return fake_scores.mean() - real_scores.mean()


def generator_loss(fake_scores):
    """Generator wants critic to score fakes high. Minimise: -E[fake]."""
    return -fake_scores.mean()


def gradient_penalty(critic, real_imgs, fake_imgs, device):
    """
    GP = E[(||∇D(x̂)||₂ - 1)²]  where x̂ = ε·real + (1-ε)·fake, ε~U(0,1)
    """
    B = real_imgs.size(0)
    eps = torch.rand(B, 1, 1, 1, device=device)
    interp = (eps * real_imgs + (1 - eps) * fake_imgs).detach().requires_grad_(True)
    scores = critic(interp)
    grads = autograd.grad(
        outputs=scores, inputs=interp,
        grad_outputs=torch.ones_like(scores),
        create_graph=True, retain_graph=True, only_inputs=True
    )[0]
    grads = grads.view(B, -1)
    return ((grads.norm(2, dim=1) - 1) ** 2).mean()
