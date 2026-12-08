"""Sampling start of MedPriorGen: PCA mask prior and Diag image prior.

Both priors are fitted on the VAE posterior means of the training pairs, with no gradient step.
Mask stream: draw a mask latent from a PCA model of the clean mask latents (components that
explain 90% of the variance), then noise it to the last training step.
Image stream: per element mean and std of the training image latents noised to the last step.
"""

import numpy as np
import torch

from .data import read_image, read_labels


@torch.no_grad()
def encode(vae, arr01, device):
    """[H, W, 3] array in [0, 1] -> clean latent (posterior mean) [1, 4, h, w] on CPU."""
    x = torch.from_numpy(arr01).permute(2, 0, 1).unsqueeze(0).float().to(device) * 2 - 1
    return (vae.encode(x).latent_dist.mean * vae.config.scaling_factor).cpu()


def fit_priors(pairs, num_classes, vae, alphas_cumprod, device, ev_threshold=0.90):
    """pairs: list of (image_path, mask_path) of the training split."""
    ab = float(alphas_cumprod[-1])
    z_masks, z_imgs = [], []
    for img_path, mask_path in pairs:
        labels = read_labels(mask_path, num_classes).astype(np.float32) / num_classes
        z_masks.append(encode(vae, np.repeat(labels[..., None], 3, axis=-1), device))
        z0 = encode(vae, read_image(img_path), device)
        z_imgs.append(ab ** 0.5 * z0 + (1 - ab) ** 0.5 * torch.randn_like(z0))

    Z = torch.cat(z_masks).float()
    N, C, H, W = Z.shape
    V = Z.view(N, -1)
    mu = V.mean(0)
    _, S, Vh = torch.linalg.svd(V - mu, full_matrices=False)
    var = S ** 2 / max(N - 1, 1)
    cum = var.cumsum(0) / var.sum().clamp(min=1e-12)
    k = min(int((cum < ev_threshold).sum()) + 1, len(var))
    print(f"[priors] {N} training pairs, PCA keeps k={k} components ({cum[k - 1]:.3f} of the variance)")

    Zi = torch.cat(z_imgs).float()
    return {"mu": mu.to(device), "components": Vh[:k].to(device), "stds": var[:k].sqrt().to(device),
            "shape": (C, H, W), "alpha_bar": ab,
            "img_mean": Zi.mean(0).to(device), "img_std": Zi.std(0).clamp(min=1e-6).to(device)}


def sample_start(priors, device):
    """One start latent [2, C, h, w]: image stream first, mask stream second."""
    C, H, W = priors["shape"]
    ab = priors["alpha_bar"]
    coef = priors["stds"] * torch.randn(priors["stds"].shape[0], device=device)
    z0_mask = (priors["mu"] + (coef.unsqueeze(1) * priors["components"]).sum(0)).view(1, C, H, W)
    z_mask = ab ** 0.5 * z0_mask + (1 - ab) ** 0.5 * torch.randn_like(z0_mask)
    z_img = priors["img_mean"].unsqueeze(0) + priors["img_std"].unsqueeze(0) * torch.randn(1, C, H, W, device=device)
    return torch.cat([z_img, z_mask], dim=0)
