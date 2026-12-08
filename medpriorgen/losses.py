"""Radial log spectrum loss used by MedPriorGen."""

import torch
import torch.nn.functional as F


class RadialLogSpectrum(torch.nn.Module):
    """Radially averaged log power spectrum of the grey image, in n_bins radial bins.

    x: [B, 3, H, W] image tensor. Returns [B, n_bins].
    """

    def __init__(self, n_bins: int = 32):
        super().__init__()
        self.n_bins = n_bins
        self._proj_cache: dict = {}

    def _get_proj(self, H: int, W: int, device: torch.device) -> torch.Tensor:
        key = (H, W)
        if key not in self._proj_cache:
            fy = torch.fft.fftfreq(H).view(H, 1)
            fx = torch.fft.rfftfreq(W).view(1, W // 2 + 1)
            r = (fx.pow(2) + fy.pow(2)).sqrt().flatten()
            edges = torch.linspace(0, r.max().item(), self.n_bins + 1)
            proj = torch.zeros(self.n_bins, r.shape[0])
            for i in range(self.n_bins):
                sel = (r >= edges[i]) & (r < edges[i + 1])
                if sel.any():
                    proj[i, sel] = 1.0 / sel.sum().float()
            self._proj_cache[key] = proj
        return self._proj_cache[key].to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gray = x.mean(dim=1)
        _, H, W = gray.shape
        fft = torch.fft.rfft2(gray)
        log_pow = (fft.real.pow(2) + fft.imag.pow(2)).clamp(min=1e-8).log()
        return torch.matmul(log_pow.flatten(1), self._get_proj(H, W, x.device).t())


def spectral_loss(spectrum: RadialLogSpectrum, vae, noisy_latents, noise_pred, timesteps,
                  alphas_cumprod, images, t_max: int, clamp: float = None):
    """Spectral loss on the decoded clean estimate of the image stream.

    The batch holds images first and masks second, so the first half of the latents are images.
    Only image samples with t < t_max contribute. Returns a scalar (0 if no sample qualifies).
    """
    n_img = noisy_latents.shape[0] // 2
    img_t = timesteps[:n_img]
    idx = (img_t < t_max).nonzero(as_tuple=True)[0]
    if idx.numel() == 0:
        return noisy_latents.new_zeros(())
    a_bar = alphas_cumprod.to(noisy_latents.device)[img_t[idx]].float().view(-1, 1, 1, 1)
    z_t = noisy_latents[:n_img][idx].float()
    eps = noise_pred[:n_img][idx].float()
    z0_hat = (z_t - (1.0 - a_bar).sqrt() * eps) / a_bar.sqrt()
    decoded = vae.decode(z0_hat / vae.config.scaling_factor).sample
    # Target spectrum computed on images * 2 - 1, exactly as in the paper runs
    # (the batch images are already scaled to [-1, 1] by the data loader).
    target = spectrum(images[idx].float() * 2.0 - 1.0).detach()
    loss = F.mse_loss(spectrum(decoded), target)
    if clamp is not None:
        loss = loss.clamp(max=clamp)
    return loss
