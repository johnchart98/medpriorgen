"""Feature extractors and distances for the image metrics (FID, KID, FMD, CMMD).

Backbones:
  "inception"    torchvision Inception v3, ImageNet weights, 2048 d pool features at 299 x 299 (FID, KID)
  "radimagenet"  RadImageNet ResNet-50, 2048 d pooled features at 224 x 224 (FMD); the weights are not
                 downloaded automatically, pass the path of ResNet50.pt from the RadImageNet PyTorch release
  "clip"         open_clip ViT-B-32 with OpenAI weights, image embeddings (CMMD)

Usage: feats = extract_features(paths, "inception", device="cuda")
"""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.linalg import sqrtm
from torchvision import models, transforms

DEFAULT_RADIMAGENET = "./weights/RadImageNet_ResNet50.pt"

_INCEPTION_TF = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
_RADIMAGENET_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])

_cache: dict = {}


class RadImageNetResNet50(torch.nn.Module):
    """ResNet-50 up to the global average pool; parameter names match the RadImageNet release (backbone.*)."""

    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Sequential(*list(models.resnet50(weights=None).children())[:9])

    def forward(self, x):
        return self.backbone(x).flatten(1)


def get_model(backbone: str, device: str, radimagenet_weights: str = DEFAULT_RADIMAGENET):
    """Return (model, transform, forward function) of a backbone, cached per device."""
    key = (backbone, device)
    if key in _cache:
        return _cache[key]
    if backbone == "inception":
        model = models.inception_v3(weights="DEFAULT")
        model.fc = torch.nn.Identity()
        tf, fwd = _INCEPTION_TF, model
    elif backbone == "radimagenet":
        if not Path(radimagenet_weights).is_file():
            raise FileNotFoundError(f"RadImageNet ResNet-50 weights not found at {radimagenet_weights}; download "
                                    "ResNet50.pt of the RadImageNet PyTorch release and pass --radimagenet_weights")
        model = RadImageNetResNet50()
        model.load_state_dict(torch.load(radimagenet_weights, map_location="cpu"), strict=True)
        tf, fwd = _RADIMAGENET_TF, model
    elif backbone == "clip":
        import open_clip
        model, _, tf = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
        fwd = model.encode_image
    else:
        raise ValueError(f"unknown backbone {backbone!r}: use inception, radimagenet or clip")
    model.eval().to(device)
    _cache[key] = (model, tf, fwd)
    return _cache[key]


@torch.no_grad()
def extract_features(paths, backbone: str, device: str = "cpu", batch_size: int = 16,
                     radimagenet_weights: str = DEFAULT_RADIMAGENET) -> np.ndarray:
    """Features [N, D] of a list of image files (grey images are repeated to three channels)."""
    _, tf, fwd = get_model(backbone, device, radimagenet_weights)
    feats = []
    for start in range(0, len(paths), batch_size):
        batch = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[start:start + batch_size]])
        feats.append(fwd(batch.to(device)).float().cpu().numpy())
    return np.concatenate(feats, axis=0).astype(np.float32)


def frechet_distance(real: np.ndarray, synth: np.ndarray) -> float:
    """Frechet distance between Gaussians fitted to two feature sets (FID on Inception, FMD on RadImageNet)."""
    mu_r, s_r = real.mean(0), np.cov(real.T)
    mu_s, s_s = synth.mean(0), np.cov(synth.T)
    diff = mu_r - mu_s
    cm = sqrtm(s_r @ s_s)
    if np.iscomplexobj(cm):
        cm = cm.real
    return float(diff @ diff + np.trace(s_r + s_s - 2 * cm))


def polynomial_mmd(real: np.ndarray, synth: np.ndarray, subset_size: int = 50, n_subsets: int = 100,
                   degree: int = 3, seed: int = 0) -> tuple:
    """Unbiased MMD^2 with the cubic polynomial kernel (gamma * <a, b> + 1)^3, gamma = 1 / D, averaged over
    random subsets (KID on Inception features, CMMD on CLIP features). Returns (mean, std) over subsets."""
    n_r, n_s = len(real), len(synth)
    m = min(subset_size, n_r, n_s)
    if m < 2:
        return float("nan"), float("nan")
    gamma = 1.0 / real.shape[1]
    rng = np.random.RandomState(seed)

    def kernel(a, b):
        return (gamma * (a @ b.T) + 1.0) ** degree

    vals = []
    for _ in range(n_subsets):
        x = real[rng.choice(n_r, m, replace=False)]
        y = synth[rng.choice(n_s, m, replace=False)]
        kxx, kyy = kernel(x, x), kernel(y, y)
        np.fill_diagonal(kxx, 0)
        np.fill_diagonal(kyy, 0)
        vals.append(kxx.sum() / (m * (m - 1)) + kyy.sum() / (m * (m - 1)) - 2 * kernel(x, y).mean())
    return float(np.mean(vals)), float(np.std(vals))
