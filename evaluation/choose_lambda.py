"""Spectral loss weight lambda and clamp tau from the real training images (paper: "Choosing lambda and tau",
table tab:lambda). Nothing is searched; both are read off the radial log spectra s(x) (K = 32 bins, as in the
training loss) of random pairs of real training images, with images in [0, 1].

  delta_d  spectral diversity: median over 500 random pairs (seed 42) of the per bin squared distance
           (1/K) ||s(x_i) - s(x_j)||^2
  lambda   5e-3 if delta_d < 0.2, else 1e-3 (the paper datasets have delta_d < 0.14 or > 0.36)
  d50, dbar  median and mean l2 distance ||s(x_i) - s(x_j)|| over 200 random pairs (seed 0; 300 for PROMISE12)
  tau      one of them: the paper uses dbar for kidney, liver and PROMISE12 and d50 for CAMUS and MMOTU

The training loss clamps its per bin mean squared spectrum distance at the number tau.

Usage: python evaluation/choose_lambda.py --images data/kidney/train/images
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medpriorgen.losses import RadialLogSpectrum  # noqa: E402  (the spectrum of the training loss)


@torch.no_grad()
def spectra(paths, device, batch_size=64):
    """Radial log spectra [N, 32] of RGB images scaled to [0, 1]."""
    spec = RadialLogSpectrum(n_bins=32).to(device)
    out = []
    for start in range(0, len(paths), batch_size):
        x = np.stack([np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.0
                      for p in paths[start:start + batch_size]])
        out.append(spec(torch.from_numpy(x).permute(0, 3, 1, 2).to(device)).cpu())
    return torch.cat(out)


def pairs_delta(n_images, n_pairs, seed):
    """Distinct unordered pairs drawn with Python's random (as for delta_d in the paper)."""
    rng, pairs = random.Random(seed), set()
    while len(pairs) < min(n_pairs, n_images * (n_images - 1) // 2):
        i, j = rng.randrange(n_images), rng.randrange(n_images)
        if i != j:
            pairs.add((min(i, j), max(i, j)))
    return sorted(pairs)


def pairs_tau(n_images, n_pairs, seed):
    """Distinct unordered pairs drawn with numpy's RandomState (as for d50 and dbar in the paper)."""
    rng, pairs = np.random.RandomState(seed), set()
    while len(pairs) < min(n_pairs, n_images * (n_images - 1) // 2):
        i, j = sorted(rng.choice(n_images, 2, replace=False))
        pairs.add((int(i), int(j)))
    return sorted(pairs)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--images", required=True, help="real training images, e.g. data/<dataset>/train/images")
    p.add_argument("--n_pairs_delta", type=int, default=500)
    p.add_argument("--n_pairs_tau", type=int, default=200, help="200 in the paper (300 for PROMISE12)")
    args = p.parse_args()

    paths = sorted(q for q in Path(args.images).iterdir() if q.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if len(paths) < 2:
        raise SystemExit(f"need at least two images in {args.images}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    s = spectra(paths, device)
    k = s.shape[1]

    i, j = map(torch.tensor, zip(*pairs_delta(len(paths), args.n_pairs_delta, seed=42)))
    per_bin = ((s[i] - s[j]) ** 2).mean(dim=1).numpy()
    delta_d = float(np.median(per_bin))
    lam = 5e-3 if delta_d < 0.2 else 1e-3

    i, j = map(torch.tensor, zip(*pairs_tau(len(paths), args.n_pairs_tau, seed=0)))
    dist = (s[i] - s[j]).pow(2).sum(dim=1).sqrt().numpy()
    d50, dbar = float(np.median(dist)), float(dist.mean())

    print(f"{len(paths)} images, K = {k} bins")
    print(f"delta_d = {delta_d:.3f}  ({len(per_bin)} pairs; mean per bin distance {per_bin.mean():.3f})")
    if 0.2 <= delta_d <= 0.3:
        print("  note: the paper has no dataset with delta_d between 0.2 and 0.3; the rule gives 1e-3 here")
    print(f"lambda  = {lam:g}")
    print(f"tau candidates ({len(dist)} pairs): d50 = {d50:.2f}  dbar = {dbar:.2f}  (d50^2 / K = {d50 ** 2 / k:.3f})")


if __name__ == "__main__":
    main()
