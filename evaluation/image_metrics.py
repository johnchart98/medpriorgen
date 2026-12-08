"""FID, KID, FMD and CMMD of generated images against the held out real images.

FID and KID use torchvision Inception v3 (ImageNet) pool features; KID is the unbiased cubic polynomial MMD over
100 random subsets of 50 images. FMD is the Frechet distance on RadImageNet ResNet-50 features. CMMD is the same
polynomial MMD on CLIP ViT-B/32 image embeddings (the original CMMD uses a Gaussian kernel). The paper scores each
generative seed separately (300 pairs, 600 for liver) and reports the mean and std over seeds.

Usage: python evaluation/image_metrics.py --real_dir data/kidney/test/images --samples_dirs samples/kidney --out_csv results/kidney_image_metrics.csv
"""

import argparse
import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics_backbone as mb  # noqa: E402


def list_images(folder, max_samples=None):
    """Sorted PNG/JPG files of <folder>/images (or of <folder> itself if it has no images subfolder)."""
    folder = Path(folder)
    if (folder / "images").is_dir():
        folder = folder / "images"
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    return paths[:max_samples] if max_samples else paths


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--real_dir", required=True, help="held out real images, e.g. data/<dataset>/test/images")
    p.add_argument("--samples_dirs", nargs="+", required=True, help="one or more sample folders (with images/)")
    p.add_argument("--out_csv", required=True, help="rows are appended if the file exists")
    p.add_argument("--radimagenet_weights", default=mb.DEFAULT_RADIMAGENET)
    p.add_argument("--max_samples", type=int, default=None, help="use only the first N sorted samples per folder")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0, help="seed of the KID and CMMD subsets")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    real_paths = list_images(args.real_dir)
    print(f"device {device}, {len(real_paths)} real images in {args.real_dir}")

    def feats(paths, backbone):
        return mb.extract_features(paths, backbone, device, args.batch_size, args.radimagenet_weights)

    backbones = ("inception", "radimagenet", "clip")
    real = {b: feats(real_paths, b) for b in backbones}

    rows = []
    for d in args.samples_dirs:
        paths = list_images(d, args.max_samples)
        if len(paths) < 2:
            print(f"[skip] {d}: fewer than two images")
            continue
        synth = {b: feats(paths, b) for b in backbones}
        kid, kid_std = mb.polynomial_mmd(real["inception"], synth["inception"], seed=args.seed)
        cmmd, cmmd_std = mb.polynomial_mmd(real["clip"], synth["clip"], seed=args.seed)
        row = {"samples_dir": str(d), "n_real": len(real_paths), "n_synth": len(paths),
               "fid": mb.frechet_distance(real["inception"], synth["inception"]),
               "kid": kid, "kid_std": kid_std,
               "fmd": mb.frechet_distance(real["radimagenet"], synth["radimagenet"]),
               "cmmd": cmmd, "cmmd_std": cmmd_std}
        rows.append(row)
        print(f"{d}: n={len(paths)}  FID {row['fid']:.2f}  KID {kid:.4f} +/- {kid_std:.4f}  "
              f"FMD {row['fmd']:.3f}  CMMD {cmmd:.4f} +/- {cmmd_std:.4f}")

    if not rows:
        return
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with open(out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"{'wrote' if new else 'appended to'} {out}")


if __name__ == "__main__":
    main()
