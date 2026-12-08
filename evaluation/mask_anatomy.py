"""Mask anatomy of generated masks against the real held out masks (paper table tab:topo).

Per mask folder and structure (masks at 256 x 256, connected components with 8 connectivity):
  frag       Fr.: % of masks with more than one connected component
  empty      Em.: % of empty masks
  cov_ratio  Cov.: mean mask area relative to the real masks (mean coverage / real mean coverage; 1 = real)
  cov        mean coverage, % of the image
  n_cc       mean number of components over the non empty masks
  out        % of the mask area outside the largest component (mean over masks, empty masks count 0)
  w1         1D Wasserstein distance between the per mask coverages (%) of these and of the real masks
Multi class masks (CAMUS, --num_classes 3): every structure separately, then a row "mean" with the mean over the
structures, as the paper reports it; there, w1 is computed on the union of the structures (any label > 0).

Usage: python evaluation/mask_anatomy.py --real_masks data/camus/test/masks --samples_dirs samples/camus --num_classes 3 --out_csv results/camus_anatomy.csv
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.stats import wasserstein_distance

KEYS = ("frag", "empty", "cov_ratio", "cov", "n_cc", "out", "w1")


def load_labels(folder, num_classes, max_samples=None):
    """Label maps (0..num_classes) of the PNG masks in <folder>/masks (or <folder>), resized to 256 x 256."""
    folder = Path(folder)
    if (folder / "masks").is_dir():
        folder = folder / "masks"
    paths = sorted(folder.glob("*.png"))
    paths = paths[:max_samples] if max_samples else paths
    scale = 255 // num_classes
    out = []
    for p in paths:
        m = Image.open(p).convert("L").resize((256, 256), Image.NEAREST)
        out.append(np.clip(np.round(np.asarray(m, np.float32) / scale), 0, num_classes).astype(np.uint8))
    return out


def stats(binary_masks):
    """Component statistics of a list of binary uint8 masks, plus the per mask coverage (%)."""
    n_cc, outside, cov = [], [], []
    for m in binary_masks:
        cov.append(m.mean() * 100)
        _, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        area = st[1:, cv2.CC_STAT_AREA]
        n_cc.append(len(area))
        outside.append(0.0 if len(area) == 0 else 1 - area.max() / area.sum())
    n_cc, cov = np.array(n_cc), np.array(cov)
    return dict(frag=(n_cc > 1).mean() * 100, empty=(n_cc == 0).mean() * 100, cov=cov.mean(),
                n_cc=n_cc[n_cc > 0].mean() if (n_cc > 0).any() else np.nan,
                out=np.mean(outside) * 100), cov


def anatomy(labels, real_cov, num_classes):
    """Rows {structure: stats} of one mask set; real_cov holds the per mask coverages of the real masks."""
    rows, covs = {}, {}
    for c in range(1, num_classes + 1):
        name = "fg" if num_classes == 1 else str(c)
        rows[name], covs[name] = stats([(m == c).astype(np.uint8) for m in labels])
    if num_classes > 1:
        rows["mean"] = {k: float(np.mean([rows[s][k] for s in covs])) for k in rows[name]}
        covs["mean"] = np.array([(m > 0).mean() * 100 for m in labels])
    for s, r in rows.items():
        if real_cov is not None:
            if s == "mean":
                r["cov_ratio"] = float(np.mean([rows[c]["cov_ratio"] for c in covs if c != "mean"]))
            else:
                r["cov_ratio"] = r["cov"] / real_cov[s].mean()
            r["w1"] = wasserstein_distance(real_cov[s], covs[s])
    return rows, covs


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--real_masks", required=True, help="held out real masks, e.g. data/<dataset>/test/masks")
    p.add_argument("--samples_dirs", nargs="+", required=True, help="one or more sample folders (with masks/)")
    p.add_argument("--num_classes", type=int, default=1, help="foreground labels (CAMUS: 3)")
    p.add_argument("--max_samples", type=int, default=None, help="use only the first N sorted masks per folder")
    p.add_argument("--out_csv", required=True, help="rows are appended if the file exists")
    args = p.parse_args()

    k = args.num_classes
    real_rows, real_cov = anatomy(load_labels(args.real_masks, k), None, k)
    n_real = len(next(iter(real_cov.values())))
    for r in real_rows.values():
        r.update(cov_ratio=1.0, w1=0.0)
    table = [("real", s, n_real, r) for s, r in real_rows.items()]
    for d in args.samples_dirs:
        labels = load_labels(d, k, args.max_samples)
        if not labels:
            print(f"[skip] {d}: no masks")
            continue
        rows, _ = anatomy(labels, real_cov, k)
        table += [(str(d), s, len(labels), r) for s, r in rows.items()]

    for run, s, n, r in table:
        print(f"{run:40s} {s:5s} n={n:4d}  Fr. {r['frag']:5.1f}  Em. {r['empty']:5.1f}  Cov. {r['cov_ratio']:.2f}  "
              f"cov {r['cov']:5.2f}%  #CC {r['n_cc']:.2f}  out {r['out']:5.2f}%  W1 {r['w1']:.2f}")
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with open(out, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["masks", "structure", "n"] + list(KEYS))
        w.writerows([run, s, n] + [r[x] for x in KEYS] for run, s, n, r in table)
    print(f"{'wrote' if new else 'appended to'} {out}")


if __name__ == "__main__":
    main()
