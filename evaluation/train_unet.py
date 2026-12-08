"""Downstream segmentation: train a 2D U-Net and test it on the real held out set (Dice, IoU, HD95), following the
paper protocol (appendix "Segmentation protocol and metrics").

Settings (--setting):
  synth_only  synthetic pairs only (several --samples_dirs are pooled into one training set)
  real_synth  the real training split plus synthetic pairs numbering --synth_frac of it (paper augmentation: 0.5)
  real_only   the real training split alone
Per dataset defaults (epochs, loss, early stopping data) are in PROTOCOL. The real training images are split into
training and validation parts per seed; --real_frac keeps a seeded subset of the training part (low data setting:
0.25, with --synth_frac 0.5 still relative to the full training part).

Outputs in --out_dir: <dataset>_summary.csv (one row per run, appended) and <name>_seed<seed>_per_image.csv (per
test image Dice, IoU and HD95, for paired tests between methods; an existing file is never overwritten).

Usage: python evaluation/train_unet.py --dataset kidney --data_root ./data --setting synth_only --samples_dirs samples/kidney --out_dir results/unet_kidney
"""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from medpy.metric.binary import hd95 as medpy_hd95
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

IMG_SIZE = 256
COMMON = dict(patience=20, batch_size=16, lr=1e-4)
# loss: "bce" binary cross entropy, "bce_dice" mean of BCE and soft Dice, "ce_dice" mean of cross entropy and soft
# Dice over the foreground classes. split: real validation split by "image", by "patient" (file name prefix
# before the first "_") or stratified by "class" (meta.json "kind"). synth_val: early stopping data of synth_only,
# the real validation split ("real") or 20% of the synthetic pairs ("synth"). val_avg: validation Dice as the mean
# over validation images ("image") or the mean of batch means ("batch"), as in the paper scripts.
PROTOCOL = {
    "liver":     dict(max_epochs=60,  loss="bce",      split="class",   val_frac=0.3, synth_val="real",  val_avg="batch"),
    "kidney":    dict(max_epochs=60,  loss="bce",      split="patient", val_frac=0.2, synth_val="real",  val_avg="batch"),
    "camus":     dict(max_epochs=100, loss="ce_dice",  split="image",   val_frac=0.2, synth_val="synth", val_avg="batch"),
    "promise12": dict(max_epochs=100, loss="bce_dice", split="image",   val_frac=0.2, synth_val="synth", val_avg="batch"),
    "mmotu":     dict(max_epochs=100, loss="bce_dice", split="image",   val_frac=0.2, synth_val="synth", val_avg="image"),
}


# U-Net: four encoder levels and a bottleneck, 64 base channels, batch norm

class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, f=64):
        super().__init__()
        self.enc = nn.ModuleList([DoubleConv(in_channels, f), DoubleConv(f, 2 * f), DoubleConv(2 * f, 4 * f),
                                  DoubleConv(4 * f, 8 * f)])
        self.bottleneck = DoubleConv(8 * f, 16 * f)
        self.up, self.dec = nn.ModuleList(), nn.ModuleList()
        for c in (16 * f, 8 * f, 4 * f, 2 * f):  # built in the order of the paper script (same initial weights)
            self.up.append(nn.ConvTranspose2d(c, c // 2, 2, stride=2))
            self.dec.append(DoubleConv(c, c // 2))
        self.pool = nn.MaxPool2d(2)
        self.final = nn.Conv2d(f, out_channels, 1)

    def forward(self, x):
        skips = []
        for enc in self.enc:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), skip], 1))
        return self.final(x)


def list_pairs(folder):
    """Sorted (image, mask) paths of <folder>/images and <folder>/masks with the same file name."""
    folder = Path(folder)
    pairs = [(p, folder / "masks" / p.name) for p in sorted((folder / "images").glob("*.png"))]
    return [(i, m) for i, m in pairs if m.exists()]


def read_labels(path, k):
    m = np.asarray(Image.open(path).convert("L"), np.float32)
    return np.clip(np.round(m / (255 // k)), 0, k).astype(np.uint8)


class PairDataset(Dataset):
    """Grey image in [-1, 1] and its mask (binary: float [1, H, W]; multi class: long label map [H, W])."""

    def __init__(self, pairs, k, augment=False):
        self.pairs, self.k, self.augment = pairs, k, augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]
        img = Image.open(img_path).convert("L")
        mask = torch.from_numpy(read_labels(mask_path, self.k)).float().unsqueeze(0)
        if self.augment:  # flips with probability 0.5 each, rotation in [-15, 15] degrees
            if random.random() > 0.5:
                img, mask = TF.hflip(img), TF.hflip(mask)
            if random.random() > 0.5:
                img, mask = TF.vflip(img), TF.vflip(mask)
            angle = random.uniform(-15, 15)
            img = TF.rotate(img, angle)
            mask = TF.rotate(mask, angle, interpolation=InterpolationMode.NEAREST)
        if img.size != (IMG_SIZE, IMG_SIZE):
            img = TF.resize(img, [IMG_SIZE, IMG_SIZE])
            mask = TF.resize(mask, [IMG_SIZE, IMG_SIZE], interpolation=InterpolationMode.NEAREST)
        img = TF.normalize(TF.to_tensor(img), [0.5], [0.5])
        return img, (mask if self.k == 1 else mask[0].long())


def split_real(pairs, cfg, seed, meta):
    """Split the real training pairs into a training and a validation part for one seed."""
    ids = [p[0].stem for p in pairs]
    if cfg["split"] == "patient":
        groups = {}
        for pair, i in zip(pairs, ids):
            groups.setdefault(i.split("_")[0], []).append(pair)
        g_tr, g_val = train_test_split(sorted(groups), test_size=cfg["val_frac"], random_state=seed)
        return [q for g in g_tr for q in groups[g]], [q for g in g_val for q in groups[g]]
    strata = None
    if cfg["split"] == "class":
        kinds = meta.get("kind", {})
        if all(i in kinds for i in ids):
            strata = [kinds[i] for i in ids]
        else:
            print("[warn] meta.json gives no class ('kind') for every image; the validation split is not stratified")
    idx_tr, idx_val = train_test_split(list(range(len(pairs))), test_size=cfg["val_frac"], stratify=strata,
                                       random_state=seed)
    return [pairs[i] for i in idx_tr], [pairs[i] for i in idx_val]


def soft_dice_loss(probs, onehot, eps=1e-6):
    inter = (probs * onehot).sum(dim=(2, 3))
    denom = probs.sum(dim=(2, 3)) + onehot.sum(dim=(2, 3))
    return (1 - (2 * inter + eps) / (denom + eps)).mean()


def compute_loss(name, logits, target):
    if name == "bce":
        return F.binary_cross_entropy_with_logits(logits, target)
    if name == "bce_dice":
        return 0.5 * F.binary_cross_entropy_with_logits(logits, target) + 0.5 * soft_dice_loss(logits.sigmoid(), target)
    onehot = F.one_hot(target, logits.shape[1]).permute(0, 3, 1, 2).float()
    return 0.5 * F.cross_entropy(logits, target) + 0.5 * soft_dice_loss(logits.softmax(1)[:, 1:], onehot[:, 1:])


def predict(model, imgs, k):
    """Label maps [B, H, W]: sigmoid > 0.5 for binary masks, argmax for multi class."""
    logits = model(imgs)
    return (logits.sigmoid() > 0.5).long()[:, 0] if k == 1 else logits.argmax(1)


def as_labels(masks, k):
    return masks[:, 0].long() if k == 1 else masks


def overlap(pred, gt, k, eps=1e-6):
    """Per image and structure Dice and IoU, each [B, k]; both empty gives 1."""
    dice, iou = [], []
    for c in range(1, k + 1):
        p, t = (pred == c).float(), (gt == c).float()
        inter, total = (p * t).sum((1, 2)), p.sum((1, 2)) + t.sum((1, 2))
        dice.append((2 * inter + eps) / (total + eps))
        iou.append((inter + eps) / (total - inter + eps))
    return torch.stack(dice, 1).cpu().numpy(), torch.stack(iou, 1).cpu().numpy()


def hd95_pair(p, g):
    """HD95 in pixels (MedPy); both masks empty: NaN (skipped), only one empty: the image diagonal (362 px)."""
    if not p.any() and not g.any():
        return np.nan
    if not p.any() or not g.any():
        return float(np.hypot(*p.shape))
    return float(medpy_hd95(p, g))


def row_nanmean(a):
    n = (~np.isnan(a)).sum(-1)
    return np.where(n > 0, np.nansum(a, -1) / np.maximum(n, 1), np.nan)


@torch.no_grad()
def validation_dice(model, loader, k, device, per_image):
    model.eval()
    batches = []
    for imgs, masks in loader:
        dice, _ = overlap(predict(model, imgs.to(device), k), as_labels(masks.to(device), k), k)
        batches.append(dice.mean(1))
    return float(np.mean(np.concatenate(batches)) if per_image else np.mean([b.mean() for b in batches]))


@torch.no_grad()
def test_metrics(model, loader, k, device):
    """Per image and structure Dice, IoU and HD95 on the test set, each [N, k]."""
    model.eval()
    dice, iou, hd = [], [], []
    for imgs, masks in loader:
        pred, gt = predict(model, imgs.to(device), k), as_labels(masks.to(device), k)
        d, i = overlap(pred, gt, k)
        dice.append(d)
        iou.append(i)
        p, g = pred.cpu().numpy(), gt.cpu().numpy()
        hd.append(np.array([[hd95_pair(p[b] == c, g[b] == c) for c in range(1, k + 1)] for b in range(len(p))]))
    return np.concatenate(dice), np.concatenate(iou), np.concatenate(hd)


def train(train_pairs, val_pairs, k, cfg, seed, device, num_workers):
    """Train with early stopping on the validation Dice; returns the best validation model and its epoch count."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = UNet(1, 1 if k == 1 else k + 1).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    # As in the paper runs: default mode "min" stepped on the validation Dice, which halves the lr every 6 epochs.
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.5)
    tr = DataLoader(PairDataset(train_pairs, k, augment=True), batch_size=cfg["batch_size"], shuffle=True,
                    num_workers=num_workers, pin_memory=device.type == "cuda")
    va = DataLoader(PairDataset(val_pairs, k), batch_size=cfg["batch_size"], num_workers=num_workers)
    best, best_state, stale = -1.0, None, 0
    for epoch in range(cfg["max_epochs"]):
        model.train()
        for imgs, masks in tr:
            opt.zero_grad()
            compute_loss(cfg["loss"], model(imgs.to(device)), masks.to(device)).backward()
            opt.step()
        vd = validation_dice(model, va, k, device, cfg["val_avg"] == "image")
        sched.step(vd)
        if vd > best:
            best, stale = vd, 0
            best_state = {n: v.detach().cpu().clone() for n, v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= cfg["patience"]:
            break
    model.load_state_dict(best_state)
    return model, best, epoch + 1


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", required=True, choices=list(PROTOCOL))
    p.add_argument("--data_root", required=True, help="prepared data root (<data_root>/<dataset>/train, test)")
    p.add_argument("--setting", required=True, choices=["synth_only", "real_synth", "real_only"])
    p.add_argument("--samples_dirs", nargs="+", default=[], help="sample folders with images/ and masks/ (pooled)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--name", default=None, help="run label (default: setting and first samples folder name)")
    p.add_argument("--synth_frac", type=float, default=0.5,
                   help="real_synth: synthetic pairs = this fraction of the real training part (capped)")
    p.add_argument("--real_frac", type=float, default=1.0, help="fraction of the real training part to keep")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="repeat the run for these seeds")
    p.add_argument("--max_epochs", type=int, default=None, help="override the dataset default")
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--num_workers", type=int, default=4)
    args = p.parse_args()

    cfg = {**COMMON, **PROTOCOL[args.dataset]}
    cfg.update({key: getattr(args, key) for key in ("max_epochs", "patience", "batch_size", "lr")
                if getattr(args, key) is not None})
    root = Path(args.data_root) / args.dataset
    meta = json.loads((root / "meta.json").read_text()) if (root / "meta.json").exists() else {}
    k = meta.get("num_classes", 3 if args.dataset == "camus" else 1)
    real, test_pairs = list_pairs(root / "train"), list_pairs(root / "test")
    synth = [q for d in args.samples_dirs for q in list_pairs(d)]
    if args.setting != "real_only" and not synth:
        raise SystemExit(f"--setting {args.setting} needs --samples_dirs with images/ and masks/")
    name = args.name or "_".join([args.setting] + [Path(d).name for d in args.samples_dirs[:1]])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{args.dataset}: {len(real)} real train, {len(test_pairs)} test, {len(synth)} synthetic pairs, "
          f"{k} foreground class(es), device {device}, {cfg}")
    te = DataLoader(PairDataset(test_pairs, k), batch_size=cfg["batch_size"], num_workers=args.num_workers)

    results = []
    for seed in args.seeds or [args.seed]:
        per_image_csv = out_dir / f"{name}_seed{seed}_per_image.csv"
        if per_image_csv.exists():
            print(f"[skip] {per_image_csv} exists")
            continue
        real_tr, real_val = split_real(real, cfg, seed, meta)
        n_real_full = len(real_tr)
        if args.real_frac < 1:
            real_tr = random.Random(seed + 7919).sample(real_tr, max(1, round(args.real_frac * n_real_full)))
        if args.setting == "synth_only" and cfg["synth_val"] == "synth":
            idx_tr, idx_val = train_test_split(list(range(len(synth))), test_size=0.2, random_state=seed)
            train_pairs, val_pairs = [synth[i] for i in idx_tr], [synth[i] for i in idx_val]
        elif args.setting == "synth_only":
            train_pairs, val_pairs = synth, real_val
        elif args.setting == "real_synth":
            n_synth = min(len(synth), round(args.synth_frac * n_real_full))
            train_pairs, val_pairs = real_tr + random.Random(seed).sample(synth, n_synth), real_val
        else:
            train_pairs, val_pairs = real_tr, real_val

        model, best_val, epochs = train(train_pairs, val_pairs, k, cfg, seed, device, args.num_workers)
        dice, iou, hd = test_metrics(model, te, k, device)
        hd_img = row_nanmean(hd)  # per image HD95: mean over the structures that are not NaN
        row = {"dataset": args.dataset, "setting": args.setting, "name": name,
               "samples_dirs": ";".join(args.samples_dirs), "seed": seed, "n_train": len(train_pairs),
               "n_val": len(val_pairs), "n_test": len(test_pairs), "epochs": epochs, "best_val_dice": best_val,
               "dice": float(dice.mean()), "iou": float(iou.mean()), "hd95": float(row_nanmean(hd_img[None])[0]),
               "hd95_skipped": int(np.isnan(hd_img).sum())}
        if k > 1:
            row.update({f"dice_{c}": float(dice[:, c - 1].mean()) for c in range(1, k + 1)})
        results.append(row)
        print(f"seed {seed}: train {len(train_pairs)}, val {len(val_pairs)}, {epochs} epochs, "
              f"Dice {row['dice']:.4f}  IoU {row['iou']:.4f}  HD95 {row['hd95']:.2f} px")

        with open(per_image_csv, "w", newline="") as fh:
            w = csv.writer(fh)
            extra = [f"{m}_{c}" for c in range(1, k + 1) for m in ("dice", "hd95")] if k > 1 else []
            w.writerow(["test_id", "dice", "iou", "hd95"] + extra)
            for n, (img_path, _) in enumerate(test_pairs):
                per_label = [x for c in range(k) for x in (dice[n, c], hd[n, c])] if k > 1 else []
                w.writerow([img_path.stem, dice[n].mean(), iou[n].mean(), hd_img[n]] + per_label)
        summary = out_dir / f"{args.dataset}_summary.csv"
        new = not summary.exists()
        with open(summary, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    if len(results) > 1:
        for key in ("dice", "iou", "hd95"):
            v = np.array([r[key] for r in results])
            print(f"{key}: {v.mean():.4f} +/- {v.std():.4f} over {len(v)} runs")


if __name__ == "__main__":
    main()
