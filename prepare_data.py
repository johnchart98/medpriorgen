"""Prepare one dataset into the common layout (see medpriorgen/data.py) with the paper splits.

Usage:
    python prepare_data.py --dataset liver --raw_root /path/to/liver --data_root ./data

Expected raw layouts (--raw_root):
    liver      Benign|Malignant/image/*.jpg, Benign|Malignant/segmentation/liver/<name>.json (polygons)
    kidney     images/<name>.png, masks/<name>.png (one capsule mask per image; file names start
               with the patient id followed by "_")
    camus      database_nifti/<patient>/<patient>_{2CH,4CH}_ED.nii.gz and *_ED_gt.nii.gz
    mmotu      train/train_image/*.JPG, train/train_label/label/<name>.PNG,
               test/image/*.JPG, test/label/black_write/<name>.PNG (binary tumour masks, 0/255)
    promise12  training_data/CaseXX.mhd, CaseXX_segmentation.mhd, and the same in test_data/
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from medpriorgen.data import DATASETS, mask_scale

SIZE = 256


def letterbox(arr, size, interp):
    """Scale the longer side to `size` and zero pad the shorter one (centred)."""
    h, w = arr.shape[:2]
    scale = size / max(h, w)
    nw, nh = int(w * scale), int(h * scale)
    arr = cv2.resize(arr, (nw, nh), interpolation=interp)
    pt, pl = (size - nh) // 2, (size - nw) // 2
    return cv2.copyMakeBorder(arr, pt, size - nh - pt, pl, size - nw - pl,
                              cv2.BORDER_CONSTANT, value=0)


def to_uint8(img01):
    return np.clip(np.round(img01 * 255.0), 0, 255).astype(np.uint8)


def to_rgb(img):
    return np.repeat(img[..., None], 3, axis=-1) if img.ndim == 2 else img


def read_rgb(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


# ── Per dataset readers: yield (split, id, rgb uint8 [H,W,3], labels uint8 [H,W], kind) ── #

def liver(root, seed=42):
    """80/10/10 split within each class (seed 42); validation and test form the held out set."""
    random.seed(seed)
    np.random.seed(seed)
    buckets = {}
    for cls in ["Benign", "Malignant"]:
        img_dir, seg_dir = root / cls / "image", root / cls / "segmentation" / "liver"
        buckets[cls] = [(img_dir / f, seg_dir / f"{Path(f).stem}.json", cls.lower())
                        for f in sorted(p.name for p in img_dir.iterdir())
                        if f.lower().endswith(".jpg") and (seg_dir / f"{Path(f).stem}.json").exists()]
    splits = {"train": [], "val": [], "test": []}
    for items in buckets.values():
        random.shuffle(items)
        n_tr, n_va = int(len(items) * 0.8), int(len(items) * 0.1)
        splits["train"] += items[:n_tr]
        splits["val"] += items[n_tr:n_tr + n_va]
        splits["test"] += items[n_tr + n_va:]
    for name in ["train", "val", "test"]:
        random.shuffle(splits[name])
    for name, items in splits.items():
        for i, (img_path, json_path, pathology) in enumerate(items):
            img = read_rgb(img_path).astype(np.float32) / 255.0
            pts = np.array([[int(round(x)), int(round(y))] for x, y in json.loads(json_path.read_text())],
                           dtype=np.int32)
            mask = np.zeros(img.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [pts], 1)
            img = letterbox(img, SIZE, cv2.INTER_LINEAR)
            mask = np.clip(letterbox(mask.astype(np.float32), SIZE, cv2.INTER_NEAREST), 0, 1)
            yield ("train" if name == "train" else "test", f"{name}_{i:04d}", to_uint8(img),
                   mask.astype(np.uint8), f"{pathology} tumor")


def kidney(root, seed=0, train_ratio=0.7):
    """70/30 split by patient (patient id = file name prefix before the first '_')."""
    names = sorted(p.name for p in (root / "images").glob("*.png") if (root / "masks" / p.name).exists())
    patients = defaultdict(list)
    for n in names:
        patients[n.split("_")[0]].append(n)
    pids = sorted(patients)
    random.Random(seed).shuffle(pids)
    train_pids = set(pids[:int(len(pids) * train_ratio)])
    for n in names:
        img = letterbox(read_rgb(root / "images" / n), SIZE, cv2.INTER_LINEAR)
        mask = (cv2.imread(str(root / "masks" / n), cv2.IMREAD_GRAYSCALE) > 127).astype(np.float32)
        mask = letterbox(mask, SIZE, cv2.INTER_NEAREST)
        split = "train" if n.split("_")[0] in train_pids else "test"
        yield split, Path(n).stem, img, mask.astype(np.uint8), None


def camus(root, seed=42, train_ratio=0.7):
    """End diastolic 2CH and 4CH frames; 70/30 split by patient; rotated so the apex points up."""
    import nibabel as nib
    data = root / "database_nifti"
    patients = sorted(p.name for p in data.iterdir())
    random.seed(seed)
    random.shuffle(patients)
    n_train = int(len(patients) * train_ratio)
    counters = {"train": 0, "test": 0}
    for i, pat in enumerate(patients):
        split = "train" if i < n_train else "test"
        for view in ["4CH", "2CH"]:
            img_f, gt_f = data / pat / f"{pat}_{view}_ED.nii.gz", data / pat / f"{pat}_{view}_ED_gt.nii.gz"
            if not (img_f.exists() and gt_f.exists()):
                continue
            img = nib.load(str(img_f)).get_fdata().astype(np.float32)
            mask = nib.load(str(gt_f)).get_fdata().astype(np.float32)
            if img.max() > 0:
                img /= img.max()
            img = cv2.normalize(letterbox(img, SIZE, cv2.INTER_LINEAR), None, 0, 1, cv2.NORM_MINMAX)
            mask = letterbox(mask, SIZE, cv2.INTER_NEAREST)
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            mask = cv2.rotate(mask, cv2.ROTATE_90_CLOCKWISE)
            yield split, f"{split}_{counters[split]:04d}", to_rgb(to_uint8(img)), mask.astype(np.uint8), None
            counters[split] += 1


def mmotu(root):
    """Provided train and test folders; masks are tumour versus background."""
    folders = {"train": (root / "train" / "train_image", root / "train" / "train_label" / "label"),
               "test": (root / "test" / "image", root / "test" / "label" / "black_write")}
    for split, (img_dir, lbl_dir) in folders.items():
        for img_path in sorted(set(img_dir.glob("*.JPG")) | set(img_dir.glob("*.jpg"))):
            lbl = next((p for p in [lbl_dir / f"{img_path.stem}.PNG", lbl_dir / f"{img_path.stem}.png"]
                        if p.exists()), None)
            if lbl is None:
                continue
            img = letterbox(read_rgb(img_path), SIZE, cv2.INTER_LINEAR)
            mask = (cv2.imread(str(lbl), cv2.IMREAD_GRAYSCALE) > 127).astype(np.float32)
            yield split, img_path.stem, img, letterbox(mask, SIZE, cv2.INTER_NEAREST).astype(np.uint8), None


def promise12(root):
    """Official training cases for training, official test cases for testing; slices with prostate."""
    import SimpleITK as sitk
    for split, src in [("train", root / "training_data"), ("test", root / "test_data")]:
        cases = sorted({p.stem.split("_")[0] for p in src.glob("*.mhd") if "segmentation" not in p.name})
        for case in cases:
            vol = sitk.GetArrayFromImage(sitk.ReadImage(str(src / f"{case}.mhd")))
            seg = sitk.GetArrayFromImage(sitk.ReadImage(str(src / f"{case}_segmentation.mhd")))
            for s in range(vol.shape[0]):
                img, mask = vol[s].astype(np.float32), seg[s].astype(np.uint8)
                if mask.max() == 0:
                    continue
                p99 = float(np.percentile(img, 99))
                if p99 > 0:
                    img = np.clip(img, 0, p99) / p99
                img = letterbox((img * 255).astype(np.uint8), SIZE, cv2.INTER_LINEAR)
                mask = letterbox(mask, SIZE, cv2.INTER_NEAREST)
                yield split, f"{case}_s{s:03d}", to_rgb(img), (mask > 0).astype(np.uint8), None


READERS = {"liver": liver, "kidney": kidney, "camus": camus, "mmotu": mmotu, "promise12": promise12}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", required=True, choices=list(READERS))
    p.add_argument("--raw_root", required=True, help="Folder of the downloaded dataset")
    p.add_argument("--data_root", default="./data", help="Output root of the prepared datasets")
    args = p.parse_args()

    out = Path(args.data_root) / args.dataset
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; remove it first to prepare again.")
    k = DATASETS[args.dataset]["num_classes"]
    counts, kinds = {"train": 0, "test": 0}, {}
    for split, image_id, img, labels, kind in READERS[args.dataset](Path(args.raw_root)):
        for sub in ["images", "masks"]:
            (out / split / sub).mkdir(parents=True, exist_ok=True)
        Image.fromarray(img).save(out / split / "images" / f"{image_id}.png")
        Image.fromarray((labels * mask_scale(k)).astype(np.uint8)).save(out / split / "masks" / f"{image_id}.png")
        counts[split] += 1
        if kind is not None:
            kinds[image_id] = kind

    meta = {"dataset": args.dataset, "num_classes": k, "image_size": SIZE,
            "n_train": counts["train"], "n_test": counts["test"]}
    if kinds:
        meta["kind"] = kinds
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"{args.dataset}: {counts['train']} train / {counts['test']} test pairs -> {out}")


if __name__ == "__main__":
    main()
