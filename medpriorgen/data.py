"""Dataset registry, the prepared data layout and the training dataset.

Every dataset is prepared once (prepare_data.py) into

    <data_root>/<dataset>/train/images/<id>.png   RGB, 256 x 256, letterboxed
    <data_root>/<dataset>/train/masks/<id>.png    label map, pixel = label * (255 // num_classes)
    <data_root>/<dataset>/test/images|masks/...   held out set, used only for evaluation
    <data_root>/<dataset>/meta.json

All later steps (training, priors, sampling, evaluation) read only this layout.
"""

import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

DATASETS = {
    "liver":     dict(organ="liver ultrasound", num_classes=1,
                      kinds=["benign tumor", "malignant tumor"]),
    "kidney":    dict(organ="kidney ultrasound", num_classes=1, kinds=["kidney capsule"]),
    "camus":     dict(organ="cardiac echocardiography", num_classes=3,
                      kinds=["left ventricle,myocardium,left atrium"],
                      structures={1: "left ventricle", 2: "myocardium", 3: "left atrium"}),
    "mmotu":     dict(organ="ovarian ultrasound", num_classes=1, kinds=["ovarian tumor"]),
    "promise12": dict(organ="prostate MRI T2", num_classes=1, kinds=["prostate gland"]),
}

# Spectral loss settings used in the paper (weight lambda, clamp tau, timestep bound t_max).
PAPER_SETTINGS = {
    "liver":     dict(lambda_spec=1e-3, spec_clamp=4.70,  spec_t_max=200),
    "kidney":    dict(lambda_spec=5e-3, spec_clamp=2.58,  spec_t_max=200),
    "camus":     dict(lambda_spec=5e-3, spec_clamp=2.48,  spec_t_max=200),
    "mmotu":     dict(lambda_spec=1e-3, spec_clamp=3.40,  spec_t_max=100),
    "promise12": dict(lambda_spec=1e-3, spec_clamp=4.865, spec_t_max=200),
}


def mask_scale(num_classes: int) -> int:
    return 255 // num_classes


def list_pairs(data_root, dataset, split="train"):
    """Sorted (image_path, mask_path) pairs of one split of a prepared dataset."""
    d = Path(data_root) / dataset / split
    pairs = [(p, d / "masks" / p.name) for p in sorted((d / "images").glob("*.png"))]
    return [(i, m) for i, m in pairs if m.exists()]


def load_meta(data_root, dataset):
    return json.loads((Path(data_root) / dataset / "meta.json").read_text())


def read_image(path) -> np.ndarray:
    """RGB float32 array in [0, 1], shape [H, W, 3]."""
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def read_labels(path, num_classes) -> np.ndarray:
    """Integer label map [H, W] with values 0..num_classes."""
    m = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    return np.clip(np.round(m / mask_scale(num_classes)), 0, num_classes).astype(np.uint8)


def prompt_kind(dataset, labels, image_id, meta):
    """Text condition of one training pair."""
    cfg = DATASETS[dataset]
    if dataset == "liver":
        return meta["kind"][image_id]
    if dataset == "camus":
        present = [cfg["structures"][int(k)] for k in np.unique(labels) if k != 0]
        random.shuffle(present)
        return ",".join(present)
    if dataset == "promise12":
        return cfg["kinds"][0]
    return cfg["kinds"][0] if labels.any() else "normal"


class PairDataset(torch.utils.data.Dataset):
    """Training pairs with text prompts. Images and masks are returned in [-1, 1].

    Masks are label / num_classes replicated to three channels, so the VAE encodes
    them like images. Each prompt is dropped with probability 0.05 (image, mask or
    both), for classifier free guidance.
    """

    def __init__(self, data_root, dataset, tokenizer, drop_rate=0.05):
        self.dataset = dataset
        self.num_classes = DATASETS[dataset]["num_classes"]
        self.organ = DATASETS[dataset]["organ"]
        self.pairs = list_pairs(data_root, dataset, "train")
        self.meta = load_meta(data_root, dataset)
        self.tokenizer = tokenizer
        self.drop_rate = drop_rate
        self.norm = transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])

    def __len__(self):
        return len(self.pairs)

    def _tokens(self, text):
        return self.tokenizer(text, max_length=self.tokenizer.model_max_length,
                              padding="max_length", truncation=True,
                              return_tensors="pt").input_ids

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]
        image = read_image(img_path)
        labels = read_labels(mask_path, self.num_classes)
        mask = np.repeat((labels.astype(np.float32) / self.num_classes)[..., None], 3, axis=-1)

        image = self.norm(torch.from_numpy(image.transpose(2, 0, 1)).contiguous())
        mask = self.norm(torch.from_numpy(mask.transpose(2, 0, 1)).contiguous())

        kind = prompt_kind(self.dataset, labels, img_path.stem, self.meta)
        img_text = f"a photo of {self.organ} image, with {kind}."
        mask_text = f"a photo of {self.organ} label, with {kind}."
        r, p = random.random(), self.drop_rate
        if r < p:
            img_text = ""
        elif r < 2 * p:
            mask_text = ""
        elif r < 3 * p:
            img_text, mask_text = "", ""

        return {"image": image, "mask": mask,
                "img_text_input_ids": self._tokens(img_text),
                "mask_text_input_ids": self._tokens(mask_text)}


def collate_fn(batch):
    return {
        "images": torch.stack([b["image"] for b in batch]),
        "masks": torch.stack([b["mask"] for b in batch]),
        "img_text_input_ids": torch.cat([b["img_text_input_ids"] for b in batch], dim=0),
        "mask_text_input_ids": torch.cat([b["mask_text_input_ids"] for b in batch], dim=0),
    }
