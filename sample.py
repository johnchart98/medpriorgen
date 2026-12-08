"""Sample image and mask pairs from a trained MedPriorGen model.

The sampler starts from the PCA mask prior and the Diag image prior fitted on the training split
(--start prior, the default) or from N(0, I) for both streams (--start normal), and runs DDIM.

Usage:
    python sample.py --dataset camus --data_root ./data --ckpt ./runs/camus/ckpts/checkpoint-300.pth \
        --out_dir ./samples/camus
Writes <out_dir>/images/*.png and <out_dir>/masks/*.png (mask pixel = label * (255 // num_classes)).
For liver, --n pairs are drawn per class (benign and malignant prompts).
"""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from medpriorgen.data import DATASETS, list_pairs, mask_scale
from medpriorgen.pipeline import generate_pair, load_pipeline
from medpriorgen.priors import fit_priors, sample_start


def main():
    p = argparse.ArgumentParser(description="Sample image and mask pairs from MedPriorGen.")
    p.add_argument("--dataset", required=True, choices=list(DATASETS))
    p.add_argument("--data_root", default="./data", help="Prepared data (the priors use the train split)")
    p.add_argument("--ckpt", required=True, help="Trained UNet weights (checkpoint-300.pth)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--n", type=int, default=300, help="Pairs to generate (per class for liver)")
    p.add_argument("--steps", type=int, default=100, help="DDIM steps")
    p.add_argument("--guidance_scale", type=float, default=7.5)
    p.add_argument("--start", choices=["prior", "normal"], default="prior")
    p.add_argument("--sd_model", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = DATASETS[args.dataset]
    k = cfg["num_classes"]

    pipe = load_pipeline(args.sd_model, args.ckpt, device)
    priors = None
    if args.start == "prior":
        priors = fit_priors(list_pairs(args.data_root, args.dataset, "train"), k, pipe.vae,
                            pipe.scheduler.alphas_cumprod, device)

    out = Path(args.out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    for kind in cfg["kinds"]:
        prefix = f"{kind.split()[0]}_" if len(cfg["kinds"]) > 1 else ""
        for i in range(args.n):
            name = f"{prefix}{i:04d}.png"
            if (out / "masks" / name).exists():
                continue
            start = sample_start(priors, device) if priors is not None else None
            image, labels = generate_pair(pipe, cfg["organ"], kind, k, device, latents=start,
                                          num_inference_steps=args.steps, guidance_scale=args.guidance_scale)
            Image.fromarray(image).save(out / "images" / name)
            Image.fromarray((labels * mask_scale(k)).astype(np.uint8)).save(out / "masks" / name)
            if (i + 1) % 50 == 0:
                print(f"[sample] {kind}: {i + 1}/{args.n}")


if __name__ == "__main__":
    main()
