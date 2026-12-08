"""Train MedPriorGen on one prepared dataset.

The dual stream UNet with Joint Cross-Attention is trained from scratch with the
noise prediction loss on image and mask latents plus the clamped radial log spectrum loss.
The VAE and the CLIP text encoder of Stable Diffusion v1.5 stay frozen.

Usage:
    python train.py --dataset camus --data_root ./data --output_dir ./runs/camus
The spectral loss settings default to the paper values of the dataset (medpriorgen/data.py).
"""

import argparse
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from diffusers import AutoencoderKL, DDPMScheduler
from PIL import Image
from transformers import CLIPTextModel, CLIPTokenizer

from StableDiffusion.Our_UNet import UNet2DConditionModel
from medpriorgen.data import DATASETS, PAPER_SETTINGS, PairDataset, collate_fn
from medpriorgen.losses import RadialLogSpectrum, spectral_loss
from medpriorgen.pipeline import build_pipeline, generate_pair


def parse_args():
    p = argparse.ArgumentParser(description="Train MedPriorGen on one dataset.")
    p.add_argument("--dataset", required=True, choices=list(DATASETS))
    p.add_argument("--data_root", default="./data")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--sd_model", default="stable-diffusion-v1-5/stable-diffusion-v1-5",
                   help="Stable Diffusion v1.5 (UNet config, VAE, CLIP text encoder, tokenizer)")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch_size", type=int, default=2, help="Image and mask pairs per step")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--lambda_spec", type=float, default=None, help="Spectral loss weight (default: paper value)")
    p.add_argument("--spec_clamp", type=float, default=None, help="Clamp tau (default: paper value)")
    p.add_argument("--spec_t_max", type=int, default=None, help="Timestep bound t_max (default: paper value)")
    p.add_argument("--save_every", type=int, default=100, help="Save the UNet every N epochs")
    p.add_argument("--preview_every", type=int, default=10, help="Save a preview pair every N epochs (0: off)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    for key, value in PAPER_SETTINGS[args.dataset].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    accelerator = Accelerator()
    device = accelerator.device
    os.makedirs(os.path.join(args.output_dir, "ckpts"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "previews"), exist_ok=True)
    print(f"[train] {args.dataset}: lambda={args.lambda_spec} tau={args.spec_clamp} t_max={args.spec_t_max}")

    noise_scheduler = DDPMScheduler.from_pretrained(args.sd_model, subfolder="scheduler")
    tokenizer = CLIPTokenizer.from_pretrained(args.sd_model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.sd_model, subfolder="text_encoder").to(device)
    vae = AutoencoderKL.from_pretrained(args.sd_model, subfolder="vae").to(device)
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet = UNet2DConditionModel.from_config(args.sd_model, subfolder="unet")  # from scratch

    pipe = build_pipeline(args.sd_model, unet, device, text_encoder, vae)
    spectrum = RadialLogSpectrum(n_bins=32).to(device)
    optimizer = torch.optim.AdamW(unet.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    dataset = PairDataset(args.data_root, args.dataset, tokenizer)
    loader = torch.utils.data.DataLoader(dataset, shuffle=True, collate_fn=collate_fn,
                                         batch_size=args.batch_size, num_workers=args.num_workers)
    print(f"[train] {len(dataset)} training pairs")
    unet, optimizer, loader = accelerator.prepare(unet, optimizer, loader)
    cfg = DATASETS[args.dataset]

    for epoch in range(args.epochs + 1):
        begin = time.perf_counter()
        for step, batch in enumerate(loader):
            images = batch["images"].to(device)
            masks = batch["masks"].to(device)
            with torch.no_grad():
                latents = vae.encode(torch.cat([images, masks])).latent_dist.sample() * vae.config.scaling_factor
                cond = torch.cat([text_encoder(batch["img_text_input_ids"].to(device))[0],
                                  text_encoder(batch["mask_text_input_ids"].to(device))[0]])

            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps,
                                      (latents.shape[0],), device=device).long()
            noisy = noise_scheduler.add_noise(latents, noise, timesteps)
            noise_pred = unet(noisy, timesteps, cond).sample

            loss_mse = F.mse_loss(noise_pred.float(), noise.float())
            loss_spec = noisy.new_zeros(())
            if args.lambda_spec > 0:
                loss_spec = spectral_loss(spectrum, vae, noisy, noise_pred, timesteps,
                                          noise_scheduler.alphas_cumprod, images,
                                          args.spec_t_max, args.spec_clamp)
            loss = loss_mse + args.lambda_spec * loss_spec

            accelerator.backward(loss)
            optimizer.step()
            optimizer.zero_grad()
            if accelerator.is_main_process and step % 50 == 0:
                print(f"epoch {epoch:4d} step {step:4d} | loss {loss.item():.5f} | mse {loss_mse.item():.5f} "
                      f"| spec {loss_spec.item():.4f} | {time.perf_counter() - begin:.1f}s")

        if not accelerator.is_main_process:
            continue
        if args.preview_every and epoch % args.preview_every == 0:
            image, labels = generate_pair(pipe, cfg["organ"], cfg["kinds"][0], cfg["num_classes"], device,
                                          num_inference_steps=100)
            mask = np.repeat((labels * (255 // cfg["num_classes"]))[..., None], 3, axis=-1).astype(np.uint8)
            Image.fromarray(np.concatenate([image, mask], axis=1)).save(
                os.path.join(args.output_dir, "previews", f"epoch_{epoch:04d}.png"))
        if epoch > 0 and epoch % args.save_every == 0:
            torch.save(accelerator.unwrap_model(unet).state_dict(),
                       os.path.join(args.output_dir, "ckpts", f"checkpoint-{epoch}.pth"))


if __name__ == "__main__":
    main()
