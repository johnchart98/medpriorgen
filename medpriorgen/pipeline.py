"""Joint image and mask sampling with the dual stream UNet."""

import numpy as np
import torch
from diffusers import AutoencoderKL, DDIMScheduler
from skimage.color import rgb2gray
from transformers import CLIPTextModel

from StableDiffusion.Our_Pipe import StableDiffusionPipeline
from StableDiffusion.Our_UNet import UNet2DConditionModel


def ddim_scheduler():
    return DDIMScheduler(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012,
                         beta_schedule="scaled_linear", clip_sample=False,
                         set_alpha_to_one=False, steps_offset=1)


def _no_safety_checker(images, **kwargs):
    return images, False


def build_pipeline(sd_model, unet, device, text_encoder=None, vae=None):
    """Stable Diffusion pipeline with the dual stream UNet and a DDIM scheduler."""
    extra = {}
    if text_encoder is not None:
        extra["text_encoder"] = text_encoder
    if vae is not None:
        extra["vae"] = vae
    pipe = StableDiffusionPipeline.from_pretrained(
        sd_model, torch_dtype=torch.float32, unet=unet, scheduler=ddim_scheduler(),
        feature_extractor=None, safety_checker=None, **extra)
    pipe.safety_checker = _no_safety_checker
    return pipe.to(device)


def load_pipeline(sd_model, ckpt, device):
    """Frozen VAE and CLIP text encoder from Stable Diffusion v1.5 plus our trained UNet weights."""
    unet = UNet2DConditionModel.from_config(sd_model, subfolder="unet")
    unet.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=False)
    text_encoder = CLIPTextModel.from_pretrained(sd_model, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(sd_model, subfolder="vae")
    for m in (unet, text_encoder, vae):
        m.requires_grad_(False)
    return build_pipeline(sd_model, unet, device, text_encoder, vae)


@torch.inference_mode()
def generate_pair(pipe, organ, kind, num_classes, device, latents=None,
                  num_inference_steps=100, guidance_scale=7.5, size=256):
    """One (image uint8 [H, W, 3], labels uint8 [H, W]) pair.

    The image stream is conditioned on "a photo of <organ> image, with <kind>." and the mask
    stream on "a photo of <organ> label, with <kind>.". The decoded mask is converted to grey
    and rounded to num_classes + 1 levels.
    """
    img_pos, img_neg = pipe.encode_prompt([f"a photo of {organ} image, with {kind}."], device=device,
                                          num_images_per_prompt=1, do_classifier_free_guidance=True)
    mask_pos, mask_neg = pipe.encode_prompt([f"a photo of {organ} label, with {kind}."], device=device,
                                            num_images_per_prompt=1, do_classifier_free_guidance=True)
    # The dual stream pipeline takes the image stream prompts in prompt_embeds and the
    # mask stream prompts in negative_prompt_embeds (each as [conditional, unconditional]).
    out = pipe(prompt_embeds=torch.cat([img_pos, img_neg]), negative_prompt_embeds=torch.cat([mask_pos, mask_neg]),
               height=size, width=size, guidance_scale=guidance_scale,
               num_inference_steps=num_inference_steps, latents=latents, output_type="np").images
    image = (np.nan_to_num(out[0], nan=0.0, posinf=1.0, neginf=0.0) * 255).round().astype(np.uint8)
    grey = np.nan_to_num(rgb2gray(out[1]), nan=0.0, posinf=1.0, neginf=0.0)
    labels = np.clip(np.round(grey * num_classes), 0, num_classes).astype(np.uint8)
    return image, labels
