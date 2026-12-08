# MedPriorGen

Code for **Towards Plausible Anatomy in Joint Medical Image and Mask Diffusion** (MIDL 2027).

MedPriorGen jointly generates medical images and their segmentation masks with a dual stream
latent diffusion model. When trained on small datasets, joint diffusion models can produce
anatomically implausible masks and images that lack the fine detail of real scans. MedPriorGen addresses two sources
of these errors:

* **Prior sampling start.** Sampling starts from priors fitted on the training latents instead of
  N(0, I): a PCA prior for the mask stream (components that explain 90% of the variance, noised to
  the last step) and a per element Gaussian (Diag) prior for the image stream. Fitting the priors
  needs one pass of the VAE encoder over the training set and no retraining.
* **Clamped spectral loss.** During training, a radial log spectrum loss (32 bins) on the decoded
  clean estimate of the image stream, applied for t < t_max and clamped at tau.

## Repository layout

```
prepare_data.py        raw dataset -> common 256 x 256 layout with the paper splits
train.py               train MedPriorGen on one dataset
sample.py              sample image and mask pairs (prior start by default)
evaluation/            image metrics, U-Net segmentation, mask anatomy, lambda and tau rule
medpriorgen/           data loading, priors, spectral loss, sampling pipeline
StableDiffusion/       dual stream UNet with Joint Cross-Attention
scripts/run_dataset.sh full pipeline for one dataset
```

## Installation

```bash
conda create -n medpriorgen python=3.10
conda activate medpriorgen
pip install -r requirements.txt
```

The VAE, the CLIP text encoder and the UNet configuration come from Stable Diffusion v1.5
(`stable-diffusion-v1-5/stable-diffusion-v1-5` on Hugging Face, downloaded on first use). The UNet
itself is trained from scratch. Trained weights are not released yet.

## Data

We do not redistribute any dataset. Download them from their providers:

| Dataset | Modality | Source |
|---|---|---|
| Liver | US | [Annotated Ultrasound Liver images](https://doi.org/10.5281/zenodo.7272660) |
| Kidney | US | [Open Kidney Ultrasound Data Set](https://github.com/rsingla92/kidneyUS) |
| CAMUS | US | [CAMUS challenge](https://www.creatis.insa-lyon.fr/Challenge/camus/) |
| MMOTU (2D) | US | [MMOTU](https://github.com/cv516Buaa/MMOTU_DS2Net) |
| PROMISE12 | MRI T2 | [PROMISE12 challenge](https://promise12.grand-challenge.org/) |

`prepare_data.py` converts each dataset to a common layout (letterboxed to 256 x 256) with the
splits of the paper:

```
data/<dataset>/train/images/*.png   data/<dataset>/train/masks/*.png
data/<dataset>/test/images/*.png    data/<dataset>/test/masks/*.png
data/<dataset>/meta.json
```

```bash
python prepare_data.py --dataset liver     --raw_root /path/to/liver      --data_root ./data
python prepare_data.py --dataset kidney    --raw_root /path/to/kidney     --data_root ./data
python prepare_data.py --dataset camus     --raw_root /path/to/CAMUS      --data_root ./data
python prepare_data.py --dataset mmotu     --raw_root /path/to/OTU_2D     --data_root ./data
python prepare_data.py --dataset promise12 --raw_root /path/to/promise12  --data_root ./data
```

The expected raw folder structure of each dataset is listed at the top of `prepare_data.py`.
The script reproduces the fixed train and test splits of the paper (Appendix A); test images
are used only for evaluation. For kidney, it expects one capsule mask per image in `masks/`
(we fused the masks of the two annotators with STAPLE).

Each dataset is a separate folder and every model is trained on one dataset only.

## Training

```bash
python train.py --dataset camus --data_root ./data --output_dir ./runs/camus
```

Training runs 300 epochs with AdamW (learning rate 1e-5, weight decay 1e-2, batch size 2) and saves
`ckpts/checkpoint-{100,200,300}.pth`. The spectral loss uses the settings of the dataset given
in Appendix B of the paper (override with `--lambda_spec`, `--spec_clamp`, `--spec_t_max`).

## Sampling

```bash
python sample.py --dataset camus --data_root ./data \
    --ckpt ./runs/camus/ckpts/checkpoint-300.pth --out_dir ./samples/camus
```

This fits the PCA mask prior and the Diag image prior on the training split and draws 300 pairs
with 100 DDIM steps (guidance scale 7.5). `--start normal` samples from N(0, I) instead (the
"without initialisation" ablation). Masks are stored as label maps scaled to 0..255.

## Evaluation

All evaluation scripts read the prepared real data and the sample folders written by `sample.py`.

**Image fidelity** (FID and KID with Inception v3, FMD with RadImageNet ResNet50, CMMD with CLIP
ViT-B/32; lower is better) against the held out real images. FMD needs the RadImageNet ResNet50
weights from the [RadImageNet](https://github.com/BMEII-AI/RadImageNet) authors:

```bash
python evaluation/image_metrics.py --real_dir ./data/camus/test/images \
    --samples_dirs ./samples/camus --out_csv ./results/camus_image_metrics.csv \
    --radimagenet_weights ./weights/RadImageNet_ResNet50.pt
```

**Segmentation with synthetic pairs.** A 2D U-Net is trained on synthetic pairs only, or on the
real training set plus synthetic pairs numbering half of it, and tested on the real held out set
(Dice, IoU, HD95). Per image scores are saved for paired tests between methods:

```bash
python evaluation/train_unet.py --dataset camus --data_root ./data --setting synth_only \
    --samples_dirs ./samples/camus --out_dir ./results/unet_camus
python evaluation/train_unet.py --dataset camus --data_root ./data --setting real_synth \
    --samples_dirs ./samples/camus --out_dir ./results/unet_camus
python evaluation/train_unet.py --dataset camus --data_root ./data --setting real_only \
    --out_dir ./results/unet_camus
```

**Mask anatomy** (fragmented masks Fr., empty masks Em., mean mask area relative to the real
masks Cov.):

```bash
python evaluation/mask_anatomy.py --real_masks ./data/camus/test/masks \
    --samples_dirs ./samples/camus --num_classes 3 --out_csv ./results/camus_anatomy.csv
```

**Spectral loss settings for a new dataset.** `choose_lambda.py` computes the statistics of the
real training images that set lambda and tau (Appendix B of the paper):

```bash
python evaluation/choose_lambda.py --images ./data/camus/train/images
```

## Full pipeline

`scripts/run_dataset.sh <dataset> <raw_root>` runs preparation, training, sampling and evaluation
for one dataset.

## Acknowledgements

We thank the authors of [MedSegFactory](https://github.com/jwmao1/MedSegFactory) for releasing
their code under the MIT License; the dual stream UNet with Joint Cross-Attention in
`StableDiffusion/` is their implementation. We thank the authors of
[Stable Diffusion v1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)
(Rombach et al., "High-Resolution Image Synthesis with Latent Diffusion Models", CVPR 2022), whose
VAE, text encoder and UNet configuration we use through
[diffusers](https://github.com/huggingface/diffusers). Image metrics use
[RadImageNet](https://github.com/BMEII-AI/RadImageNet), [OpenCLIP](https://github.com/mlfoundations/open_clip)
and torchvision Inception weights. We thank the providers of the five datasets.
