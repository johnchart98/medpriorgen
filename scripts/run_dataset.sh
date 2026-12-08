#!/bin/bash
# Full MedPriorGen pipeline for one dataset: prepare, train, sample, evaluate.
# Usage: bash scripts/run_dataset.sh <liver|kidney|camus|mmotu|promise12> <raw_root>
set -e
DS=$1; RAW=$2
[ -n "$DS" ] && [ -n "$RAW" ] || { echo "usage: bash scripts/run_dataset.sh <dataset> <raw_root>"; exit 1; }
cd "$(dirname "$0")/.."
DATA=./data; RUN=./runs/$DS; SAMPLES=./samples/$DS; RES=./results/$DS
K=1; [ "$DS" = camus ] && K=3

[ -d "$DATA/$DS" ] || python prepare_data.py --dataset "$DS" --raw_root "$RAW" --data_root $DATA
python train.py --dataset "$DS" --data_root $DATA --output_dir "$RUN"
python sample.py --dataset "$DS" --data_root $DATA --ckpt "$RUN/ckpts/checkpoint-300.pth" --out_dir "$SAMPLES"

mkdir -p "$RES"
python evaluation/image_metrics.py --real_dir "$DATA/$DS/test/images" --samples_dirs "$SAMPLES" \
    --out_csv "$RES/image_metrics.csv"
python evaluation/mask_anatomy.py --real_masks "$DATA/$DS/test/masks" --samples_dirs "$SAMPLES" \
    --num_classes $K --out_csv "$RES/mask_anatomy.csv"
for SETTING in synth_only real_synth; do
    python evaluation/train_unet.py --dataset "$DS" --data_root $DATA --setting $SETTING \
        --samples_dirs "$SAMPLES" --out_dir "$RES/unet"
done
python evaluation/train_unet.py --dataset "$DS" --data_root $DATA --setting real_only --out_dir "$RES/unet"
