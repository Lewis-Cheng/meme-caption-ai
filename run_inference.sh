#!/bin/bash
set -e
cd /home/chocheng9/images_reduced/meme_caption_ai
export CUDA_VISIBLE_DEVICES=0

echo "=== COMMAND 1: baseline, designed_1 ==="
python3 scripts/inference_humor.py \
  --image inference/image.png \
  --style designed_1 \
  --num_captions 3 \
  --output_dir ./outputs/generated_captions/en_baseline_d1 \
  --score_humor \
  --use_base_model

echo ""
echo "=== COMMAND 2: baseline, designed_2 ==="
python3 scripts/inference_humor.py \
  --image inference/image.png \
  --style designed_2 \
  --num_captions 3 \
  --output_dir ./outputs/generated_captions/en_baseline_d2 \
  --score_humor \
  --use_base_model

echo ""
echo "=== COMMAND 3: finetuned, designed_1 ==="
python3 scripts/inference_humor.py \
  --image inference/image.png \
  --style designed_1 \
  --num_captions 3 \
  --output_dir ./outputs/generated_captions/en_finetuned_d1 \
  --score_humor

echo ""
echo "=== COMMAND 4: finetuned, designed_2 ==="
python3 scripts/inference_humor.py \
  --image inference/image.png \
  --style designed_2 \
  --num_captions 3 \
  --output_dir ./outputs/generated_captions/en_finetuned_d2 \
  --score_humor

echo "=== ALL DONE ==="
