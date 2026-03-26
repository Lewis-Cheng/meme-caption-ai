#!/bin/bash
# Run English prompt comparison: baseline vs fine-tuned
# Usage: bash run_en_comparison.sh

set -e
cd /home/chocheng9/images_reduced/meme_caption_ai

echo "===== [1/4] Baseline - designed_1 ====="
CUDA_VISIBLE_DEVICES=0 python3 scripts/inference_humor.py \
  --image inference/image.png \
  --style designed_1 \
  --num_captions 3 \
  --output_dir ./outputs/generated_captions/en_baseline_d1 \
  --score_humor \
  --use_base_model

echo "===== [2/4] Baseline - designed_2 ====="
CUDA_VISIBLE_DEVICES=0 python3 scripts/inference_humor.py \
  --image inference/image.png \
  --style designed_2 \
  --num_captions 3 \
  --output_dir ./outputs/generated_captions/en_baseline_d2 \
  --score_humor \
  --use_base_model

echo "===== [3/4] Fine-tuned - designed_1 ====="
CUDA_VISIBLE_DEVICES=0 python3 scripts/inference_humor.py \
  --image inference/image.png \
  --style designed_1 \
  --num_captions 3 \
  --output_dir ./outputs/generated_captions/en_finetuned_d1 \
  --score_humor

echo "===== [4/4] Fine-tuned - designed_2 ====="
CUDA_VISIBLE_DEVICES=0 python3 scripts/inference_humor.py \
  --image inference/image.png \
  --style designed_2 \
  --num_captions 3 \
  --output_dir ./outputs/generated_captions/en_finetuned_d2 \
  --score_humor

echo ""
echo "===== ALL DONE ====="
