#!/bin/bash
set -e
cd /home/chocheng9/images_reduced/meme_caption_ai
export CUDA_VISIBLE_DEVICES=0

echo "=== COMMAND 1: English humor — base model, designed_1 ==="
python3 scripts/inference_humor.py \
  --image inference/image.png \
  --style designed_1 \
  --num_captions 3 \
  --output_dir ./outputs/chinglish_icl_results/en_base_d1 \
  --score_humor \
  --use_base_model

echo ""
echo "=== COMMAND 2: English humor — fine-tuned model, designed_1 ==="
python3 scripts/inference_humor.py \
  --image inference/image.png \
  --model_path ./outputs/qwen2_7b_humor_sft \
  --style designed_1 \
  --num_captions 3 \
  --output_dir ./outputs/chinglish_icl_results/en_finetuned_d1 \
  --score_humor

echo ""
echo "=== COMMAND 3: Chinglish ICL — base model (no adapter) ==="
python3 scripts/inference_chinglish.py \
  --image inference/image.png \
  --config ./configs/chinglish_icl_config.yaml \
  --style default \
  --num_captions 3 \
  --output_dir ./outputs/chinglish_icl_results/icl_base \
  --score_humor \
  --use_base_model

echo ""
echo "=== COMMAND 4: Chinglish ICL — fine-tuned model (main result) ==="
python3 scripts/inference_chinglish.py \
  --image inference/image.png \
  --model_path ./outputs/chinglish_icl_sft/checkpoint-best \
  --config ./configs/chinglish_icl_config.yaml \
  --style default \
  --num_captions 3 \
  --output_dir ./outputs/chinglish_icl_results/icl_finetuned \
  --score_humor

echo ""
echo "=== COMMAND 5: Benchmark — humor model vs Chinglish ICL prompts ==="
python3 scripts/evaluate_chinglish_icl.py \
  --model_path ./outputs/qwen2_7b_humor_sft \
  --icl_config ./configs/chinglish_icl_config.yaml \
  --image_dir ./inference \
  --num_captions 3 \
  --output_dir ./outputs/chinglish_icl_results/eval

echo ""
echo "=== ALL DONE ==="
