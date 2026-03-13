#!/bin/bash
# Quick Start Script for Humor-Aware Training
# This script trains the model with humor scoring integrated into the loss

echo "=========================================="
echo "🎭 Starting Humor-Aware Training"
echo "=========================================="
echo ""
echo "This training session will:"
echo "  ✓ Fine-tune Qwen2-VL-7B on meme captions"
echo "  ✓ Use humor scoring to guide training"
echo "  ✓ Generate FUNNY captions, not just descriptions"
echo "  ✓ Loss = Standard Loss + Humor Penalty"
echo ""
echo "Training will take ~2-3 hours on L40 GPU"
echo "Press Ctrl+C to stop"
echo ""

cd /home/chocheng9/images_reduced/meme_caption_ai

# Start training with humor-aware loss
/home/chocheng9/images_reduced/.venv/bin/python scripts/train_humor.py \
    --model_config ./configs/model_config.yaml \
    --training_config ./configs/training_config_qwen2_7b_humor.yaml \
    --data_path ./Data/processed/meme_captions

echo ""
echo "✅ Training complete!"
echo "Checkpoint saved to: outputs/qwen2_7b_humor_sft/"
