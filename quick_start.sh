#!/bin/bash
# Quick Start Script for Qwen2-VL-7B Humor Caption Fine-tuning

set -e  # Exit on error

PROJECT_DIR="/home/chocheng9/images_reduced/meme_caption_ai"
PYTHON="/home/chocheng9/images_reduced/.venv/bin/python"

cd "$PROJECT_DIR"

echo "============================================================"
echo "🎭 Qwen2-VL-7B Humor Caption Fine-tuning"
echo "   Quick Start Script"
echo "============================================================"

# Function to display menu
show_menu() {
    echo ""
    echo "Select an option:"
    echo "  1) Test Humor Scorer"
    echo "  2) Verify Dataset"
    echo "  3) Start Training (Full)"
    echo "  4) Start Training (Quick Test - 100 samples)"
    echo "  5) Evaluate Existing Model"
    echo "  6) Generate Captions (Single Image)"
    echo "  7) Generate Captions (Directory)"
    echo "  8) Start TensorBoard"
    echo "  9) Check GPU Status"
    echo "  0) Exit"
    echo ""
    read -p "Enter choice [0-9]: " choice
}

# Test humor scorer
test_humor_scorer() {
    echo ""
    echo "🧪 Testing Humor Scorer..."
    echo "============================================================"
    $PYTHON src/evaluation/humor_scorer.py
}

# Verify dataset
verify_dataset() {
    echo ""
    echo "📊 Verifying Dataset..."
    echo "============================================================"
    $PYTHON -c "
from datasets import load_from_disk

train = load_from_disk('./Data/processed/meme_captions/train')
val = load_from_disk('./Data/processed/meme_captions/validation')
test = load_from_disk('./Data/processed/meme_captions/test')

print(f'✅ Train: {len(train)} samples')
print(f'✅ Validation: {len(val)} samples')
print(f'✅ Test: {len(test)} samples')

print(f'\n📝 Sample caption: {train[0][\"text\"][:100]}...')
print(f'🖼️  Image size: {train[0][\"image\"].size}')
"
}

# Start full training
start_training() {
    echo ""
    echo "🚀 Starting Full Training..."
    echo "============================================================"
    echo "This will train Qwen2-VL-7B on the full dataset (~5210 samples)"
    echo "Expected time: 4-8 hours on L40/A100"
    echo ""
    read -p "Continue? [y/N]: " confirm
    
    if [[ $confirm == [yY] ]]; then
        $PYTHON scripts/train_humor.py
    else
        echo "Training cancelled"
    fi
}

# Start quick test training
start_quick_training() {
    echo ""
    echo "⚡ Starting Quick Test Training..."
    echo "============================================================"
    echo "This will train on 100 samples for testing"
    echo "Expected time: ~30 minutes"
    echo ""
    
    # Create temporary config with max_samples
    $PYTHON -c "
import yaml

with open('configs/training_config_qwen2_7b_humor.yaml', 'r') as f:
    config = yaml.safe_load(f)

config['training']['max_samples'] = 100
config['training']['num_train_epochs'] = 2
config['training']['eval_steps'] = 10

with open('configs/training_config_qwen2_7b_humor_quick.yaml', 'w') as f:
    yaml.dump(config, f)

print('✅ Created quick training config')
"
    
    $PYTHON scripts/train_humor.py --training_config configs/training_config_qwen2_7b_humor_quick.yaml
}

# Evaluate model
evaluate_model() {
    echo ""
    echo "📊 Evaluating Model..."
    echo "============================================================"
    
    if [ -d "outputs/qwen2_7b_humor_sft/checkpoint-best" ]; then
        echo "Found checkpoint: outputs/qwen2_7b_humor_sft/checkpoint-best"
        $PYTHON scripts/train_humor.py --eval_only --humor_eval_samples 100
    else
        echo "❌ No trained model found at outputs/qwen2_7b_humor_sft/checkpoint-best"
        echo "   Please train a model first (option 3 or 4)"
    fi
}

# Generate captions for single image
generate_single() {
    echo ""
    echo "🎨 Generate Captions for Single Image"
    echo "============================================================"
    read -p "Enter image path: " image_path
    
    if [ ! -f "$image_path" ]; then
        echo "❌ Image not found: $image_path"
        return
    fi
    
    read -p "Number of captions [3]: " num_captions
    num_captions=${num_captions:-3}
    
    read -p "Style (default/sarcastic/absurd/relatable/narrator/deadpan) [default]: " style
    style=${style:-default}
    
    echo ""
    echo "Generating $num_captions caption(s) in '$style' style..."
    
    $PYTHON scripts/inference_humor.py \
        --image "$image_path" \
        --num_captions "$num_captions" \
        --style "$style" \
        --score_humor
}

# Generate captions for directory
generate_directory() {
    echo ""
    echo "🎨 Generate Captions for Directory"
    echo "============================================================"
    read -p "Enter directory path: " dir_path
    
    if [ ! -d "$dir_path" ]; then
        echo "❌ Directory not found: $dir_path"
        return
    fi
    
    read -p "Number of captions per image [3]: " num_captions
    num_captions=${num_captions:-3}
    
    read -p "Style [default]: " style
    style=${style:-default}
    
    echo ""
    echo "Processing all images in: $dir_path"
    
    $PYTHON scripts/inference_humor.py \
        --image "$dir_path" \
        --num_captions "$num_captions" \
        --style "$style" \
        --score_humor
}

# Start TensorBoard
start_tensorboard() {
    echo ""
    echo "📈 Starting TensorBoard..."
    echo "============================================================"
    echo "TensorBoard will be available at: http://localhost:6006"
    echo "Press Ctrl+C to stop"
    echo ""
    
    tensorboard --logdir outputs/logs
}

# Check GPU status
check_gpu() {
    echo ""
    echo "🖥️  GPU Status"
    echo "============================================================"
    
    $PYTHON -c "
import torch

print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')

if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'GPU count: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'\nGPU {i}: {torch.cuda.get_device_name(i)}')
        mem_allocated = torch.cuda.memory_allocated(i) / 1024**3
        mem_reserved = torch.cuda.memory_reserved(i) / 1024**3
        mem_total = torch.cuda.get_device_properties(i).total_memory / 1024**3
        print(f'  Memory - Allocated: {mem_allocated:.2f} GB')
        print(f'  Memory - Reserved: {mem_reserved:.2f} GB')
        print(f'  Memory - Total: {mem_total:.2f} GB')
else:
    print('❌ No GPU available')
"
    
    echo ""
    if command -v nvidia-smi &> /dev/null; then
        echo "nvidia-smi output:"
        nvidia-smi
    else
        echo "nvidia-smi not available"
    fi
}

# Main loop
while true; do
    show_menu
    
    case $choice in
        1) test_humor_scorer ;;
        2) verify_dataset ;;
        3) start_training ;;
        4) start_quick_training ;;
        5) evaluate_model ;;
        6) generate_single ;;
        7) generate_directory ;;
        8) start_tensorboard ;;
        9) check_gpu ;;
        0) 
            echo ""
            echo "👋 Goodbye!"
            exit 0
            ;;
        *)
            echo "❌ Invalid option. Please choose 0-9."
            ;;
    esac
    
    echo ""
    read -p "Press Enter to continue..."
done
