#!/bin/bash
# Helper script to prepare HuggingFace Spaces deployment
# Run from project root: bash prepare_hf_space.sh

set -e

echo "============================================"
echo "HuggingFace Spaces Deployment Preparation"
echo "============================================"
echo ""

# Check if we're in the right directory
if [ ! -d "hf_spaces" ]; then
    echo "❌ Error: hf_spaces directory not found"
    echo "   Run this script from the project root (D:/meme_caption_ai)"
    exit 1
fi

# Ask for Space details
read -p "Enter your HuggingFace username: " HF_USERNAME
read -p "Enter your Space name: " SPACE_NAME

SPACE_DIR="../${SPACE_NAME}"

echo ""
echo "📦 Creating Space directory at: $SPACE_DIR"
mkdir -p "$SPACE_DIR"

# Copy HF Spaces files
echo "📄 Copying HF Spaces files..."
cp -r hf_spaces/* "$SPACE_DIR/"

# Copy source code
echo "💻 Copying source code..."
cp -r src "$SPACE_DIR/"
cp -r configs "$SPACE_DIR/"

# Copy preprocessed dataset
echo "📊 Copying preprocessed dataset..."
mkdir -p "$SPACE_DIR/Data/processed"

if [ -d "Data/processed/meme_captions_augmented" ]; then
    echo "  ✅ Found augmented dataset, copying..."
    cp -r Data/processed/meme_captions_augmented "$SPACE_DIR/Data/processed/"
    echo "  ✅ Augmented dataset copied (~3k samples)"
else
    echo "  ℹ️  Augmented dataset not found, using original..."
    cp -r Data/processed/meme_captions "$SPACE_DIR/Data/processed/"
    echo "  ✅ Original dataset copied (~1.5k samples)"
fi

# Create outputs directory structure
echo "📁 Creating output directories..."
mkdir -p "$SPACE_DIR/outputs/qwen2vl_meme_sft"
mkdir -p "$SPACE_DIR/outputs/logs"

# Initialize Git repository
cd "$SPACE_DIR"

echo ""
echo "🔧 Initializing Git repository..."
git init

# Set up Git LFS
echo "📦 Setting up Git LFS..."
git lfs install

# Track large files
git lfs track "outputs/**/*.bin"
git lfs track "outputs/**/*.safetensors"
git lfs track "outputs/**/*.pt"
git lfs track "outputs/**/*.pth"
git lfs track "Data/**/*.arrow"
git lfs track "Data/**/*.parquet"

echo "  ✅ Git LFS configured"

# Add remote
git remote add origin "https://huggingface.co/spaces/${HF_USERNAME}/${SPACE_NAME}"

echo ""
echo "============================================"
echo "✅ Preparation Complete!"
echo "============================================"
echo ""
echo "📁 Space directory: $SPACE_DIR"
echo "🌐 Space URL: https://huggingface.co/spaces/${HF_USERNAME}/${SPACE_NAME}"
echo ""
echo "Next steps:"
echo "  1. cd $SPACE_DIR"
echo "  2. git add ."
echo "  3. git commit -m 'Initial deployment: 25-min training setup'"
echo "  4. git push -u origin main"
echo ""
echo "⏱️  Upload may take 10-30 minutes depending on dataset size"
echo ""
echo "After upload:"
echo "  1. Go to your Space on HuggingFace"
echo "  2. Enable GPU (A10G 24GB) in Settings"
echo "  3. Enable Persistent Storage in Settings"
echo "  4. Wait for build to complete (~5-10 min)"
echo "  5. Start training! 🚀"
echo ""
