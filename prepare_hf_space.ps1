# PowerShell script to prepare HuggingFace Spaces deployment
# Run from project root: .\prepare_hf_space.ps1

Write-Host "============================================" -ForegroundColor Cyan
Write-Host "HuggingFace Spaces Deployment Preparation" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""

# Check if we're in the right directory
if (-not (Test-Path "hf_spaces")) {
    Write-Host "❌ Error: hf_spaces directory not found" -ForegroundColor Red
    Write-Host "   Run this script from the project root (D:/meme_caption_ai)" -ForegroundColor Red
    exit 1
}

# Ask for Space details
$HF_USERNAME = Read-Host "Enter your HuggingFace username"
$SPACE_NAME = Read-Host "Enter your Space name"

$SPACE_DIR = "..\$SPACE_NAME"

Write-Host ""
Write-Host "📦 Creating Space directory at: $SPACE_DIR" -ForegroundColor Green
New-Item -ItemType Directory -Force -Path $SPACE_DIR | Out-Null

# Copy HF Spaces files
Write-Host "📄 Copying HF Spaces files..." -ForegroundColor Yellow
Copy-Item -Recurse -Force "hf_spaces\*" "$SPACE_DIR\"

# Copy source code
Write-Host "💻 Copying source code..." -ForegroundColor Yellow
Copy-Item -Recurse -Force "src" "$SPACE_DIR\"
Copy-Item -Recurse -Force "configs" "$SPACE_DIR\"

# Copy preprocessed dataset
Write-Host "📊 Copying preprocessed dataset..." -ForegroundColor Yellow
New-Item -ItemType Directory -Force -Path "$SPACE_DIR\Data\processed" | Out-Null

if (Test-Path "Data\processed\meme_captions_augmented") {
    Write-Host "  ✅ Found augmented dataset, copying..." -ForegroundColor Green
    Copy-Item -Recurse -Force "Data\processed\meme_captions_augmented" "$SPACE_DIR\Data\processed\"
    Write-Host "  ✅ Augmented dataset copied (~3k samples)" -ForegroundColor Green
} else {
    Write-Host "  ℹ️  Augmented dataset not found, using original..." -ForegroundColor Yellow
    Copy-Item -Recurse -Force "Data\processed\meme_captions" "$SPACE_DIR\Data\processed\"
    Write-Host "  ✅ Original dataset copied (~1.5k samples)" -ForegroundColor Green
}

# Create outputs directory structure
Write-Host "📁 Creating output directories..." -ForegroundColor Yellow
New-Item -ItemType Directory -Force -Path "$SPACE_DIR\outputs\qwen2vl_meme_sft" | Out-Null
New-Item -ItemType Directory -Force -Path "$SPACE_DIR\outputs\logs" | Out-Null

# Initialize Git repository
Set-Location $SPACE_DIR

Write-Host ""
Write-Host "🔧 Initializing Git repository..." -ForegroundColor Yellow
git init

# Set up Git LFS
Write-Host "📦 Setting up Git LFS..." -ForegroundColor Yellow
git lfs install

# Track large files
git lfs track "outputs/**/*.bin"
git lfs track "outputs/**/*.safetensors"
git lfs track "outputs/**/*.pt"
git lfs track "outputs/**/*.pth"
git lfs track "Data/**/*.arrow"
git lfs track "Data/**/*.parquet"

Write-Host "  ✅ Git LFS configured" -ForegroundColor Green

# Add remote
git remote add origin "https://huggingface.co/spaces/$HF_USERNAME/$SPACE_NAME"

Write-Host ""
Write-Host "============================================" -ForegroundColor Cyan
Write-Host "✅ Preparation Complete!" -ForegroundColor Green
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "📁 Space directory: $SPACE_DIR" -ForegroundColor White
Write-Host "🌐 Space URL: https://huggingface.co/spaces/$HF_USERNAME/$SPACE_NAME" -ForegroundColor White
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Yellow
Write-Host "  1. cd $SPACE_DIR" -ForegroundColor White
Write-Host "  2. git add ." -ForegroundColor White
Write-Host "  3. git commit -m 'Initial deployment: 25-min training setup'" -ForegroundColor White
Write-Host "  4. git push -u origin main" -ForegroundColor White
Write-Host ""
Write-Host "⏱️  Upload may take 10-30 minutes depending on dataset size" -ForegroundColor Yellow
Write-Host ""
Write-Host "After upload:" -ForegroundColor Yellow
Write-Host "  1. Go to your Space on HuggingFace" -ForegroundColor White
Write-Host "  2. Enable GPU (A10G 24GB) in Settings" -ForegroundColor White
Write-Host "  3. Enable Persistent Storage in Settings" -ForegroundColor White
Write-Host "  4. Wait for build to complete (~5-10 min)" -ForegroundColor White
Write-Host "  5. Start training! 🚀" -ForegroundColor Green
Write-Host ""
