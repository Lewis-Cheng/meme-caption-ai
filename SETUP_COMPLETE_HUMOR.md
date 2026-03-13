# 🎭 Qwen2-VL-7B Humor Caption Fine-tuning - Complete Setup

## ✅ Setup Complete!

I've set up everything you need to fine-tune Qwen2-VL-7B for generating **funny text narrations** from meme images, with **Humor Score** as the primary evaluation metric.

---

## 📊 What Has Been Created

### 1. **Humor Scoring System** ✨
- **File**: `src/evaluation/humor_scorer.py`
- **Features**:
  - Multi-method humor evaluation (6 components)
  - Scores: format, sentiment, surprise, length, punctuation, informality
  - Overall humor score (0-1 range)
  - Batch processing support

### 2. **Training Configuration** 📝
- **File**: `configs/training_config_qwen2_7b_humor.yaml`
- **Optimizations**:
  - Temperature 1.0 for creative generation
  - LoRA rank 32 for better humor learning
  - Humor score as primary metric
  - Multiple humor style prompts

### 3. **Humor-Aware Training Script** 🏋️
- **File**: `scripts/train_humor.py`
- **Features**:
  - Integrated humor evaluation during training
  - Tracks humor metrics alongside standard metrics
  - Saves best model based on humor score
  - Extended `HumorAwareTrainer` class

### 4. **Inference Script** 🎨
- **File**: `scripts/inference_humor.py`
- **Features**:
  - Generate captions in 6 different humor styles
  - Multiple captions per image with scoring
  - Comparison between base and fine-tuned models
  - Batch processing for directories

### 5. **Quick Start Menu** 🚀
- **File**: `quick_start.sh` (executable)
- **Interactive menu** for:
  - Testing humor scorer
  - Verifying dataset
  - Starting training (full or quick test)
  - Evaluating models
  - Generating captions
  - Monitoring with TensorBoard

### 6. **Comprehensive Guide** 📚
- **File**: `HUMOR_TRAINING_GUIDE.md`
- Complete documentation with:
  - Setup instructions
  - Training procedures
  - Inference examples
  - Troubleshooting
  - FAQ

---

## 🚀 Quick Start (3 Steps)

### Step 1: Test the Setup

```bash
cd /home/chocheng9/images_reduced/meme_caption_ai

# Option A: Use interactive menu
./quick_start.sh

# Option B: Manual commands
/home/chocheng9/images_reduced/.venv/bin/python src/evaluation/humor_scorer.py
```

### Step 2: Start Training

```bash
# Full training (~4-8 hours on L40)
/home/chocheng9/images_reduced/.venv/bin/python scripts/train_humor.py

# OR Quick test (30 mins, 100 samples)
./quick_start.sh  # Then select option 4
```

### Step 3: Generate Captions

```bash
# Single image
/home/chocheng9/images_reduced/.venv/bin/python scripts/inference_humor.py \
    --image path/to/image.jpg \
    --num_captions 3 \
    --score_humor

# Directory of images
/home/chocheng9/images_reduced/.venv/bin/python scripts/inference_humor.py \
    --image path/to/images/ \
    --score_humor
```

---

## 📈 System Status

### ✅ Environment
- **Python**: 3.12.0
- **PyTorch**: 2.10.0+cu128
- **GPU**: NVIDIA L40 (48GB) - Perfect for training!
- **Virtual Environment**: Configured and active

### ✅ Dataset
- **Train**: 5,210 samples
- **Validation**: 724 samples
- **Test**: 943 samples
- **Location**: `Data/processed/meme_captions/`

### ✅ Dependencies
- transformers ✓
- peft (LoRA) ✓
- torch (CUDA) ✓
- datasets ✓
- PIL ✓

---

## 🎯 Training Details

### Model Architecture
- **Base Model**: Qwen2-VL-7B-Instruct (vision-language)
- **Fine-tuning**: LoRA (Low-Rank Adaptation)
- **Quantization**: 4-bit (QLoRA) for memory efficiency
- **LoRA Rank**: 32 (higher for better humor learning)

### Training Parameters
```yaml
num_train_epochs: 5
batch_size: 2
gradient_accumulation_steps: 8
learning_rate: 2.0e-4
temperature: 1.0  # Higher for creativity
```

### Expected Performance
- **Training Time**: 4-8 hours on L40
- **Memory Usage**: ~20-30GB VRAM
- **Baseline Humor Score**: 0.3-0.4
- **Target Humor Score**: 0.6-0.8

---

## 🎭 Humor Styles Available

1. **default** - General funny captions
2. **sarcastic** - Dry, ironic humor
3. **absurd** - Surreal, unexpected humor
4. **relatable** - "When you..." format
5. **narrator** - Documentary-style narration
6. **deadpan** - Matter-of-fact observations

Example usage:
```bash
/home/chocheng9/images_reduced/.venv/bin/python scripts/inference_humor.py \
    --image test.jpg \
    --style relatable \
    --num_captions 5 \
    --score_humor
```

---

## 📊 Humor Scoring Breakdown

The `HumorScorer` evaluates captions on 6 dimensions:

| Component | Weight | Description |
|-----------|--------|-------------|
| **Format** | 25% | Meme formats ("When you...", "POV:", "Nobody:") |
| **Sentiment** | 15% | Emotional intensity |
| **Surprise** | 20% | Unexpected elements, contrasts |
| **Length** | 10% | Appropriate length (5-20 words) |
| **Punctuation** | 10% | Expressive punctuation (!, ?, ...) |
| **Informality** | 20% | Internet slang, casual language |

**Overall Humor Score** = Weighted average (0-1 range)

---

## 📁 Project Structure

```
meme_caption_ai/
├── HUMOR_TRAINING_GUIDE.md          ✨ Complete guide
├── quick_start.sh                    ✨ Interactive menu
│
├── configs/
│   ├── model_config.yaml             Original config
│   └── training_config_qwen2_7b_humor.yaml  ✨ Humor-optimized
│
├── src/
│   ├── evaluation/
│   │   └── humor_scorer.py           ✨ Humor scoring module
│   └── training/
│       ├── qwen2vl_wrapper.py        Model wrapper
│       └── sft_trainer.py            Training loop
│
├── scripts/
│   ├── train_humor.py                ✨ Main training script
│   └── inference_humor.py            ✨ Caption generation
│
├── Data/
│   └── processed/
│       └── meme_captions/            Training dataset
│
└── outputs/
    ├── qwen2_7b_humor_sft/           Training outputs
    ├── logs/                         TensorBoard logs
    └── generated_captions/           Inference outputs
```

---

## 🔧 Common Commands

### Training
```bash
# Start training
/home/chocheng9/images_reduced/.venv/bin/python scripts/train_humor.py

# Resume from checkpoint
/home/chocheng9/images_reduced/.venv/bin/python scripts/train_humor.py \
    --resume_from ./outputs/qwen2_7b_humor_sft/checkpoint-500

# Evaluation only
/home/chocheng9/images_reduced/.venv/bin/python scripts/train_humor.py \
    --eval_only --humor_eval_samples 100
```

### Monitoring
```bash
# Start TensorBoard
tensorboard --logdir outputs/logs
# Open: http://localhost:6006

# Check GPU status
nvidia-smi
```

### Inference
```bash
# Generate with fine-tuned model
/home/chocheng9/images_reduced/.venv/bin/python scripts/inference_humor.py \
    --image test.jpg \
    --model_path ./outputs/qwen2_7b_humor_sft/checkpoint-best \
    --score_humor

# Compare base vs fine-tuned
/home/chocheng9/images_reduced/.venv/bin/python scripts/inference_humor.py \
    --image test.jpg \
    --use_base_model \
    --score_humor
```

---

## 🎓 Next Steps

### 1. **Start Training** (Recommended)
```bash
# Quick test first (100 samples, 30 mins)
./quick_start.sh  # Select option 4

# Then full training (5210 samples, 4-8 hours)
./quick_start.sh  # Select option 3
```

### 2. **Monitor Training**
```bash
# In another terminal
tensorboard --logdir outputs/logs
```

Watch these metrics:
- `train/loss` - should decrease
- `eval/humor_score` - should increase (target: 0.6-0.8)
- `eval/format_score` - meme format usage
- `eval/surprise_score` - creativity

### 3. **Test Inference**
```bash
# After training completes
/home/chocheng9/images_reduced/.venv/bin/python scripts/inference_humor.py \
    --image Data/processed/meme_captions/test/sample.jpg \
    --num_captions 5 \
    --score_humor
```

### 4. **Iterate & Improve**
- Adjust temperature for more/less creativity
- Try different humor styles
- Fine-tune with augmented data (if needed)
- Experiment with prompts

---

## 📚 Documentation

- **Main Guide**: [HUMOR_TRAINING_GUIDE.md](HUMOR_TRAINING_GUIDE.md)
- **Original Training Guide**: [TRAINING_GUIDE.md](TRAINING_GUIDE.md)
- **Project Summary**: [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)
- **Implementation Summary**: [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md)

---

## 🐛 Troubleshooting

### Out of Memory
```yaml
# Edit configs/training_config_qwen2_7b_humor.yaml
per_device_train_batch_size: 1
gradient_accumulation_steps: 16
```

### Low Humor Scores
- Increase temperature: `--temperature 1.2`
- Try different styles: `--style absurd`
- Train longer: increase `num_train_epochs`

### Model Not Loading
```bash
# Check model cache
ls ~/.cache/huggingface/hub/models--Qwen--Qwen2-VL-7B-Instruct
```

---

## 💡 Tips for Best Results

1. **Temperature**: 0.9-1.2 for creative humor
2. **Multiple Generations**: Generate 3-5 captions, pick best
3. **Style Matching**: Use appropriate style for image type
4. **Evaluation**: Always score humor during inference

---

## 🎉 You're All Set!

Everything is configured and ready to go. Your L40 GPU is perfect for this task!

**Recommended first command:**
```bash
./quick_start.sh
```

This will open an interactive menu where you can:
1. Test the humor scorer
2. Verify the dataset
3. Start training
4. Generate captions
5. Monitor with TensorBoard

Good luck with your humor caption generation! 🚀

---

## 📞 Support

If you encounter issues:
1. Check [HUMOR_TRAINING_GUIDE.md](HUMOR_TRAINING_GUIDE.md) troubleshooting section
2. Review training logs: `outputs/logs/`
3. Test with base model first: `--use_base_model`
4. Verify dataset: `./quick_start.sh` → option 2

---

## 📊 Expected Results

### Before Fine-tuning
```
Humor Score: 0.3-0.4
Caption: "A dog looking at the camera"
```

### After Fine-tuning
```
Humor Score: 0.7-0.8
Caption: "POV: Your dog judging your life choices at 3am"
```

---

**Happy Training! 🎭**
