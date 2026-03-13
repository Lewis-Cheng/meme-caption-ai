# Qwen2-VL-7B Humor Caption Fine-tuning Guide

## 🎯 Project Goal

Fine-tune Qwen2-VL-7B to generate **funny text narrations** from meme images, with **Humor Score** as the primary evaluation metric.

---

## 📊 Project Overview

### What We've Built

1. **Humor Scoring System** (`src/evaluation/humor_scorer.py`)
   - Multi-method humor evaluation
   - Scores: format, sentiment, surprise, length, punctuation, informality
   - Overall humor score (0-1 range)

2. **Training Configuration** (`configs/training_config_qwen2_7b_humor.yaml`)
   - Optimized for humor generation
   - Higher temperature (1.0) for creativity
   - LoRA rank 32 for better learning
   - Humor score as primary metric

3. **Humor-Aware Training Script** (`scripts/train_humor.py`)
   - Integrated humor evaluation during training
   - Tracks humor metrics alongside standard metrics
   - Saves best model based on humor score

4. **Inference Script** (`scripts/inference_humor.py`)
   - Generate captions in multiple humor styles
   - Multiple captions per image
   - Optional humor scoring of outputs

---

## 🚀 Quick Start

### Step 1: Configure Python Environment

```bash
cd /home/chocheng9/images_reduced/meme_caption_ai

# Check Python version (should be 3.8+)
python --version

# Check if virtual environment exists
ls .venv/

# Activate virtual environment (if exists)
source .venv/bin/activate
```

### Step 2: Install Dependencies

```bash
# Install missing packages for humor scoring
pip install nltk rouge-score

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger')"

# Verify installation
python -c "from src.evaluation.humor_scorer import HumorScorer; print('✅ Humor scorer ready')"
```

### Step 3: Test Humor Scorer

```bash
# Test the humor scoring module
python src/evaluation/humor_scorer.py
```

Expected output: Scores for different caption styles

### Step 4: Verify Dataset

```bash
# Check dataset structure
python -c "
from datasets import load_from_disk
train = load_from_disk('./Data/processed/meme_captions/train')
print(f'Train samples: {len(train)}')
print(f'Sample keys: {list(train[0].keys())}')
print(f'Sample caption: {train[0][\"text\"][:100]}')
"
```

---

## 🏋️ Training

### Option A: Quick Training (Recommended)

```bash
python scripts/train_humor.py
```

This will:
- Load Qwen2-VL-7B with 4-bit quantization
- Apply LoRA fine-tuning (rank 32)
- Train for 5 epochs with humor-aware evaluation
- Save best model based on humor score

### Option B: Custom Training

```bash
# With augmented data (if available)
python scripts/train_humor.py --use_augmented

# Resume from checkpoint
python scripts/train_humor.py --resume_from ./outputs/qwen2_7b_humor_sft/checkpoint-500

# Evaluation only (no training)
python scripts/train_humor.py --eval_only --humor_eval_samples 100
```

### Training Configuration

Key hyperparameters in `configs/training_config_qwen2_7b_humor.yaml`:

```yaml
num_train_epochs: 5
per_device_train_batch_size: 2
gradient_accumulation_steps: 8  # Effective batch = 16
learning_rate: 2.0e-4
temperature: 1.0  # For creative generation
lora_rank: 32
metric_for_best_model: "humor_score"  # Primary metric
```

### Expected Training Time

- **GPU**: ~4-8 hours on A10G/A100 (24GB+)
- **Batch size**: Adjust based on GPU memory
  - 8GB GPU: batch_size=1, gradient_accumulation=16
  - 16GB GPU: batch_size=2, gradient_accumulation=8
  - 24GB+ GPU: batch_size=4, gradient_accumulation=4

---

## 📊 Monitoring Training

### TensorBoard

```bash
# Start TensorBoard (in separate terminal)
tensorboard --logdir outputs/logs

# Open in browser
# http://localhost:6006
```

Key metrics to watch:
- `train/loss` - should decrease
- `eval/loss` - should decrease (watch for overfitting)
- `eval/humor_score` - should increase (primary metric)
- `eval/format_score`, `eval/surprise_score` - component metrics

### Training Logs

Logs are saved in:
- `outputs/logs/` - TensorBoard logs
- `outputs/qwen2_7b_humor_sft/` - Checkpoints
- `outputs/qwen2_7b_humor_sft/evaluation/` - Humor metrics JSON

---

## 🎭 Inference & Caption Generation

### Generate Captions for Single Image

```bash
python scripts/inference_humor.py \
  --image path/to/image.jpg \
  --num_captions 3 \
  --score_humor \
  --style relatable \
  --temperature 1.0
```

### Generate for Multiple Images

```bash
python scripts/inference_humor.py \
  --image path/to/image/directory/ \
  --num_captions 5 \
  --score_humor \
  --style default
```

### Humor Styles

Available styles (`--style` parameter):
- `default` - General funny captions
- `sarcastic` - Dry, ironic humor
- `absurd` - Surreal, unexpected humor
- `relatable` - "When you..." format
- `narrator` - Documentary-style narration
- `deadpan` - Matter-of-fact funny observations

### Compare Base vs Fine-tuned Model

```bash
# Base model (no fine-tuning)
python scripts/inference_humor.py \
  --image test.jpg \
  --use_base_model \
  --score_humor

# Fine-tuned model
python scripts/inference_humor.py \
  --image test.jpg \
  --model_path ./outputs/qwen2_7b_humor_sft/checkpoint-best \
  --score_humor
```

---

## 📈 Evaluation Metrics

### Humor Score Components

The `HumorScorer` evaluates:

1. **Format Score (25%)** - Uses meme formats like "When you...", "POV:", "Nobody:"
2. **Sentiment Score (15%)** - Emotional intensity
3. **Surprise Score (20%)** - Unexpected elements, contrasts
4. **Length Score (10%)** - Appropriate caption length (5-20 words)
5. **Punctuation Score (10%)** - Expressive punctuation (!, ?, ...)
6. **Informality Score (20%)** - Internet slang, casual language

**Overall Humor Score** = Weighted average (0-1 range)

### Interpreting Scores

- **0.0 - 0.3**: Low humor (too formal/descriptive)
- **0.3 - 0.5**: Moderate humor (some funny elements)
- **0.5 - 0.7**: Good humor (recognizable meme style)
- **0.7 - 1.0**: Excellent humor (very funny, meme-like)

### Additional Metrics

Standard metrics also tracked:
- CLIP similarity (image-text relevance)
- BLEU/ROUGE (language quality)
- Diversity (distinct-n, self-BLEU)

---

## 🔧 Troubleshooting

### Out of Memory (OOM) Errors

**Reduce batch size:**
```yaml
# In configs/training_config_qwen2_7b_humor.yaml
per_device_train_batch_size: 1
gradient_accumulation_steps: 16
```

**Enable CPU offloading:**
```yaml
# In configs/model_config.yaml
device:
  use_cpu_offload: true
```

### Model Not Loading

**Check model cache:**
```bash
ls ~/.cache/huggingface/hub/models--Qwen--Qwen2-VL-7B-Instruct
```

**Re-download if needed:**
```bash
python -c "
from transformers import AutoModel
model = AutoModel.from_pretrained('Qwen/Qwen2-VL-7B-Instruct', trust_remote_code=True)
"
```

### Low Humor Scores

**Increase temperature:**
```bash
python scripts/inference_humor.py --temperature 1.2
```

**Try different styles:**
```bash
python scripts/inference_humor.py --style absurd
python scripts/inference_humor.py --style sarcastic
```

**Train longer:**
- Increase epochs in config
- Use augmented data

### Captions Too Generic

- Fine-tune with more data
- Increase LoRA rank to 64
- Use style-specific training data
- Adjust temperature/top_p during generation

---

## 📂 Project Structure

```
meme_caption_ai/
├── configs/
│   ├── model_config.yaml                    # Model & LoRA config
│   └── training_config_qwen2_7b_humor.yaml # Humor training config
│
├── Data/
│   └── processed/
│       └── meme_captions/                   # Training dataset
│           ├── train/
│           ├── validation/
│           └── test/
│
├── src/
│   ├── evaluation/
│   │   └── humor_scorer.py                  # ✨ Humor scoring module
│   └── training/
│       ├── qwen2vl_wrapper.py              # Model wrapper
│       └── sft_trainer.py                   # Training loop
│
├── scripts/
│   ├── train_humor.py                       # ✨ Main training script
│   └── inference_humor.py                   # ✨ Caption generation
│
└── outputs/
    ├── qwen2_7b_humor_sft/                  # Training outputs
    │   ├── checkpoint-best/                 # Best model
    │   └── evaluation/                      # Humor metrics
    ├── logs/                                # TensorBoard logs
    └── generated_captions/                  # Inference outputs
```

---

## 🎯 Expected Results

### After Training

**Baseline (before fine-tuning):**
- Humor score: ~0.3-0.4
- Generic, descriptive captions
- Limited meme format usage

**After fine-tuning:**
- Humor score: ~0.6-0.8
- Meme-style captions
- Uses formats like "When you...", "POV:", etc.
- More creative and relatable

### Example Outputs

**Before:**
```
"A dog looking at the camera"
"A person sitting at a computer"
```

**After:**
```
"Nobody:
Absolutely nobody:
Me at 3am: *eating shredded cheese from the bag*"

"When you realize it's Monday tomorrow but you haven't finished your weekend"

"POV: You're trying to be productive but your brain won't cooperate"
```

---

## 📚 Next Steps

1. **Train the model:**
   ```bash
   python scripts/train_humor.py
   ```

2. **Test inference:**
   ```bash
   python scripts/inference_humor.py --image test.jpg --score_humor
   ```

3. **Evaluate results:**
   - Check TensorBoard for training curves
   - Review generated captions
   - Compare humor scores before/after fine-tuning

4. **Iterate:**
   - Adjust temperature for more/less creativity
   - Try different humor styles
   - Fine-tune with augmented data
   - Experiment with prompts

---

## 🔗 Resources

- **Model**: [Qwen2-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct)
- **Dataset**: `Data/processed/meme_captions/`
- **LoRA Paper**: [Low-Rank Adaptation](https://arxiv.org/abs/2106.09685)
- **Humor in AI**: Research on computational humor detection

---

## 💡 Tips for Best Results

1. **Temperature matters**: 
   - 0.7-0.9 for safer humor
   - 1.0-1.2 for creative/risky humor

2. **Multiple generations**: 
   - Generate 3-5 captions per image
   - Pick best based on humor score

3. **Style matching**: 
   - Use different styles for different image types
   - "relatable" works well for everyday situations
   - "absurd" for surreal/weird images

4. **Evaluation**: 
   - Always score humor during inference
   - Track which styles work best
   - Iterate based on results

---

## ❓ FAQ

**Q: Why Qwen2-VL-7B instead of text-only models?**
A: Vision-language models understand both image and text context, crucial for generating relevant meme captions.

**Q: Can I use a smaller model?**
A: Yes, try Qwen2-VL-2B for faster training/inference, but humor quality may be lower.

**Q: How much data do I need?**
A: Current dataset (~1500 samples) is sufficient for LoRA fine-tuning. More data improves quality.

**Q: Can I add custom humor styles?**
A: Yes! Edit the `style_templates` in the config and inference script.

**Q: How to improve humor scores?**
A: 
- Train longer
- Use augmented data
- Increase temperature during generation
- Fine-tune with high-humor-score examples

---

## 📞 Support

For issues or questions:
1. Check troubleshooting section above
2. Review training logs in `outputs/logs/`
3. Test with base model first (`--use_base_model`)
4. Verify dataset loading

Good luck with your humor caption generation! 🎭
