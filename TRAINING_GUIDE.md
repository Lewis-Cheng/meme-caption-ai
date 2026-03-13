# Qwen2-VL Meme Caption Fine-Tuning Guide
## Optimized Strategy for 1.5k Samples

This guide implements the research-backed approach for fine-tuning vision-language models with limited data.

---

## 📋 Strategy Overview

Based on recent research, 1.5k labeled images **is enough** to fine-tune Qwen2-VL-7B when using:

1. **LoRA/QLoRA** (parameter-efficient fine-tuning)
2. **Data augmentation** (synthetic paraphrasing to 3-6k effective samples)
3. **Early stopping** (3-4 epochs with validation monitoring)
4. **Strong baseline** (zero-shot evaluation first)

### Our Implementation:
- ✅ **Stage 0**: Zero-shot baseline evaluation
- ✅ **Stage 1**: SFT with QLoRA (4-bit quantization)
- ✅ **Stage 2**: Data augmentation with paraphrasing
- ✅ **Stage 3**: Comprehensive evaluation metrics

---

## 🚀 Quick Start

### 1. Install Missing Dependencies

```bash
pip install nltk rouge-score
```

### 2. Choose Your Path

#### **Path A: Quick Training** (Skip augmentation, use original 1.5k)
```bash
# Train directly on original dataset
python scripts/train_sft.py
```

#### **Path B: Recommended** (With augmentation, 3-6k effective samples)
```bash
# Step 1: Augment data (2-3 hours on GPU)
python scripts/augment_data.py

# Step 2: Train on augmented data
python scripts/train_sft.py --use_augmented
```

#### **Path C: Full Pipeline** (Baseline + Augmentation + Training)
```bash
# Step 1: Zero-shot baseline (optional, 30-60 min)
python scripts/evaluate_baseline.py

# Step 2: Augment data
python scripts/augment_data.py

# Step 3: Train
python scripts/train_sft.py --use_augmented
```

---

## 📊 Stage 0: Zero-Shot Baseline (Optional)

Evaluate Qwen2-VL without any fine-tuning to establish baseline performance.

```bash
python scripts/evaluate_baseline.py
```

**What it does:**
- Loads pre-trained Qwen2-VL-7B-Instruct
- Generates captions for validation set (165 samples)
- Generates captions for test set sample (50 samples)
- Saves results to `outputs/baseline_evaluation/`

**Expected time:** 30-60 minutes on GPU, 2-3 hours on CPU

**Output:**
- JSON files with generated vs. reference captions
- Example outputs printed to console
- Statistics on caption lengths

---

## 🔄 Stage 2: Data Augmentation

Expand 1,489 samples to ~3,000-4,500 effective training pairs through paraphrasing.

```bash
python scripts/augment_data.py
```

**What it does:**
- Loads teacher model (Qwen2-VL-7B-Instruct)
- For each training image:
  - Generates 2 paraphrased variants of the caption
  - (Optional) Adds reasoning traces
  - (Optional) Generates style-specific variants
- Saves augmented dataset to `Data/processed/meme_captions_augmented/`

**Configuration** (edit in script):
```python
augmentation_config = {
    'paraphrase': True,
    'num_paraphrases': 2,  # 2 variants → 3x data
    'reasoning': False,     # CoT reasoning (slow)
    'style_variants': False # Style-specific captions
}
```

**Expected time:** 2-3 hours on GPU for full augmentation

**Output:**
- Train: ~3,120 samples (3x original 1,040)
- Validation: ~330 samples (2x original 165)
- Test: 284 samples (unchanged)

---

## 🏋️ Stage 1: Supervised Fine-Tuning

Train Qwen2-VL with LoRA adapters on meme captions.

### Basic Training (Original Data)
```bash
python scripts/train_sft.py
```

### Training with Augmented Data (Recommended)
```bash
python scripts/train_sft.py --use_augmented
```

### Resume from Checkpoint
```bash
python scripts/train_sft.py --resume_from outputs/qwen2vl_meme_sft/checkpoint-step_500
```

**Training Configuration:**
- **Model**: Qwen2-VL-7B-Instruct with 4-bit QLoRA
- **LoRA**: r=16, alpha=32, dropout=0.05
- **Epochs**: 4 (reduced from 5 to prevent overfitting)
- **Batch size**: 1 per device
- **Gradient accumulation**: 8 steps (effective batch = 8)
- **Learning rate**: 2e-4 with cosine schedule
- **Warmup**: 5% of total steps
- **Early stopping**: Patience=5 eval steps, threshold=0.0005

**GPU Requirements:**
- **Local (RTX 4060 8GB)**: Can run inference/evaluation, but NOT training
- **HuggingFace Spaces (A10G 24GB)**: Recommended for training
- **Training time**: ~6-8 hours for 4 epochs on A10G

**Output:**
- Model checkpoints: `outputs/qwen2vl_meme_sft/checkpoint-best/`
- TensorBoard logs: `outputs/logs/`
- Training state: Auto-saved every 100 steps

### Monitor Training
```bash
tensorboard --logdir outputs/logs
```

Open browser to `http://localhost:6006`

---

## 📈 Evaluation

Evaluate trained model with comprehensive metrics.

```bash
python scripts/evaluate_model.py \
    --model_path outputs/qwen2vl_meme_sft/checkpoint-best \
    --split test \
    --max_samples 200
```

**Metrics Computed:**

1. **CLIP Similarity** (Image-Text Relevance)
   - Measures how well generated caption matches the image
   - Range: [0, 1], higher is better
   - Target: > 0.25 (better than random)

2. **BLEU Score** (Caption Quality)
   - Measures n-gram overlap with reference captions
   - Range: [0, 1], higher is better
   - Target: > 0.15 (reasonable paraphrasing)

3. **ROUGE Scores** (Content Coverage)
   - ROUGE-1: Unigram overlap
   - ROUGE-2: Bigram overlap
   - ROUGE-L: Longest common subsequence

4. **Diversity Metrics**
   - **Distinct-1/2**: Unique unigrams/bigrams ratio
   - **Self-BLEU**: Average similarity to other captions (lower = more diverse)
   - **Vocab size**: Number of unique words
   - **Avg length**: Average caption length in words

**Output:**
- JSON results: `outputs/evaluation/evaluation_test_TIMESTAMP.json`
- Console summary with all metrics
- First 10 examples with reference vs. generated

---

## 🎯 Expected Performance

Based on research with similar setups:

### Zero-Shot Baseline (Stage 0)
- CLIP similarity: ~0.22-0.27
- Captions: Generic, literal descriptions
- Style: Formal, not meme-like

### After SFT (Stage 1)
- CLIP similarity: ~0.28-0.35 (+20-30%)
- BLEU: ~0.15-0.25
- Captions: More punchy, meme-style humor
- Distinct-2: ~0.7-0.8 (good diversity)

### After SFT + Augmentation (Stage 2)
- CLIP similarity: ~0.30-0.37 (+35-40%)
- BLEU: ~0.18-0.28
- Better generalization
- More diverse vocabulary

### Signs of Success
✅ CLIP score improves by 20%+  
✅ Generated captions are short and punchy (5-15 words)  
✅ Distinct-2 > 0.7 (not repetitive)  
✅ Self-BLEU < 0.6 (diverse outputs)  

### Red Flags
⚠️ CLIP score < 0.2 (worse than baseline)  
⚠️ Self-BLEU > 0.8 (too repetitive)  
⚠️ Distinct-2 < 0.5 (mode collapse)  
⚠️ Eval loss increases after epoch 2 (overfitting)  

---

## 🔧 Troubleshooting

### OOM (Out of Memory) Errors
```bash
# Reduce batch size in configs/training_config.yaml
per_device_train_batch_size: 1
gradient_accumulation_steps: 4  # or 8
```

### Training Too Slow
- Use HuggingFace Spaces with A10G GPU
- Enable gradient checkpointing (already enabled)
- Skip data augmentation for first test run

### Model Not Learning
- Check learning rate (try 1e-4 to 3e-4)
- Increase LoRA rank (r=32 instead of 16)
- Disable early stopping temporarily
- Verify data loading: check first batch in debugger

### Poor Diversity (Repetitive Outputs)
- Increase temperature (0.8-1.0)
- Use nucleus sampling (top_p=0.95)
- Add repetition penalty (1.1-1.2)

### Overfitting
- Reduce epochs (3 instead of 4)
- Increase dropout (0.1 instead of 0.05)
- Use augmented data
- Enable early stopping (already enabled)

---

## 📁 Project Structure

```
meme_caption_ai/
├── configs/
│   ├── model_config.yaml          # Model & LoRA config
│   ├── training_config.yaml       # Training hyperparams (updated!)
│   ├── data_config.yaml           # Data preprocessing
│   └── evaluation_config.yaml     # Evaluation metrics
├── scripts/
│   ├── evaluate_baseline.py       # Stage 0: Zero-shot eval
│   ├── augment_data.py            # Stage 2: Data augmentation
│   ├── train_sft.py              # Stage 1: Main training
│   ├── evaluate_model.py          # Comprehensive evaluation
│   └── preprocess_with_hf.py      # Data preprocessing (done ✅)
├── src/
│   ├── data/
│   │   └── preprocessing.py       # Data pipeline (done ✅)
│   └── training/
│       ├── qwen2vl_wrapper.py     # Model wrapper with LoRA
│       └── sft_trainer.py         # Training loop with early stopping
├── Data/
│   ├── processed/
│   │   └── meme_captions/         # Original dataset (done ✅)
│   │       ├── train/             # 1,040 samples
│   │       ├── validation/        # 165 samples
│   │       └── test/              # 284 samples
│   └── processed/
│       └── meme_captions_augmented/  # Augmented (after Stage 2)
│           ├── train/             # ~3,120 samples
│           ├── validation/        # ~330 samples
│           └── test/              # 284 samples
└── outputs/
    ├── qwen2vl_meme_sft/          # Model checkpoints
    │   ├── checkpoint-best/       # Best model by eval loss
    │   ├── checkpoint-final/      # Final epoch checkpoint
    │   └── checkpoint-step_*/     # Periodic checkpoints
    ├── logs/                       # TensorBoard logs
    ├── baseline_evaluation/        # Stage 0 results
    └── evaluation/                 # Evaluation results
```

---

## 🚀 Deployment to HuggingFace Spaces

After training completes:

1. **Prepare checkpoint:**
```bash
# Best model is at:
outputs/qwen2vl_meme_sft/checkpoint-best/
```

2. **Create HF Space:**
- Go to https://huggingface.co/spaces
- Create new Space with Gradio SDK
- Select A10G GPU (24GB) for training
- Upload your code and checkpoint

3. **Required files:**
- `app.py` (Gradio interface)
- `requirements.txt`
- `checkpoint-best/` (LoRA adapters)

4. **Space configuration:**
```yaml
# README.md in Space
---
title: Meme Caption AI
emoji: 😂
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: "4.19.0"
app_file: app.py
pinned: false
---
```

See [HUGGINGFACE_SPACES_GUIDE.md](HUGGINGFACE_SPACES_GUIDE.md) for detailed steps.

---

## 📚 Key Research Citations

1. **Kaitchup (2024)**: Fine-tuning Qwen2-VL with 35-1k images using LoRA
2. **SmolVLM Course**: Parameter-efficient fine-tuning for VLMs
3. **LLM2LLM**: Data augmentation via teacher model distillation
4. **Overfitting observation**: Loss decreases but val metrics plateau at ~6 epochs on 1k samples

---

## ⏱️ Time Estimates

| Task | GPU (A10G) | CPU |
|------|-----------|-----|
| Data preprocessing | Done ✅ | Done ✅ |
| Zero-shot baseline | 30-45 min | 2-3 hours |
| Data augmentation | 2-3 hours | 8-10 hours |
| Training (4 epochs, original) | 4-6 hours | Not recommended |
| Training (4 epochs, augmented) | 6-8 hours | Not recommended |
| Evaluation | 15-30 min | 1-2 hours |
| **Total (recommended path)** | **9-12 hours** | **11-15 hours** |

---

## 🎯 Next Steps

1. **Install dependencies:**
   ```bash
   pip install nltk rouge-score
   ```

2. **Choose your strategy:**
   - Fast: `python scripts/train_sft.py` (4-6 hours)
   - Recommended: Augmentation + Training (9-12 hours)

3. **Monitor training:**
   ```bash
   tensorboard --logdir outputs/logs
   ```

4. **Evaluate results:**
   ```bash
   python scripts/evaluate_model.py --model_path outputs/qwen2vl_meme_sft/checkpoint-best
   ```

5. **Deploy to HF Spaces** (see guide)

---

## 💡 Tips for Best Results

1. **Start small**: Test on 100 samples first to verify pipeline works
2. **Monitor early**: Watch TensorBoard from step 1 to catch issues
3. **Use augmentation**: Worth the extra time for better generalization
4. **Enable early stopping**: Prevents wasting GPU hours on overfitting
5. **Keep baseline**: Compare fine-tuned model to zero-shot baseline
6. **Save checkpoints**: Resume if interrupted, compare different epochs

---

## 📞 Support

If you encounter issues:

1. Check [Troubleshooting](#troubleshooting) section
2. Review error messages and logs
3. Verify GPU memory usage
4. Check dataset integrity

Good luck with your meme captioning model! 🚀😂
