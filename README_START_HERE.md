# 🎉 Meme Caption AI - Ready to Start!

## ✅ Setup Complete - Your Personalized Configuration

I've configured everything for your specific setup:
- **GPU**: RTX 4060 8GB (local, inference only) + HuggingFace Spaces (training)
- **Approach**: Minimal path (4-6 weeks, SFT baseline)
- **Filtering**: Keep all data (research mode)
- **Tracking**: TensorBoard

---

## 📂 Project Structure Created

```
meme_caption_ai/
├── configs/                          ✅ Configuration files
│   ├── model_config.yaml            # Qwen2-VL-7B + QLoRA settings
│   ├── training_config.yaml         # SFT training params (optimized for 16-24GB GPU)
│   ├── data_config.yaml             # Preprocessing settings (minimal filtering)
│   └── evaluation_config.yaml       # Metrics & evaluation
│
├── Data/                             ✅ Datasets
│   ├── raw_dataset/                 # Original HF data (1,592 samples)
│   ├── processed/                   # Will contain cleaned data
│   └── splits/                      # Train/val/test splits
│
├── src/                              ✅ Source code
│   ├── data/
│   │   ├── __init__.py
│   │   └── preprocessing.py         # Data cleaning & clustering pipeline
│   ├── models/
│   │   └── __init__.py
│   ├── training/
│   │   └── __init__.py
│   ├── evaluation/
│   │   └── __init__.py
│   └── utils/
│       └── __init__.py
│
├── scripts/                          ✅ Executable scripts
│   └── preprocess_data.py           # Run this first!
│
├── outputs/                          # Training outputs (checkpoints, logs)
├── notebooks/                        # Jupyter notebooks for analysis
│
├── requirements.txt                  ✅ All dependencies
├── HUGGINGFACE_SPACES_GUIDE.md      ✅ How to train on HF Spaces (FREE GPU)
├── TODO_IMPLEMENTATION.md            ✅ Full 145-task checklist
├── PROJECT_SUMMARY.md                ✅ Quick reference
├── MISSION_REPORT.md                 ✅ Complete mission summary
├── meme-caption-roadmap.md           # Research architecture
└── Experiment design.md              # Experimental protocol
```

---

## 🚀 Quick Start Guide

### Step 1: Install Dependencies (Local - for preprocessing)

```powershell
# Activate your virtual environment (already done)
# D:/meme_caption_ai/.venv/Scripts/Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

**Estimated time**: 5-10 minutes

---

### Step 2: Preprocess Data (Local - CPU is fine)

```powershell
python scripts/preprocess_data.py
```

**What this does**:
1. Loads raw dataset (1,592 memes)
2. Cleans text & images (minimal filtering - keeps all per your request)
3. Computes CLIP embeddings for template clustering
4. Creates train/val/test splits (template-aware to prevent leakage)
5. Saves processed data to `Data/processed/`

**Estimated time**: 15-30 minutes (depending on CPU)

---

### Step 3: Set Up HuggingFace Spaces for Training

⚠️ **CRITICAL**: Your RTX 4060 8GB cannot train Qwen2-VL-7B!

**You MUST use HuggingFace Spaces (free GPU)**:

1. Read `HUGGINGFACE_SPACES_GUIDE.md` (comprehensive guide)
2. Create a HuggingFace Space with A10G GPU (24GB, free)
3. Upload your code and processed data
4. Run training on the cloud GPU

**Estimated time**: 
- Setup: 30 minutes
- Training: 6-10 hours (automated, just wait)

---

### Step 4: Download Trained Model & Run Inference Locally

After training on HF Spaces:

1. Download the trained model
2. Quantize to INT8 (will fit in your 8GB)
3. Run inference locally:

```python
from transformers import Qwen2VLForConditionalGeneration, AutoTokenizer
from qwen_vl_utils import process_vision_info

# Load quantized model (fits in 8GB)
model = Qwen2VLForConditionalGeneration.from_pretrained(
    "your-username/qwen2vl-meme-captioner",
    load_in_8bit=True,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("your-username/qwen2vl-meme-captioner")

# Generate caption
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": "path/to/meme.jpg"},
            {"type": "text", "text": "Write a creative meme caption for this image."},
        ],
    }
]

text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
image_inputs, video_inputs = process_vision_info(messages)
inputs = tokenizer(text, return_tensors="pt").to("cuda:0")

output = model.generate(
    **inputs,
    max_new_tokens=77,
    temperature=0.9,
    top_p=0.9
)

caption = tokenizer.decode(output[0], skip_special_tokens=True)
print(f"Generated caption: {caption}")
```

---

## 📊 What Each Config File Does

### `configs/model_config.yaml`
- **Model**: Qwen2-VL-7B-Instruct
- **Quantization**: 4-bit (QLoRA) to fit in 16-24GB GPU
- **LoRA**: r=16, α=32 (efficient fine-tuning)
- **Generation**: temperature=0.9, top_p=0.9 (creative outputs)

### `configs/training_config.yaml`
- **Batch size**: 1 (small for memory)
- **Grad accumulation**: 8 (effective batch size = 8)
- **Epochs**: 5
- **Learning rate**: 2e-4 (higher for LoRA)
- **Optimizer**: paged_adamw_8bit (memory-efficient)
- **Tracking**: TensorBoard (your preference)
- **Checkpointing**: Every 100 steps, keep best 3

### `configs/data_config.yaml`
- **Filtering**: MINIMAL (keeps all data per your request)
- **Clustering**: K-Means with CLIP embeddings (K=30)
- **Splitting**: 70/15/15 train/val/test (template-aware)
- **Image size**: Max 1280px (Qwen2-VL can handle variable sizes)

### `configs/evaluation_config.yaml`
- **Metrics**: CLIP similarity, BLEU, ROUGE, METEOR, Self-BLEU, Distinct-n, Perplexity
- **Decoding sweep**: Tests different temperature/top_p combinations
- **Output**: Saves results to CSV + generated captions

---

## ⚠️ Important Notes

### Why You Need HuggingFace Spaces

| Task | RTX 4060 8GB | HF Spaces A10G 24GB |
|------|--------------|---------------------|
| Data preprocessing | ✅ Can do | ✅ Can do |
| Training Qwen2-VL-7B | ❌ **IMPOSSIBLE** | ✅ **REQUIRED** |
| Inference (INT8) | ✅ Can do | ✅ Can do |

**Math**:
- Qwen2-VL-7B in 4-bit: ~4-5GB (model) + 8-12GB (activations/gradients) = **12-17GB minimum**
- Your RTX 4060: Only 8GB VRAM
- **Solution**: Train on HF Spaces (free A10G 24GB), then download for local inference

---

## 🎯 Expected Results (After Training)

**Baseline Performance** (Minimal Path - SFT Only):
- **CLIP Similarity**: 0.28-0.32 (good image-text alignment)
- **Self-BLEU**: 0.3-0.4 (diverse outputs)
- **Distinct-2**: 0.6-0.7 (good vocabulary diversity)
- **Human Evaluation**: Better than literal descriptions, creative captions

**Sample Outputs** (what to expect):
```
Input: [Drake meme template]
Baseline (zero-shot): "A man looking away from something and then looking at something else"
Your model (after SFT): "When someone suggests a reasonable plan vs when they suggest chaos"

Input: [Distracted boyfriend meme]
Baseline: "A man looking at another woman while his girlfriend looks at him"
Your model: "Me ignoring my responsibilities to start a new random project"
```

---

## 🔧 Troubleshooting

### "I tried to train locally and got OOM"
→ **This is expected!** Your 8GB GPU cannot train Qwen2-VL-7B. Use HuggingFace Spaces.

### "HuggingFace Spaces is too slow"
→ A10G takes 6-10 hours for 5 epochs. You can:
- Reduce epochs to 3 (faster but lower quality)
- Use smaller image size (max_pixels: 896 instead of 1280)
- This is already optimized; can't go much faster

### "I want to use Google Colab instead"
→ See `HUGGINGFACE_SPACES_GUIDE.md` section "Option 2: Google Colab"
- Free T4 GPU (15GB)
- Sessions timeout after 12 hours (need to checkpoint frequently)

### "Preprocessing is slow"
→ CLIP embedding computation is CPU-intensive. To speed up:
```yaml
# In configs/data_config.yaml
clustering:
  enabled: false  # Skip clustering for quick test
```
Then use random split instead of template-aware split.

### "I want to filter NSFW content after all"
→ Edit `configs/data_config.yaml`:
```yaml
content_filtering:
  nsfw_filter: true
  toxicity_filter: true
```
Then re-run preprocessing.

---

## 📈 Timeline Estimate

| Phase | Task | Local RTX 4060 | HF Spaces | Total |
|-------|------|----------------|-----------|-------|
| 1 | Install dependencies | 10 min | - | 10 min |
| 2 | Preprocess data | 20-30 min | - | 30 min |
| 3 | Set up HF Space | - | 30 min | 30 min |
| 4 | Train (5 epochs) | ❌ | 6-10 hrs | 10 hrs |
| 5 | Evaluate | 1 hr | 1 hr | 1 hr |
| 6 | Local inference setup | 30 min | - | 30 min |
| **Total** | | | | **12-13 hours** |

**Actual work time**: 2-3 hours (most is waiting for training)

---

## 🎓 Next Steps After Baseline

Once you have a working SFT baseline, you can:

1. **Experiment with generation parameters** (temperature, top_p)
   - Run `scripts/decoding_sweep.py` (will be created)

2. **Add style conditioning** (Exp-2B from experiment design)
   - Add `<sarcastic>`, `<absurd>`, `<wholesome>` tokens
   - Control output style at inference

3. **Try RL fine-tuning** (Advanced - Exp-4)
   - Implement reward model
   - Run PPO or DPO training
   - Expected +10-20% quality improvement

4. **Deploy as API/demo**
   - Create Gradio interface
   - Deploy on HuggingFace Spaces for public access

---

## 📚 Key Files to Read

1. **START HERE**: `README_START_HERE.md` (this file)
2. **For training**: `HUGGINGFACE_SPACES_GUIDE.md`
3. **Full roadmap**: `TODO_IMPLEMENTATION.md` (145 tasks)
4. **Research background**: `meme-caption-roadmap.md`
5. **Experiments**: `Experiment design.md`

---

## 🆘 Getting Help

If you encounter issues:

1. **Check logs**: Training logs are in `outputs/logs/`
2. **TensorBoard**: `tensorboard --logdir outputs/logs`
3. **GPU memory**: Run `nvidia-smi` to check VRAM usage
4. **Config errors**: Validate YAML syntax
5. **Ask me**: I'm here to help debug!

---

## ✅ Pre-Flight Checklist

Before starting training:

- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] Data preprocessed (`python scripts/preprocess_data.py`)
- [ ] Processed data exists in `Data/processed/meme_captions/`
- [ ] HuggingFace account created
- [ ] HuggingFace Space created with A10G GPU
- [ ] Code uploaded to HF Space
- [ ] Ready to start training! 🚀

---

**You're all set! Start with `python scripts/preprocess_data.py` and follow the guide.** 🎉

Questions? Just ask!
