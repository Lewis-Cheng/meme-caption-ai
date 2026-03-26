---
title: Meme Caption AI Training
emoji: 😂
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: "4.19.0"
app_file: app.py
pinned: false
license: apache-2.0
duplicated_from: null
models:
  - Qwen/Qwen2-VL-7B-Instruct
datasets:
  - dongOi071102/meme-image-no-text
short_description: Fine-tune Qwen2-VL for creative meme caption generation
startup_duration_timeout: 30m
---

# 🎓 Meme Caption AI - Training Interface

Fine-tune Qwen2-VL-7B for creative meme caption generation with **incremental training sessions**.

## ⚡ Features

- **⏱️ 25-minute session optimization**: Automatic checkpointing every 20 steps
- **🔄 Resume capability**: Continue training across multiple days
- **📊 TensorBoard integration**: Monitor training progress in real-time
- **💾 Persistent checkpoints**: Progress saved automatically
- **🎯 Efficient training**: QLoRA (4-bit) for memory efficiency

## 🚀 Usage

### 1. Configure Training

- **Resume from checkpoint**: Automatically finds and loads the latest checkpoint
- **Use augmented dataset**: Train on augmented data (~3x more samples)
- **Time limit**: Set training duration (default: 20 minutes)

### 2. Start Training

Click "🚀 Start Training Session" to begin. Training will:
- Load model and data
- Resume from checkpoint if available
- Train for specified time limit
- Auto-save checkpoint every 20 steps
- Stop gracefully when time limit reached

### 3. Monitor Progress

- **Status panel**: Shows current step, loss, and time remaining
- **Training log**: Real-time output from training process
- **Checkpoints**: List all saved checkpoints with metadata

### 4. TensorBoard (Optional)

If TensorBoard port is enabled in Space settings:
```bash
tensorboard --logdir outputs/logs --host 0.0.0.0 --port 6006
```

Access at: `http://your-space-url:6006`

## 📊 Training Strategy

### Multi-Day Training Schedule

With 25-minute daily GPU limit:

| Day | Steps | Cumulative | Status |
|-----|-------|------------|--------|
| 1-5 | ~50/day | ~250 | Initial learning |
| 6-10 | ~50/day | ~500 | Stabilizing |
| 11-20 | ~50/day | ~1000 | Fine-tuning |
| 21-25 | ~50/day | ~1250 | Polish & convergence |

**Total**: ~25-30 training sessions = 25-30 days

### Checkpointing Strategy

- **Every 20 steps**: Autosave checkpoint (`autosave_step_XXX`)
- **Best model**: Saved when eval loss improves (`checkpoint-best`)
- **Session end**: Saved at completion (`session_end`)
- **Time limit**: Saved when time expires (`time_limit_step_XXX`)

## 🎯 Expected Performance

After full training (~1200 steps):

- **CLIP Similarity**: 0.28-0.35 (+20-30% vs. zero-shot)
- **BLEU Score**: 0.15-0.25
- **Diversity (Distinct-2)**: 0.7-0.8
- **Style**: Punchy, meme-like captions (5-15 words)

## 📁 File Structure

```
Space/
├── app.py                    # Training interface
├── requirements.txt          # Dependencies
├── configs/                  # Configuration files
│   ├── model_config.yaml
│   ├── training_config.yaml
│   └── data_config.yaml
├── src/                      # Training code
│   └── training/
│       ├── qwen2vl_wrapper.py
│       └── sft_trainer.py
├── Data/                     # Datasets
│   └── processed/
│       └── meme_captions/
└── outputs/                  # Checkpoints & logs
    ├── qwen2vl_meme_sft/    # Model checkpoints
    └── logs/                 # TensorBoard logs
```

## ⚠️ Important Notes

1. **Persistent Storage**: Checkpoints are saved in Space's persistent storage
2. **Resume Training**: Always check "Resume from latest checkpoint" for multi-day training
3. **Time Management**: Training auto-stops at time limit with checkpoint saved
4. **Data Upload**: Upload preprocessed dataset to Space before training
5. **GPU Type**: Requires GPU-enabled Space (A10G 24GB recommended)

## 🔧 Configuration

### Model Settings (configs/model_config.yaml)

- **Base**: Qwen2-VL-7B-Instruct
- **Quantization**: 4-bit QLoRA
- **LoRA rank**: 16, alpha: 32
- **Target modules**: Attention + MLP layers

### Training Settings (configs/training_config.yaml)

- **Epochs**: 4 (spread across multiple sessions)
- **Batch size**: 1 with 8 gradient accumulation = 8 effective
- **Learning rate**: 2e-4 with cosine schedule
- **Checkpoint frequency**: Every 20 steps
- **Eval frequency**: Every 50 steps

## 📚 Resources

- **Model**: [Qwen/Qwen2-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct)
- **Dataset**: [dongOi071102/meme-image-no-text](https://huggingface.co/datasets/dongOi071102/meme-image-no-text)
- **Paper**: Qwen2-VL Technical Report

## 🤝 Support

For issues or questions:
1. Check training logs in the interface
2. Review checkpoint list for progress
3. Monitor TensorBoard for detailed metrics

---

**Note**: This Space is designed for incremental training over multiple days due to GPU time limits. Be patient and let the model train gradually!
