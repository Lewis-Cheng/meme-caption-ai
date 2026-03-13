# Quick Reference - Meme Caption Fine-Tuning

## 📋 Project Status
- ✅ Model downloaded (Qwen2-VL-7B-Instruct)
- ✅ Data preprocessed (1,489 samples, template-aware splits)
- ✅ Training pipeline implemented (QLoRA + early stopping)
- ✅ Evaluation scripts ready (CLIP, BLEU, diversity metrics)
- ⏭️ **Ready to train!**

---

## 🚀 Three Execution Paths

### Path 1: Fast Track (4-6 hours)
```bash
# Train directly on original 1,489 samples
python scripts/train_sft.py
```

### Path 2: Recommended (9-12 hours)
```bash
# Augment to ~3k samples, then train
python scripts/augment_data.py
python scripts/train_sft.py --use_augmented
```

### Path 3: Full Research (11-15 hours)
```bash
# Baseline + augment + train + eval
python scripts/evaluate_baseline.py
python scripts/augment_data.py
python scripts/train_sft.py --use_augmented
python scripts/evaluate_model.py --model_path outputs/qwen2vl_meme_sft/checkpoint-best
```

---

## 📊 Key Commands

| Task | Command | Time (A10G) |
|------|---------|-------------|
| Zero-shot baseline | `python scripts/evaluate_baseline.py` | 30-45 min |
| Data augmentation | `python scripts/augment_data.py` | 2-3 hours |
| Training | `python scripts/train_sft.py` | 6-8 hours |
| Evaluation | `python scripts/evaluate_model.py --model_path <path>` | 15-30 min |
| Monitor training | `tensorboard --logdir outputs/logs` | Real-time |

---

## 🎯 Training Configuration

- **Model**: Qwen2-VL-7B-Instruct + QLoRA (r=16, α=32)
- **Epochs**: 4 (reduced for 1.5k samples)
- **Batch**: 1 × 8 accumulation = 8 effective
- **LR**: 2e-4 with 5% warmup, cosine decay
- **Early stopping**: Patience=5, threshold=0.0005
- **Output**: `outputs/qwen2vl_meme_sft/checkpoint-best/`

---

## 📈 Expected Results

| Metric | Zero-Shot | After Training | Target |
|--------|-----------|----------------|--------|
| CLIP Similarity | 0.22-0.27 | 0.28-0.35 | +20-30% |
| BLEU | N/A | 0.15-0.25 | > 0.15 |
| Distinct-2 | 0.6-0.7 | 0.7-0.8 | > 0.7 |
| Style | Generic | Meme-like | Qualitative |

---

## ⚠️ Important Notes

### GPU Requirements
- **Training**: Requires 16-24GB VRAM (use HF Spaces A10G)
- **Inference**: OK on RTX 4060 8GB

### File Locations
- **Data**: `Data/processed/meme_captions/` (original)
- **Augmented**: `Data/processed/meme_captions_augmented/` (after augmentation)
- **Checkpoints**: `outputs/qwen2vl_meme_sft/`
- **Logs**: `outputs/logs/`

### Resume Training
```bash
python scripts/train_sft.py --resume_from outputs/qwen2vl_meme_sft/checkpoint-step_500
```

---

## 🔧 Quick Fixes

### OOM Error
Edit `configs/training_config.yaml`:
```yaml
per_device_train_batch_size: 1
gradient_accumulation_steps: 4  # Reduce from 8
```

### Not Learning
- Check: `tensorboard --logdir outputs/logs`
- Verify: Train loss decreasing
- Try: Increase LR to 3e-4

### Too Repetitive
During evaluation, increase temperature:
```bash
# Edit scripts/evaluate_model.py, line ~80
temperature=0.9  # or 1.0
```

---

## 📚 Documentation

- **Full guide**: [TRAINING_GUIDE.md](TRAINING_GUIDE.md)
- **Implementation details**: [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md)
- **HF Spaces setup**: [HUGGINGFACE_SPACES_GUIDE.md](HUGGINGFACE_SPACES_GUIDE.md)

---

## 🎬 Next Action

**Recommended**: Start with Path 2 (augmentation + training)

```bash
# Step 1: Augment data (run this first, ~2-3 hours)
python scripts/augment_data.py

# Step 2: Train on augmented data (~6-8 hours on HF Spaces A10G)
python scripts/train_sft.py --use_augmented
```

**Monitor progress**:
```bash
tensorboard --logdir outputs/logs
```

**After training**:
```bash
python scripts/evaluate_model.py \
    --model_path outputs/qwen2vl_meme_sft/checkpoint-best \
    --split test \
    --max_samples 200
```

---

## 🏁 Success Checklist

After training, verify:
- ✅ CLIP similarity improved by 20%+
- ✅ Captions are 5-15 words (punchy)
- ✅ Distinct-2 > 0.7 (diverse)
- ✅ Self-BLEU < 0.6 (not repetitive)
- ✅ Qualitatively "meme-like"

---

**Ready to train! 🚀** See [TRAINING_GUIDE.md](TRAINING_GUIDE.md) for details.
