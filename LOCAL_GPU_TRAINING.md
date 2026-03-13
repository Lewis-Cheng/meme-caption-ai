# Local GPU Training Guide - RTX 4060 8GB

## ✅ Can You Train Locally? Probably YES!

Your RTX 4060 8GB **should be able to train** Qwen2-VL-7B with aggressive memory optimization.

---

## 🎯 Comparison: Local vs HuggingFace Spaces

| Factor | Local (RTX 4060 8GB) | HF Spaces (A10G 24GB) |
|--------|---------------------|----------------------|
| **Total training time** | **6-8 hours** ✅ | 25-30 days |
| **Daily effort** | **One session** ✅ | 5 min/day for 30 days |
| **Convenience** | **Set it and forget it** ✅ | Daily management |
| **Debugging** | **Easy** ✅ | Harder (remote) |
| **Risk** | Possible OOM | Guaranteed to work |
| **Cost** | **Free (your GPU)** ✅ | Free (but time-limited) |

### 💡 Recommendation: **Try local training first!**

---

## 🚀 Quick Start (Local Training)

### Step 1: Test Memory Fit

```bash
# Test if model loads
python -c "
import torch
from transformers import Qwen2VLForConditionalGeneration
model = Qwen2VLForConditionalGeneration.from_pretrained(
    'Qwen/Qwen2-VL-7B-Instruct',
    load_in_4bit=True,
    device_map='auto'
)
print('✅ Model loaded! Memory:', torch.cuda.memory_allocated()/1024**3, 'GB')
"
```

**Expected**: ~4-5 GB used (leaves 3-4 GB for training)

### Step 2: Start Training

```bash
# Use optimized local training script
python scripts/train_local_8gb.py
```

### Step 3: Monitor Training

```bash
# In another terminal
tensorboard --logdir outputs/logs
```

Open browser: http://localhost:6006

---

## 🔧 Memory Optimizations Applied

The optimized config (`training_config_local_8gb.yaml`) includes:

1. **4-bit Quantization** - Model uses ~4GB instead of ~15GB
2. **LoRA** - Only train 1-3% of parameters
3. **Gradient Checkpointing** - Trades compute for memory
4. **Batch Size = 1** - Minimum memory per step
5. **8-bit Optimizer** - `paged_adamw_8bit` uses less memory
6. **Eval Batch = 1** - Reduced from 2
7. **No DataLoader workers** - Avoid multiprocessing overhead
8. **Aggressive garbage collection** - Clear cache every 10 steps

---

## ⚠️ If You Get OOM (Out of Memory)

### Quick Fixes

**1. Reduce Gradient Accumulation**
Edit `configs/training_config_local_8gb.yaml`:
```yaml
gradient_accumulation_steps: 4  # Reduce from 8
```

**2. Skip Evaluation During Training**
```yaml
eval_steps: 1000000  # Effectively disable
```

**3. Train on Smaller Dataset First**
```yaml
max_samples: 500  # Test with 500 samples first
```

**4. Use FP16 Instead of BF16** (if RTX 4060 doesn't support BF16)
```yaml
fp16: true
bf16: false
```

### If Nothing Works

Fall back to HuggingFace Spaces:
```bash
# Follow the HF Spaces deployment guide
.\prepare_hf_space.ps1
```

---

## 📊 Expected Training Time

### RTX 4060 8GB Performance

| Dataset | Steps | Time per Step | Total Time |
|---------|-------|---------------|------------|
| Original (1.5k) | ~800 | 25-35s | **6-8 hours** |
| Augmented (3k) | ~1200 | 25-35s | **8-10 hours** |

**You can complete in ONE SESSION** instead of 30 days! 🎉

### Progress Tracking

- **Every 10 steps**: Log update
- **Every 100 steps**: Checkpoint saved + evaluation
- **Total**: ~8-12 checkpoints over full training

---

## 🎯 Training Strategy

### Recommended Approach

**Phase 1: Test Run (30 minutes)**
```bash
# Test on 100 samples
python scripts/train_local_8gb.py
# Edit config first: max_samples: 100
```

If this works, you're good to go!

**Phase 2: Full Training (6-8 hours)**
```bash
# Remove max_samples limit
python scripts/train_local_8gb.py
```

**Phase 3: Evaluation (30 minutes)**
```bash
python scripts/evaluate_model.py \
    --model_path outputs/qwen2vl_meme_sft/checkpoint-best \
    --split test
```

---

## 💻 System Requirements

### Minimum
- RTX 4060 8GB (or equivalent)
- 16GB System RAM
- 50GB free disk space
- Windows 10/11 or Linux

### Recommended
- RTX 4060 8GB or better
- 32GB System RAM
- SSD with 100GB free space
- Latest NVIDIA drivers

---

## 🔍 Monitoring During Training

### What to Watch

**GPU Utilization** (should be 80-100%):
```bash
nvidia-smi -l 1
```

**Memory Usage** (should be 6-7.5 GB):
```bash
watch -n 1 nvidia-smi
```

**Training Progress** (TensorBoard):
```bash
tensorboard --logdir outputs/logs
```

### Healthy Training Signs

✅ GPU utilization: 80-100%  
✅ Memory usage: 6-7.5 GB (stable)  
✅ Loss decreasing: 3.0 → 0.5 over time  
✅ No crashes after 100 steps  
✅ Checkpoints saving successfully  

### Warning Signs

⚠️ GPU utilization < 50% (CPU bottleneck)  
⚠️ Memory usage fluctuating wildly  
⚠️ Loss = NaN  
⚠️ Frequent OOM errors  
⚠️ System freezing  

---

## 🎬 Complete Training Workflow

### Before Training (15 minutes)

1. **Verify GPU**:
   ```bash
   nvidia-smi
   ```

2. **Check disk space**:
   ```bash
   # Need ~30GB for checkpoints
   dir D:\meme_caption_ai\outputs
   ```

3. **Close other GPU apps** (browsers, games, etc.)

4. **Start TensorBoard**:
   ```bash
   tensorboard --logdir outputs/logs
   ```

### During Training (6-8 hours)

1. **Monitor first 30 minutes** closely
2. **Check TensorBoard** after 100 steps
3. **Let it run** uninterrupted
4. **Don't put PC to sleep!**

### After Training (30 minutes)

1. **Evaluate model**:
   ```bash
   python scripts/evaluate_model.py --model_path outputs/qwen2vl_meme_sft/checkpoint-best
   ```

2. **Review TensorBoard logs**

3. **Test with sample images**

---

## 🆚 Decision Matrix

### Choose LOCAL Training If:
- ✅ You have 6-8 hours available
- ✅ Can keep PC running uninterrupted
- ✅ Want results TODAY
- ✅ RTX 4060 passes memory test
- ✅ Prefer one-and-done approach

### Choose HF SPACES If:
- ✅ Can't keep PC running for 8 hours
- ✅ Local training fails with OOM
- ✅ Don't mind 30-day timeline
- ✅ Want guaranteed success
- ✅ Prefer daily 25-min sessions

---

## 💡 Pro Tips

1. **Test first**: Run with 100 samples to verify it works
2. **Monitor closely**: Watch first 30 min for OOM
3. **Save power settings**: Prevent sleep/hibernation
4. **Close other apps**: Free up GPU memory
5. **Use original dataset first**: Test with 1.5k before 3k
6. **Keep backup plan**: HF Spaces as fallback

---

## 🎉 Bottom Line

**Your RTX 4060 8GB can almost certainly handle this training!**

**Advantages**:
- ✅ **6-8 hours** instead of 30 days
- ✅ One session instead of daily management
- ✅ Easier debugging and monitoring
- ✅ Immediate results

**Try local first**, fall back to HF Spaces only if needed.

---

## 🚀 Next Steps

1. **Run memory test** (see Step 1 above)
2. **If test passes**: `python scripts/train_local_8gb.py`
3. **If test fails**: Use HF Spaces setup
4. **Monitor training** with TensorBoard
5. **Celebrate** when done! 🎉

**Ready to start? Run:**
```bash
python scripts/train_local_8gb.py
```
