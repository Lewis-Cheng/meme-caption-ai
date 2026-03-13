# HuggingFace Spaces Deployment Guide
## 25-Minute Daily GPU Training Setup

This guide walks you through deploying your meme caption training to HuggingFace Spaces with optimizations for the 25-minute daily GPU limit.

---

## 📋 Prerequisites

1. **HuggingFace Account** with GPU-enabled Space access
2. **Preprocessed Dataset**: `Data/processed/meme_captions/` ready
3. **HuggingFace Token**: With write access
4. **Git LFS**: For large file uploads

---

## 🚀 Step-by-Step Deployment

### Step 1: Create HuggingFace Space

1. Go to https://huggingface.co/spaces
2. Click "Create new Space"
3. Configure:
   - **Name**: `meme-caption-training` (or your choice)
   - **License**: Apache 2.0
   - **SDK**: Gradio
   - **Hardware**: GPU (A10G 24GB recommended)
   - **Persistent Storage**: Enable (for checkpoints)

### Step 2: Clone Your Space Locally

```bash
git clone https://huggingface.co/spaces/YOUR_USERNAME/meme-caption-training
cd meme-caption-training
```

### Step 3: Copy Files to Space Directory

```bash
# From your project root (D:/meme_caption_ai)
cd D:/meme_caption_ai

# Copy Space files
cp -r hf_spaces/* ../meme-caption-training/

# Copy source code
cp -r src ../meme-caption-training/
cp -r configs ../meme-caption-training/

# Copy your preprocessed dataset
cp -r Data/processed/meme_captions ../meme-caption-training/Data/processed/
```

### Step 4: Set Up Git LFS for Large Files

```bash
cd ../meme-caption-training

# Initialize Git LFS
git lfs install

# Track checkpoint files
git lfs track "outputs/**/*.bin"
git lfs track "outputs/**/*.safetensors"
git lfs track "*.pth"
git lfs track "*.pt"

# Track dataset files
git lfs track "Data/**/*.arrow"
git lfs track "Data/**/*.parquet"

# Commit LFS configuration
git add .gitattributes
git commit -m "Configure Git LFS for model files"
```

### Step 5: Upload Files to Space

```bash
# Add all files
git add .

# Commit
git commit -m "Initial deployment: Training app with 25-min session support"

# Push to HuggingFace
git push
```

**Note**: Large dataset uploads may take 10-30 minutes depending on size.

### Step 6: Configure Space Settings

1. Go to your Space on HuggingFace
2. Click "Settings" tab
3. Configure:

   **Hardware**:
   - Select: GPU A10G (24GB) - Upgrade if needed
   - Enable: Persistent storage

   **Secrets** (if needed):
   - Add: `HF_TOKEN` = your token (for model downloads)

   **Startup** (optional):
   - Timeout: 30 minutes (for model loading)

### Step 7: Verify Deployment

1. Wait for Space to build (~5-10 minutes)
2. Check build logs for errors
3. Once running, interface should load
4. Test: Click "📁 List Checkpoints" (should show empty initially)

---

## 🎮 Using the Training Interface

### First Training Session

1. **Configuration**:
   - ✅ Check: "Resume from latest checkpoint" (will start fresh first time)
   - ✅ Check: "Use augmented dataset" (if you uploaded it)
   - ⚙️ Set: Time limit to 20 minutes

2. **Start Training**:
   - Click: "🚀 Start Training Session"
   - Monitor: Training log shows progress
   - Wait: Training will auto-stop at 20 minutes

3. **Verify**:
   - Click: "📁 List Checkpoints"
   - Should see: `checkpoint-autosave_step_XX` files

### Subsequent Sessions (Days 2+)

1. **Resume**:
   - ✅ Keep: "Resume from latest checkpoint" checked
   - Click: "🚀 Start Training Session"
   - Training continues from where it left off

2. **Monitor Progress**:
   - Check: Global step number increases
   - Watch: Loss should generally trend downward
   - Note: Some fluctuation is normal

### Tracking Overall Progress

**Expected Steps Per Session**: ~40-100 steps (depends on dataset size)

**Total Steps Needed**: ~800-1200 steps (for 4 epochs on 1k samples)

**Days Required**: 
- With original dataset (1k): ~15-20 sessions
- With augmented (3k): ~25-30 sessions

---

## 📊 TensorBoard Monitoring

### Option 1: Local TensorBoard (Download Logs)

```bash
# Download logs from Space
scp -r your-space:/home/user/app/outputs/logs ./local_logs/

# Run TensorBoard locally
tensorboard --logdir local_logs
```

### Option 2: Space TensorBoard (Advanced)

If you enable port 6006 in Space settings:

```bash
# In Space terminal
bash start_tensorboard.sh
```

Access at: `http://your-space-url:6006`

**Note**: HF Spaces may restrict port forwarding. Check documentation.

---

## ⚠️ Important Considerations

### GPU Time Management

- **Daily Limit**: 25 minutes of GPU time
- **Buffer Time**: Set training to 20 min (5 min for saving)
- **Reset Time**: Check when your daily limit resets
- **Usage**: Monitor in HF Space settings

### Checkpoint Management

**Automatic Saves** (every 20 steps):
- `checkpoint-autosave_step_20`
- `checkpoint-autosave_step_40`
- `checkpoint-autosave_step_60`
- etc.

**Best Model** (when eval loss improves):
- `checkpoint-best`

**Keep**: Up to 10 checkpoints (configurable in `training_config.yaml`)

### Storage Limits

HF Spaces persistent storage has limits:
- **Free tier**: Limited space
- **Pro tier**: More space available

**Estimate**:
- Each checkpoint: ~500MB-1GB
- 10 checkpoints: ~5-10GB
- Logs: ~100-500MB

**Cleanup** (if needed):
```bash
# In Space terminal
cd outputs/qwen2vl_meme_sft
rm -rf checkpoint-autosave_step_20  # Remove old checkpoints
```

---

## 🔧 Troubleshooting

### Build Fails

**Issue**: Requirements installation timeout

**Solution**: 
- Remove heavy dependencies from `requirements.txt`
- Use pre-built Docker image (advanced)

### OOM Error During Training

**Issue**: Out of memory even with 24GB GPU

**Solution 1** - Reduce batch size:
```yaml
# configs/training_config.yaml
per_device_train_batch_size: 1
gradient_accumulation_steps: 4  # Reduce from 8
```

**Solution 2** - Enable more aggressive quantization:
```yaml
# configs/model_config.yaml
model:
  load_in_4bit: true
  bnb_4bit_use_double_quant: true  # Enable double quantization
```

### Training Doesn't Resume

**Issue**: Checkpoint not found

**Check**:
```bash
# In Space terminal
ls -la outputs/qwen2vl_meme_sft/
```

**Solution**: Ensure persistent storage is enabled in Space settings

### Time Limit Exceeded Warning

**Issue**: Training stops before completing any steps

**Cause**: Model loading taking too long

**Solution**: 
- Pre-download model to Space storage
- Increase startup timeout in Space settings

---

## 📈 Monitoring Training Progress

### Key Metrics to Watch

1. **Global Step**: Should increase each session
   - Day 1: 0 → 50
   - Day 2: 50 → 100
   - Day 3: 100 → 150
   - etc.

2. **Training Loss**: Should generally decrease
   - Initial: 2.0-3.0
   - After 500 steps: 1.0-1.5
   - After 1000 steps: 0.5-1.0

3. **Eval Loss**: Should decrease and stabilize
   - Watch for overfitting (eval increases while train decreases)

4. **Best Model**: Check when it gets updated
   - Indicates model is improving

### Signs of Success

✅ **Step count increases** consistently across sessions  
✅ **Loss decreases** over time (with some fluctuation)  
✅ **Checkpoints saved** regularly  
✅ **No errors** in training log  
✅ **Eval loss improving** periodically  

### Red Flags

🚨 **Steps not increasing**: Checkpoint not loading  
🚨 **Loss = NaN**: Numerical instability (lower LR)  
🚨 **OOM errors**: Reduce batch size  
🚨 **No checkpoints**: Saving not working (check storage)  
🚨 **Eval loss increasing**: Overfitting (may need early stopping)  

---

## 🎯 Expected Timeline

### Week 1 (Days 1-7)
- **Steps**: 0 → 350
- **Status**: Model learning basic patterns
- **Loss**: 3.0 → 1.5
- **Action**: Monitor for errors, verify checkpointing works

### Week 2 (Days 8-14)
- **Steps**: 350 → 700
- **Status**: Refinement phase
- **Loss**: 1.5 → 1.0
- **Action**: Check sample outputs (if you add inference tab)

### Week 3 (Days 15-21)
- **Steps**: 700 → 1050
- **Status**: Convergence
- **Loss**: 1.0 → 0.7
- **Action**: Monitor eval loss for overfitting

### Week 4 (Days 22-28)
- **Steps**: 1050 → 1200
- **Status**: Final tuning
- **Loss**: 0.7 → 0.5
- **Action**: Prepare for final evaluation

---

## 🏁 Final Steps

### After Training Complete

1. **Download Best Checkpoint**:
```bash
# Download from Space
git lfs pull
cp -r outputs/qwen2vl_meme_sft/checkpoint-best ./final_model/
```

2. **Run Evaluation**:
```bash
python scripts/evaluate_model.py \
    --model_path final_model/checkpoint-best \
    --split test
```

3. **Deploy Inference**:
- Create new Space for inference only
- Upload trained checkpoint
- Create Gradio demo for caption generation

---

## 💡 Tips for Success

1. **Be Patient**: 25-30 days is expected for full training
2. **Monitor Daily**: Check logs and checkpoints regularly
3. **Save Logs**: Download TensorBoard logs periodically
4. **Backup Checkpoints**: Download important checkpoints locally
5. **Test Early**: Add inference tab to test model mid-training
6. **Adjust If Needed**: Can modify config between sessions

---

## 📞 Support Resources

- **HuggingFace Spaces Docs**: https://huggingface.co/docs/hub/spaces
- **Gradio Docs**: https://gradio.app/docs
- **Qwen2-VL Docs**: https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct

---

## 🎉 Summary

You now have a complete setup for incremental training on HuggingFace Spaces!

**Key Features**:
- ✅ Automatic checkpointing every 20 steps
- ✅ Resume capability across sessions
- ✅ Time-limited training (20 min sessions)
- ✅ TensorBoard monitoring
- ✅ Progress tracking
- ✅ Multi-day training support

**Next**: Upload to your Space and start training! 🚀
