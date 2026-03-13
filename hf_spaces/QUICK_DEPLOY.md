# HuggingFace Spaces Deployment - Quick Start

## ✅ Everything is Ready!

All files for HuggingFace Spaces deployment have been created in the `hf_spaces/` directory.

---

## 📦 What's Included

### Core Files
- **app.py** - Gradio training interface with 25-min session support
- **requirements.txt** - All dependencies for HF Spaces
- **README.md** - Space documentation (will appear on HF)

### Documentation
- **DEPLOYMENT_GUIDE.md** - Complete step-by-step deployment instructions
- **start_tensorboard.sh** - TensorBoard startup script

### Updated Configuration
- **configs/training_config.yaml** - Optimized for 25-min sessions:
  - Checkpointing every 20 steps (critical!)
  - Logging every 5 steps
  - Evaluation every 50 steps
  - Keep 10 checkpoints

---

## 🚀 Quick Deployment Steps

### 1. Create HuggingFace Space

1. Go to https://huggingface.co/spaces
2. Click "Create new Space"
3. Select:
   - **SDK**: Gradio
   - **Hardware**: GPU A10G (24GB)
   - **Persistent Storage**: ✅ Enable

### 2. Upload Files

```bash
# Clone your new Space
git clone https://huggingface.co/spaces/YOUR_USERNAME/SPACE_NAME
cd SPACE_NAME

# Copy all files from hf_spaces directory
cp -r D:/meme_caption_ai/hf_spaces/* .

# Copy source code and configs
cp -r D:/meme_caption_ai/src .
cp -r D:/meme_caption_ai/configs .

# Copy preprocessed dataset
mkdir -p Data/processed
cp -r D:/meme_caption_ai/Data/processed/meme_captions Data/processed/

# Initialize Git LFS for large files
git lfs install
git lfs track "outputs/**/*.bin"
git lfs track "outputs/**/*.safetensors"
git lfs track "Data/**/*.arrow"

# Commit and push
git add .
git commit -m "Initial deployment with 25-min training support"
git push
```

### 3. Start Training

1. Wait for Space to build (~5-10 minutes)
2. Open your Space in browser
3. Configure:
   - ✅ "Resume from latest checkpoint"
   - ✅ "Use augmented dataset" (if you uploaded it)
   - ⚙️ Set time limit: 20 minutes
4. Click "🚀 Start Training Session"
5. Monitor progress in real-time

### 4. Daily Training Routine

**Each Day** (takes ~25 minutes):
1. Open your Space
2. Check "Resume from latest checkpoint" is enabled
3. Click "🚀 Start Training Session"
4. Wait 20-25 minutes
5. Verify checkpoint was saved

**Repeat for 25-30 days** until training completes!

---

## 📊 Training Progress Expectations

| Week | Days | Steps | Loss | Status |
|------|------|-------|------|--------|
| 1 | 1-7 | 0→350 | 3.0→1.5 | Learning basics |
| 2 | 8-14 | 350→700 | 1.5→1.0 | Refinement |
| 3 | 15-21 | 700→1050 | 1.0→0.7 | Convergence |
| 4 | 22-28 | 1050→1200 | 0.7→0.5 | Final tuning |

**Total Time**: ~25-30 days (one 25-min session per day)

---

## 🎯 Key Features

### Automatic Checkpointing
- Saves **every 20 steps** (critical for short sessions!)
- Keeps last 10 checkpoints
- Best model auto-saved when eval loss improves
- Time-limit checkpoint saved if session runs out of time

### Resume Capability
- Automatically finds latest checkpoint
- Resumes training from exact step
- Preserves optimizer state
- Continues learning rate schedule

### TensorBoard Monitoring
- Real-time training metrics
- Loss curves
- Learning rate schedule
- Custom metrics

### Gradio Interface
- User-friendly web interface
- Real-time status updates
- Training log display
- Checkpoint management
- One-click training start

---

## ⚠️ Important Notes

### GPU Time Limit
- HuggingFace provides **25 minutes/day** of GPU time
- Set training to **20 minutes** (5 min buffer for saving)
- Time limit **resets daily** (check your timezone)

### Checkpoints Are Critical
- Training saves every 20 steps
- Without checkpoints, you lose progress
- Enable **persistent storage** in Space settings
- Verify checkpoints appear after each session

### Expected Training Time
- **Minimum**: 25 days (if sessions run full 20 min)
- **Realistic**: 30-35 days (accounting for variation)
- **Per session**: ~40-100 steps depending on dataset size

### Dataset Preparation
- Upload **preprocessed** data only (not raw images)
- Use augmented dataset for better results
- Expect upload time: 10-30 minutes for ~2GB dataset

---

## 🔧 Troubleshooting

### Build Fails
- Check `requirements.txt` for typos
- Reduce dependencies if needed
- Check Space logs for error messages

### OOM (Out of Memory)
- Reduce `per_device_train_batch_size` to 1
- Lower `gradient_accumulation_steps` to 4
- Enable double quantization in model config

### Checkpoint Not Loading
- Verify persistent storage is enabled
- Check checkpoint exists: Click "📁 List Checkpoints"
- Review training log for errors

### Training Too Slow
- Reduce `eval_steps` from 50 to 100
- Use smaller dataset for testing
- Verify GPU is actually being used

---

## 📖 Full Documentation

For complete details, see:
- **DEPLOYMENT_GUIDE.md** - Complete deployment walkthrough
- **README.md** - Space documentation (shown on HuggingFace)
- **Training logs** - In the interface after starting training

---

## 🎬 Ready to Deploy!

**Next Steps**:
1. Create your HuggingFace Space
2. Upload files following steps above
3. Start your first training session
4. Check back daily to continue training

**Estimated completion**: 25-30 days of daily 25-minute sessions

**Final result**: Fine-tuned Qwen2-VL model for creative meme captioning!

---

## 💡 Pro Tips

1. **Set a daily reminder** to run your training session
2. **Monitor early sessions closely** to catch any issues
3. **Download important checkpoints** locally as backup
4. **Use TensorBoard** to visualize progress
5. **Test model mid-training** by adding inference tab
6. **Be patient** - multi-day training is normal with time limits!

Good luck with your training! 🚀😂
