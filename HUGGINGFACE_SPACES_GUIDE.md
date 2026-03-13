# HuggingFace Spaces Training Setup Guide
## Training Qwen2-VL-7B on HuggingFace Spaces (Free GPU)

Your RTX 4060 8GB is insufficient for training. Use HuggingFace Spaces instead!

---

## Option 1: HuggingFace Spaces (Recommended - FREE)

### Step 1: Create a Space

1. Go to https://huggingface.co/spaces
2. Click "Create new Space"
3. Settings:
   - **Name**: `meme-caption-trainer` (or any name)
   - **License**: Apache 2.0
   - **SDK**: Gradio
   - **Hardware**: **A10G Small (24GB)** or **T4 Medium (16GB)** [FREE with Community subscription]
   - **Visibility**: Private (to protect your training data)

### Step 2: Upload Your Code

You can either:

**Option A: Upload via Web UI**
1. Click "Files" tab in your Space
2. Upload the entire `meme_caption_ai` directory (zip it first)

**Option B: Use Git (Better)**
```bash
# Initialize git in your project
cd D:\meme_caption_ai
git init
git add .
git commit -m "Initial commit"

# Add HF Space as remote
git remote add space https://huggingface.co/spaces/YOUR_USERNAME/meme-caption-trainer
git push --force space main
```

### Step 3: Create `app.py` for Spaces

The Space needs an `app.py` file. Create it in your project root:

```python
# app.py
import os
import gradio as gr
import subprocess

def run_preprocessing():
    """Run data preprocessing"""
    result = subprocess.run(
        ["python", "scripts/preprocess_data.py"],
        capture_output=True,
        text=True
    )
    return result.stdout + result.stderr

def run_training():
    """Run SFT training"""
    result = subprocess.run(
        ["python", "scripts/train_sft.py"],
        capture_output=True,
        text=True
    )
    return result.stdout + result.stderr

def check_gpu():
    """Check available GPU"""
    result = subprocess.run(
        ["nvidia-smi"],
        capture_output=True,
        text=True
    )
    return result.stdout

# Create Gradio interface
with gr.Blocks() as demo:
    gr.Markdown("# Meme Caption AI Training Dashboard")
    gr.Markdown("Train Qwen2-VL-7B for meme caption generation")
    
    with gr.Tab("GPU Info"):
        gpu_output = gr.Textbox(label="GPU Status", lines=15)
        gpu_btn = gr.Button("Check GPU")
        gpu_btn.click(check_gpu, outputs=gpu_output)
    
    with gr.Tab("1. Preprocess Data"):
        gr.Markdown("Run data preprocessing pipeline (clean, cluster, split)")
        preprocess_output = gr.Textbox(label="Preprocessing Output", lines=20)
        preprocess_btn = gr.Button("Run Preprocessing")
        preprocess_btn.click(run_preprocessing, outputs=preprocess_output)
    
    with gr.Tab("2. Train Model"):
        gr.Markdown("Start SFT training (this will take several hours)")
        train_output = gr.Textbox(label="Training Output", lines=20)
        train_btn = gr.Button("Start Training")
        train_btn.click(run_training, outputs=train_output)
    
    with gr.Tab("TensorBoard"):
        gr.Markdown("Open TensorBoard at: http://localhost:6006")
        gr.Markdown("(You'll need to tunnel this from the Space)")

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
```

### Step 4: Install Dependencies on Space

Create `requirements.txt` in project root (or update existing):
```
torch>=2.1.0
transformers>=4.40.0
accelerate>=0.28.0
peft>=0.10.0
bitsandbytes>=0.42.0
datasets>=2.18.0
Pillow>=10.2.0
open-clip-torch>=2.24.0
scikit-learn>=1.4.0
pyyaml>=6.0
tqdm>=4.66.0
tensorboard>=2.16.0
gradio>=4.19.0
```

### Step 5: Start Training

1. Open your Space URL: `https://huggingface.co/spaces/YOUR_USERNAME/meme-caption-trainer`
2. Go to "GPU Info" tab → Click "Check GPU" (should show A10G or T4)
3. Go to "1. Preprocess Data" → Click "Run Preprocessing" (takes ~10-15 min)
4. Go to "2. Train Model" → Click "Start Training" (takes 4-8 hours)

### Step 6: Monitor Training

**TensorBoard**:
```bash
# On the Space, run in background:
tensorboard --logdir=outputs/logs --port=6006
```

Then you can access TensorBoard at the Space's URL with port forwarding.

**Or check logs directly**: Space UI shows all stdout/stderr

### Step 7: Download Trained Model

After training completes:
```python
# In Space terminal or via app.py
from huggingface_hub import HfApi
api = HfApi()

# Upload trained model to your HF account
api.upload_folder(
    folder_path="outputs/qwen2vl_meme_sft/checkpoint-best",
    repo_id="YOUR_USERNAME/qwen2vl-meme-captioner",
    repo_type="model",
)
```

---

## Option 2: Google Colab (Alternative - FREE with limitations)

If HF Spaces doesn't work, use Google Colab with T4 GPU (15GB):

### Colab Notebook Setup:

```python
# 1. Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# 2. Clone your repo
!git clone https://github.com/YOUR_USERNAME/meme_caption_ai.git
%cd meme_caption_ai

# 3. Install dependencies
!pip install -q torch transformers accelerate peft bitsandbytes datasets Pillow open-clip-torch scikit-learn pyyaml tqdm tensorboard

# 4. Upload dataset to Drive first, then:
!cp -r /content/drive/MyDrive/meme_data/raw_dataset Data/

# 5. Run preprocessing
!python scripts/preprocess_data.py

# 6. Run training
!python scripts/train_sft.py

# 7. Save model to Drive
!cp -r outputs/qwen2vl_meme_sft /content/drive/MyDrive/meme_models/
```

**Limitations**:
- Sessions timeout after 12 hours
- T4 GPU (15GB) - smaller than A10G
- Need to checkpoint frequently

---

## Option 3: Local RTX 4060 (NOT RECOMMENDED - Insufficient VRAM)

Your RTX 4060 8GB **CANNOT** train Qwen2-VL-7B even with QLoRA.

**Only use local GPU for**:
- Testing preprocessing pipeline
- Running inference after model is trained
- Small experiments

---

## Recommended Workflow

1. **Preprocessing**: Run locally (CPU is fine)
   ```bash
   python scripts/preprocess_data.py
   ```

2. **Upload to HF Spaces**: Push processed data + code

3. **Training**: Run on HF Spaces A10G (24GB)
   - Takes ~6-8 hours for 5 epochs
   - Checkpoints saved every 100 steps

4. **Download Model**: Pull trained model from HF Spaces

5. **Inference**: Run locally with quantized model (INT8)
   ```python
   # Will fit in 8GB with INT8 quantization
   ```

---

## Training Time Estimates

| Hardware | Batch Size | Grad Accum | Effective BS | Time/Epoch | Total (5 epochs) |
|----------|------------|------------|--------------|------------|------------------|
| A10G 24GB | 1 | 8 | 8 | 1.5-2 hrs | 7.5-10 hrs |
| T4 16GB | 1 | 8 | 8 | 2-3 hrs | 10-15 hrs |
| RTX 4060 8GB | ❌ | ❌ | ❌ | ❌ | **NOT POSSIBLE** |

---

## Troubleshooting

**If OOM on A10G (24GB)**:
```yaml
# In configs/training_config.yaml
training:
  per_device_train_batch_size: 1  # Already minimal
  gradient_accumulation_steps: 16  # Increase this
  gradient_checkpointing: true  # Already enabled
  
model:
  quantization:
    load_in_4bit: true  # Keep 4-bit
  
  vision:
    max_pixels: 896  # Reduce from 1280
```

**If OOM on T4 (16GB)**:
```yaml
# Even more aggressive
training:
  per_device_train_batch_size: 1
  gradient_accumulation_steps: 32  # Very large grad accum
  
model:
  lora:
    r: 8  # Reduce LoRA rank from 16
    
  vision:
    max_pixels: 640  # Much smaller images
```

---

## Next Steps After Training

1. **Evaluate model**:
   ```bash
   python scripts/evaluate.py --checkpoint outputs/qwen2vl_meme_sft/checkpoint-best
   ```

2. **Run inference locally** (quantized to INT8):
   ```python
   from transformers import AutoModel, AutoTokenizer
   model = AutoModel.from_pretrained("YOUR_USERNAME/qwen2vl-meme-captioner", load_in_8bit=True)
   # Now fits in 8GB!
   ```

3. **Create Gradio demo** for testing

Good luck with training! 🚀
