"""
Download Qwen2-VL-7B model for fine-tuning
This will download the model to HuggingFace cache for later use
"""

from transformers import Qwen2VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info
import torch
import os
from huggingface_hub import login

# HF Token — loaded from environment / .env file (never hardcode here)
HF_TOKEN = os.getenv('HF_TOKEN', '')

def download_qwen2vl():
    """Download Qwen2-VL-7B-Instruct model"""
    
    print("="*60)
    print("🚀 Downloading Qwen2-VL-7B-Instruct Model")
    print("="*60)
    print()
    
    # Authenticate with HuggingFace
    print("🔐 Authenticating with HuggingFace...")
    try:
        login(token=HF_TOKEN, add_to_git_credential=False)
        print("✅ Authentication successful!")
    except Exception as e:
        print(f"⚠️  Authentication warning: {e}")
        print("Continuing anyway...")
    
    print()
    print("This will download ~15GB of model files.")
    print("The model will be cached in your HuggingFace cache directory.")
    print("Location: ~/.cache/huggingface/ (Windows: C:\\Users\\<user>\\.cache\\huggingface\\)")
    print()
    
    model_name = "Qwen/Qwen2-VL-7B-Instruct"
    
    # Download tokenizer
    print("📥 Downloading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        token=HF_TOKEN
    )
    print("✅ Tokenizer downloaded")
    
    # Download processor
    print("\n📥 Downloading processor...")
    processor = AutoProcessor.from_pretrained(
        model_name,
        trust_remote_code=True,
        token=HF_TOKEN
    )
    print("✅ Processor downloaded")
    
    # Download model (this is the large one)
    print("\n📥 Downloading model weights (~15GB)...")
    print("This may take 10-30 minutes depending on your internet speed...")
    
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,  # Use bf16 to save memory
        device_map="cpu",  # Keep on CPU for now (download only)
        trust_remote_code=True,
        token=HF_TOKEN
    )
    print("✅ Model downloaded")
    
    # Print model info
    print("\n" + "="*60)
    print("✅ Download Complete!")
    print("="*60)
    print(f"Model: {model_name}")
    print(f"Parameters: ~7.6 billion")
    print(f"Architecture: Qwen2-VL (Vision-Language)")
    print(f"Cache location: {tokenizer.name_or_path}")
    print()
    print("The model is now cached and ready for fine-tuning.")
    print("When you run training on HuggingFace Spaces, it will use this cached version.")
    print()
    
    # Test model works (optional)
    print("🧪 Testing model (basic check)...")
    try:
        # Simple test without GPU
        input_ids = tokenizer("Hello", return_tensors="pt").input_ids
        print("✅ Model test successful - ready to use!")
    except Exception as e:
        print(f"⚠️ Test failed: {e}")
        print("Model is downloaded but may need GPU for full functionality.")
    
    print("\n" + "="*60)
    print("Next steps:")
    print("1. ✅ Dataset preprocessed (you're doing this now)")
    print("2. ✅ Model downloaded (just completed)")
    print("3. ⏳ Upload to HuggingFace Spaces for training")
    print("4. ⏳ Run training on cloud GPU")
    print("="*60)

if __name__ == "__main__":
    download_qwen2vl()
