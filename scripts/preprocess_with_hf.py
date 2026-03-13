"""
Setup HuggingFace authentication and run preprocessing
"""

import os
import sys
from pathlib import Path
from huggingface_hub import login

# HF Token — loaded from environment / .env file (never hardcode here)
HF_TOKEN = os.getenv('HF_TOKEN', '')

def setup_hf_auth():
    """Authenticate with HuggingFace"""
    print("🔐 Setting up HuggingFace authentication...")
    
    try:
        # Set environment variable
        os.environ['HF_TOKEN'] = HF_TOKEN
        os.environ['HUGGINGFACE_TOKEN'] = HF_TOKEN
        
        # Login to HuggingFace Hub
        login(token=HF_TOKEN, add_to_git_credential=False)
        
        print("✅ HuggingFace authentication successful!")
        return True
        
    except Exception as e:
        print(f"⚠️  Warning: HuggingFace authentication failed: {e}")
        print("Continuing anyway (may have rate limits)...")
        return False

def main():
    # Setup authentication
    setup_hf_auth()
    
    # Import and run preprocessing
    print("\n" + "="*60)
    print("Starting data preprocessing with HF authentication...")
    print("="*60)
    
    sys.path.append(str(Path(__file__).parent.parent))
    from src.data.preprocessing import MemeDataProcessor
    
    processor = MemeDataProcessor(config_path="configs/data_config.yaml")
    dataset = processor.process()
    
    print("\n✅ Preprocessing complete with HF authentication!")

if __name__ == "__main__":
    main()
