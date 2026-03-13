"""
Setup Kaggle credentials for dataset download
"""
import os
from pathlib import Path
import json

print("="*80)
print("Kaggle API Setup Helper")
print("="*80)

kaggle_dir = Path.home() / '.kaggle'
kaggle_json = kaggle_dir / 'kaggle.json'

print(f"\nKaggle config directory: {kaggle_dir}")
print(f"Kaggle credentials file: {kaggle_json}")

if kaggle_json.exists():
    print("\n✅ Kaggle credentials already exist!")
    with open(kaggle_json, 'r') as f:
        config = json.load(f)
    print(f"   Username: {config.get('username', 'Not found')}")
else:
    print("\n❌ Kaggle credentials not found")
    print("\n📝 How to set up:")
    print("   1. Go to https://www.kaggle.com/settings/account")
    print("   2. Scroll down to 'API' section")
    print("   3. Click 'Create New API Token'")
    print("   4. This will download 'kaggle.json'")
    print(f"   5. Move it to: {kaggle_json}")
    print()
    print("   Or enter your credentials now:")
    
    username = input("   Kaggle username: ").strip()
    key = input("   Kaggle API key: ").strip()
    
    if username and key:
        # Create directory
        kaggle_dir.mkdir(parents=True, exist_ok=True)
        
        # Save credentials
        credentials = {
            "username": username,
            "key": key
        }
        
        with open(kaggle_json, 'w') as f:
            json.dump(credentials, f)
        
        # Set permissions (important for Kaggle API)
        if os.name != 'nt':  # Unix-like systems
            os.chmod(kaggle_json, 0o600)
        
        print(f"\n✅ Credentials saved to: {kaggle_json}")
        print("\nYou can now run: python scripts/download_kaggle_dataset.py")
    else:
        print("\n⚠️  No credentials entered")
        print("\n📥 Manual Download Alternative:")
        print("   1. Go to: https://www.kaggle.com/datasets/hammadjavaid/6992-labeled-meme-images-dataset")
        print("   2. Click 'Download' button")
        print("   3. Extract the ZIP to: Data/kaggle_memes")
        print("   4. Run: python scripts/download_kaggle_dataset.py --skip-download")
