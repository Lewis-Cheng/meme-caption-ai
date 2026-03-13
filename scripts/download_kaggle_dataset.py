"""
Download and prepare Kaggle meme dataset
Dataset: https://www.kaggle.com/datasets/hammadjavaid/6992-labeled-meme-images-dataset
"""
import os
import sys
from pathlib import Path
import zipfile
import json
from PIL import Image
from datasets import Dataset
from tqdm import tqdm

def check_kaggle_credentials():
    """Check if Kaggle API credentials are available"""
    kaggle_json = Path.home() / '.kaggle' / 'kaggle.json'
    
    if not kaggle_json.exists():
        print("❌ Kaggle credentials not found!")
        print("\n📝 To download from Kaggle, you need to:")
        print("   1. Go to https://www.kaggle.com/settings/account")
        print("   2. Click 'Create New API Token'")
        print("   3. Save the kaggle.json file to: ~/.kaggle/kaggle.json")
        print("   4. Or set environment variables: KAGGLE_USERNAME and KAGGLE_KEY")
        return False
    
    return True


def download_dataset():
    """Download the Kaggle dataset"""
    import kaggle
    
    dataset_name = "hammadjavaid/6992-labeled-meme-images-dataset"
    download_path = "Data/kaggle_memes"
    
    print(f"📥 Downloading dataset: {dataset_name}")
    print(f"   This may take several minutes...")
    
    os.makedirs(download_path, exist_ok=True)
    
    try:
        kaggle.api.dataset_download_files(
            dataset_name,
            path=download_path,
            unzip=True,
            quiet=False
        )
        print("✅ Download complete!")
        return download_path
    except Exception as e:
        print(f"❌ Download failed: {e}")
        return None


def process_meme_dataset(data_path):
    """Process the downloaded meme dataset into HF format"""
    
    print(f"\n🔄 Processing meme dataset from {data_path}")
    
    data_path = Path(data_path)
    
    # Look for images and labels
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.gif']:
        image_files.extend(list(data_path.rglob(ext)))
    
    print(f"   Found {len(image_files)} images")
    
    # Look for labels/captions file
    label_files = list(data_path.rglob('*.csv')) + list(data_path.rglob('*.txt')) + list(data_path.rglob('*.json'))
    
    print(f"   Found {len(label_files)} potential label files:")
    for lf in label_files:
        print(f"      - {lf.name}")
    
    # Try to find the main CSV file
    csv_file = None
    for f in label_files:
        if f.suffix == '.csv':
            csv_file = f
            break
    
    if csv_file:
        print(f"\n📊 Processing labels from: {csv_file.name}")
        return process_csv_labels(csv_file, data_path)
    else:
        print("\n⚠️  No CSV file found. Checking image filenames for labels...")
        return process_image_filenames(image_files)


def process_csv_labels(csv_file, data_path):
    """Process CSV file with image-caption pairs"""
    import pandas as pd
    
    df = pd.read_csv(csv_file)
    
    print(f"   CSV shape: {df.shape}")
    print(f"   Columns: {list(df.columns)}")
    print(f"\n   First few rows:")
    print(df.head())
    
    # Determine which columns contain image paths and captions
    # Common column names: 'image', 'filename', 'path', 'caption', 'text', 'label', 'meme_text'
    
    image_col = None
    caption_col = None
    
    for col in df.columns:
        col_lower = col.lower()
        if any(x in col_lower for x in ['image', 'filename', 'file', 'path', 'img']):
            image_col = col
        if any(x in col_lower for x in ['caption', 'text', 'label', 'meme', 'description']):
            caption_col = col
    
    if not image_col or not caption_col:
        print(f"\n⚠️  Could not automatically detect columns.")
        print(f"   Please specify: --image-col and --caption-col")
        print(f"   Available columns: {list(df.columns)}")
        return None
    
    print(f"\n✅ Using columns:")
    print(f"   Image column: {image_col}")
    print(f"   Caption column: {caption_col}")
    
    # Process samples
    samples = []
    failed = 0
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
        try:
            # Get image path
            img_path_str = str(row[image_col])
            
            # Try different ways to locate the image
            possible_paths = [
                data_path / img_path_str,
                data_path / Path(img_path_str).name,
                data_path / 'images' / img_path_str,
                data_path / 'images' / Path(img_path_str).name,
                data_path / 'images' / 'images' / img_path_str,
                data_path / 'images' / 'images' / Path(img_path_str).name,
            ]
            
            img_path = None
            for p in possible_paths:
                if p.exists():
                    img_path = p
                    break
            
            if not img_path:
                failed += 1
                continue
            
            # Load image
            image = Image.open(img_path).convert('RGB')
            
            # Get caption
            caption = str(row[caption_col]).strip()
            
            if caption and caption.lower() not in ['nan', 'none', '']:
                samples.append({
                    'image': image,
                    'text': caption,
                    'filename': img_path.name
                })
        
        except Exception as e:
            failed += 1
            continue
    
    print(f"\n📊 Processing complete:")
    print(f"   Successful: {len(samples)}")
    print(f"   Failed: {failed}")
    
    if len(samples) == 0:
        return None
    
    return Dataset.from_list(samples)


def process_image_filenames(image_files):
    """Fallback: use image filenames as captions"""
    print("   Using image filenames as captions (fallback method)")
    
    samples = []
    for img_path in tqdm(image_files[:1000], desc="Processing"):  # Limit to 1000
        try:
            image = Image.open(img_path).convert('RGB')
            # Use filename without extension as caption
            caption = img_path.stem.replace('_', ' ').replace('-', ' ')
            
            samples.append({
                'image': image,
                'text': caption,
                'filename': img_path.name
            })
        except:
            continue
    
    return Dataset.from_list(samples) if samples else None


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Download and process Kaggle meme dataset')
    parser.add_argument('--skip-download', action='store_true',
                        help='Skip download if already downloaded')
    parser.add_argument('--data-path', type=str, default='Data/kaggle_memes',
                        help='Path where data is/will be downloaded')
    parser.add_argument('--output-path', type=str, default='Data/raw_dataset_memes',
                        help='Where to save processed dataset')
    parser.add_argument('--image-col', type=str, default=None,
                        help='Name of image column in CSV')
    parser.add_argument('--caption-col', type=str, default=None,
                        help='Name of caption column in CSV')
    
    args = parser.parse_args()
    
    print("="*80)
    print("Kaggle Meme Dataset Downloader")
    print("="*80)
    
    # Check for Kaggle credentials
    if not args.skip_download:
        if not check_kaggle_credentials():
            print("\n💡 Alternative: Manually download the dataset from:")
            print("   https://www.kaggle.com/datasets/hammadjavaid/6992-labeled-meme-images-dataset")
            print(f"   Then extract it to: {args.data_path}")
            print("   Then run this script with --skip-download")
            return
        
        # Download dataset
        download_path = download_dataset()
        if not download_path:
            return
    else:
        download_path = args.data_path
        print(f"📂 Using existing data at: {download_path}")
    
    # Process dataset
    dataset = process_meme_dataset(download_path)
    
    if dataset is None:
        print("\n❌ Failed to process dataset")
        return
    
    # Save processed dataset
    print(f"\n💾 Saving processed dataset to: {args.output_path}")
    os.makedirs(args.output_path, exist_ok=True)
    
    # Save as HuggingFace dataset
    dataset.save_to_disk(f"{args.output_path}/train")
    
    # Save stats
    stats = {
        'total_samples': len(dataset),
        'source': 'https://www.kaggle.com/datasets/hammadjavaid/6992-labeled-meme-images-dataset',
        'columns': dataset.column_names
    }
    
    with open(f"{args.output_path}/stats.json", 'w') as f:
        json.dump(stats, f, indent=2)
    
    # Show sample
    print(f"\n{'='*80}")
    print("✅ Dataset ready!")
    print(f"   Total samples: {len(dataset)}")
    print(f"   Saved to: {args.output_path}")
    print(f"\n📝 Sample captions:")
    for i in range(min(5, len(dataset))):
        print(f"   {i+1}. {dataset[i]['text']}")
    
    print(f"\n{'='*80}")
    print("🎯 Next steps:")
    print(f"   1. Review samples to ensure quality")
    print(f"   2. Update configs/data_config.yaml to use: {args.output_path}")
    print(f"   3. Run: python scripts/preprocess_data.py")
    print(f"   4. Run: python scripts/train_local_8gb.py")


if __name__ == '__main__':
    main()
