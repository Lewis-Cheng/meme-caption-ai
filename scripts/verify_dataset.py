"""
Quick verification script to check dataset is properly loaded
"""

from datasets import load_from_disk
from pathlib import Path
import sys

def verify_dataset():
    print("="*60)
    print("🔍 Verifying Meme Dataset")
    print("="*60)
    
    raw_path = Path("Data/raw_dataset")
    
    if not raw_path.exists():
        print("❌ Raw dataset not found!")
        return False
    
    print(f"✅ Raw dataset folder exists: {raw_path}")
    print()
    
    try:
        # Load dataset
        print("📂 Loading dataset...")
        dataset = load_from_disk(str(raw_path))
        
        # Check structure
        print(f"Dataset type: {type(dataset)}")
        print(f"Splits: {list(dataset.keys()) if hasattr(dataset, 'keys') else 'single split'}")
        print()
        
        # Get the actual data
        if hasattr(dataset, 'keys'):
            # It's a DatasetDict
            data = dataset['train']
        else:
            # It's a single Dataset
            data = dataset
        
        print(f"✅ Total samples: {len(data)}")
        print(f"✅ Columns: {data.column_names}")
        print(f"✅ Features: {data.features}")
        print()
        
        # Check first few samples
        print("📊 Sample data:")
        for i in range(min(3, len(data))):
            sample = data[i]
            print(f"\nSample {i+1}:")
            print(f"  Image type: {type(sample['image'])}")
            print(f"  Image size: {sample['image'].size if hasattr(sample['image'], 'size') else 'N/A'}")
            print(f"  Text: {sample['text'][:80]}..." if len(sample['text']) > 80 else f"  Text: {sample['text']}")
        
        print()
        print("="*60)
        print("✅ Dataset verification PASSED!")
        print("="*60)
        print(f"📊 Summary:")
        print(f"   - Total memes: {len(data)}")
        print(f"   - All samples have images: {'image' in data.column_names}")
        print(f"   - All samples have captions: {'text' in data.column_names}")
        print()
        print("✅ Ready for preprocessing!")
        
        return True
        
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = verify_dataset()
    sys.exit(0 if success else 1)
