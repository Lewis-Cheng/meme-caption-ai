"""
Preprocess meme caption dataset
Run this script first before training
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data.preprocessing import MemeDataProcessor

def main():
    print("Starting data preprocessing...")
    print("This will:")
    print("  1. Load raw dataset from Data/raw_dataset")
    print("  2. Clean and filter samples (minimal - keep all for research)")
    print("  3. Cluster meme templates using CLIP")
    print("  4. Create train/val/test splits (template-aware)")
    print("  5. Save processed data to Data/processed")
    print()
    
    processor = MemeDataProcessor(config_path="configs/data_config.yaml")
    dataset = processor.process()
    
    print("\n✅ Preprocessing complete!")
    print(f"   Processed data saved to: Data/processed/meme_captions")
    print(f"   Statistics saved to: Data/data_quality_report.json")
    print()
    print("Next step: Run 'python scripts/train_sft.py' to start training")

if __name__ == "__main__":
    main()
