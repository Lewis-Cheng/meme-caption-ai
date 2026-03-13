"""
Download meme-image-no-text dataset from HuggingFace
"""
from datasets import load_dataset
import os
from pathlib import Path

def download_dataset():
    print("Downloading dataset from HuggingFace...")
    
    # Load dataset
    dataset = load_dataset("dongOi071102/meme-image-no-text")
    
    # Create Data directory
    data_dir = Path("Data")
    data_dir.mkdir(exist_ok=True)
    
    print(f"Dataset structure: {dataset}")
    print(f"\nDataset features: {dataset['train'].features if 'train' in dataset else dataset.column_names}")
    
    # Save dataset to disk
    dataset.save_to_disk(str(data_dir / "raw_dataset"))
    
    # Print statistics
    if 'train' in dataset:
        print(f"\nTrain samples: {len(dataset['train'])}")
    else:
        print(f"\nTotal samples: {len(dataset)}")
    
    print(f"\nDataset saved to: {data_dir / 'raw_dataset'}")
    
    # Show sample
    sample = dataset['train'][0] if 'train' in dataset else dataset[0]
    print(f"\nSample data structure: {sample.keys()}")
    
    return dataset

if __name__ == "__main__":
    dataset = download_dataset()
