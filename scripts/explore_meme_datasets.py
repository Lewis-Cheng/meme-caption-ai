"""
Explore available meme datasets on HuggingFace
"""
from datasets import load_dataset
import json

print("="*80)
print("Exploring HuggingFace Meme Datasets")
print("="*80)

# Try loading some popular meme datasets
datasets_to_check = [
    ("ROCStories/memecap", "Meme Caption Dataset"),
    ("Awiny/Flickr30k", "Flickr30k (general captions)"),
    ("nlphuji/flickr30k", "Flickr30k NLP version"),
]

for dataset_name, description in datasets_to_check:
    print(f"\n{'='*80}")
    print(f"Checking: {description}")
    print(f"Dataset: {dataset_name}")
    print("="*80)
    
    try:
        # Try to load just the first split
        dataset = load_dataset(dataset_name, split='train', streaming=True)
        
        # Get first few samples
        samples = []
        for i, sample in enumerate(dataset):
            samples.append(sample)
            if i >= 2:  # Get 3 samples
                break
        
        print(f"✅ Loaded successfully!")
        print(f"Columns: {list(samples[0].keys())}")
        print(f"\nSample 1:")
        for key, value in samples[0].items():
            if key == 'image':
                print(f"  {key}: <Image object>")
            else:
                print(f"  {key}: {str(value)[:100]}")
        
    except Exception as e:
        print(f"❌ Failed: {e}")

print("\n" + "="*80)
print("Checking for meme-specific datasets...")
print("="*80)

# Try some other potential datasets
other_datasets = [
    "memecap/memecap",
    "memotion/memotion_dataset", 
    "memes/reddit_memes",
]

for dataset_name in other_datasets:
    try:
        dataset = load_dataset(dataset_name, split='train', streaming=True)
        print(f"✅ Found: {dataset_name}")
    except:
        print(f"❌ Not available: {dataset_name}")
