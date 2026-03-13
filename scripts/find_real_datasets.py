"""
Search for real meme datasets that exist
"""
from datasets import load_dataset

print("Testing actually available meme/humor datasets...\n")

# These are known to exist and be useful
test_datasets = [
    "neuralwork/arxiver",  # Has image + text
    "google/wit",  # Wikipedia Image Text
    "jmhessel/newyorker_caption_contest",  # Cartoon captions (humorous!)
    "HuggingFaceM4/COCO",  # General image captions
]

for dataset_name in test_datasets:
    print(f"{'='*80}")
    print(f"Testing: {dataset_name}")
    print("="*80)
    try:
        # Try loading with streaming to avoid downloading everything
        dataset = load_dataset(dataset_name, split='train', streaming=True)
        
        # Get first sample
        sample = next(iter(dataset))
        
        print(f"✅ SUCCESS! Columns: {list(sample.keys())}")
        print(f"Sample keys: {sample.keys()}")
        
        # Show sample structure
        for key, value in list(sample.items())[:3]:
            if key == 'image':
                print(f"  {key}: <Image>")
            else:
                val_str = str(value)[:150]
                print(f"  {key}: {val_str}")
        print()
        
    except Exception as e:
        print(f"❌ Failed: {str(e)[:100]}\n")

print("\n" + "="*80)
print("Checking simple meme datasets...")
print("="*80)

# Try simpler approaches
simple_tests = [
    "roszcz/miyazaki-ghibli-pictures",
    "detection-datasets/fashionpedia",
]

for ds in simple_tests:
    try:
        load_dataset(ds, split='train', streaming=True)
        print(f"✅ {ds}")
    except:
        print(f"❌ {ds}")
