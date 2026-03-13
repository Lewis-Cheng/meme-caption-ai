"""
Check the raw dataset to see what we originally had
"""
from datasets import load_from_disk
import json

# Load raw data
raw_dataset = load_from_disk('Data/raw_dataset/train')

print(f"Raw dataset size: {len(raw_dataset)}")
print(f"Columns: {raw_dataset.column_names}\n")

# Show samples
import random
random.seed(42)
indices = random.sample(range(len(raw_dataset)), min(10, len(raw_dataset)))

print("="*80)
print("RAW Dataset Samples (what we started with):")
print("="*80)

for i, idx in enumerate(indices):
    sample = raw_dataset[idx]
    print(f"\n{i+1}. Caption: {sample.get('text', sample.get('caption', 'N/A'))}")
    if 'image' in sample:
        print(f"   Image size: {sample['image'].size}")

# Check all column names
print(f"\n{'='*80}")
print("All columns in dataset:")
print("="*80)
print(raw_dataset.column_names)
print(f"\nFirst sample structure:")
first = raw_dataset[0]
for key in first.keys():
    if key == 'image':
        print(f"  {key}: <PIL.Image {first[key].size}>")
    else:
        print(f"  {key}: {first[key]}")
