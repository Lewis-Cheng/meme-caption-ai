"""
Check what the training data looks like
"""
from datasets import load_from_disk
import json

# Load training data
train_dataset = load_from_disk('Data/processed/meme_captions/train')

print(f"Training dataset size: {len(train_dataset)}")
print(f"Columns: {train_dataset.column_names}\n")

# Show 5 random samples
import random
random.seed(42)
indices = random.sample(range(len(train_dataset)), min(20, len(train_dataset)))

print("="*80)
print("Sample Training Data:")
print("="*80)

for i, idx in enumerate(indices):
    sample = train_dataset[idx]
    print(f"\n{i+1}. {sample['text']}")

# Check for humor indicators
print("\n" + "="*80)
print("Analyzing captions for humor characteristics:")
print("="*80)

humor_words = ['when', 'you', 'me', 'trying', 'be', 'like', 'nobody', 'everyone']
caption_types = {
    'descriptive': 0,  # Simple descriptions
    'humorous': 0,     # Contains humor indicators
}

for sample in train_dataset:
    caption_lower = sample['text'].lower()
    has_humor = any(word in caption_lower for word in humor_words)
    if has_humor or len(sample['text'].split()) > 10:
        caption_types['humorous'] += 1
    else:
        caption_types['descriptive'] += 1

print(f"\nDescriptive captions: {caption_types['descriptive']} ({caption_types['descriptive']/len(train_dataset)*100:.1f}%)")
print(f"Potentially humorous: {caption_types['humorous']} ({caption_types['humorous']/len(train_dataset)*100:.1f}%)")

# Show some long captions (potentially humorous)
print("\n" + "="*80)
print("Longer captions (potentially humorous):")
print("="*80)

long_captions = [s for s in train_dataset if len(s['text'].split()) > 8]
for i, sample in enumerate(long_captions[:10]):
    print(f"{i+1}. {sample['text']}")
