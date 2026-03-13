"""
Stage 2: Data Augmentation with Synthetic Supervision
Expands 1.5k samples to 4-6k effective training pairs through:
1. Caption paraphrasing (1-3 variants per image)
2. Teacher-generated reasoning traces (optional)
3. Style-controlled variants
"""
import os
import sys
import torch
import json
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
from datasets import load_from_disk, Dataset, DatasetDict
from transformers import Qwen2VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info
import random

sys.path.append(str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()


def setup_model():
    """Load Qwen2-VL as teacher model for augmentation"""
    model_name = "Qwen/Qwen2-VL-7B-Instruct"
    
    print("🤖 Loading Qwen2-VL-7B-Instruct as teacher model...")
    
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        token=os.environ.get("HF_TOKEN")
    )
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        token=os.environ.get("HF_TOKEN")
    )
    
    processor = AutoProcessor.from_pretrained(
        model_name,
        token=os.environ.get("HF_TOKEN")
    )
    
    model.eval()
    print("✅ Teacher model loaded successfully")
    
    return model, tokenizer, processor


def generate_text(model, tokenizer, processor, image, prompt, temperature=0.8):
    """Generate text from image + prompt"""
    
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt}
            ]
        }
    ]
    
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    
    image_inputs, video_inputs = process_vision_info(messages)
    
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt"
    ).to(model.device)
    
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=150,
            temperature=temperature,
            top_p=0.9,
            do_sample=True
        )
    
    generated_ids = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(inputs.input_ids, output_ids)
    ]
    
    output = tokenizer.batch_decode(
        generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    
    return output


def paraphrase_caption(model, tokenizer, processor, image, original_caption, num_variants=2):
    """Generate paraphrased variants of a caption"""
    
    paraphrase_prompts = [
        f"Rewrite this meme caption in a different way while keeping the same humor and meaning: '{original_caption}'",
        f"Give me an alternative funny caption for this image. Original was: '{original_caption}'. Make it similar but different.",
        f"Paraphrase this meme caption with different words: '{original_caption}'"
    ]
    
    variants = []
    
    for i in range(num_variants):
        prompt = random.choice(paraphrase_prompts)
        try:
            variant = generate_text(
                model, tokenizer, processor, 
                image, prompt, 
                temperature=0.9
            )
            
            # Clean up the variant
            variant = variant.strip()
            if variant and variant != original_caption:
                variants.append(variant)
        except Exception as e:
            print(f"⚠️ Paraphrase error: {e}")
    
    return variants


def generate_reasoning(model, tokenizer, processor, image, caption):
    """Generate reasoning trace explaining why the caption is funny"""
    
    prompt = (
        f"Explain briefly why this meme caption is funny or humorous: '{caption}'\n"
        f"Focus on: 1) What's in the image, 2) The caption's meaning, 3) Why they combine to be funny.\n"
        f"Keep it short (2-3 sentences)."
    )
    
    try:
        reasoning = generate_text(
            model, tokenizer, processor,
            image, prompt,
            temperature=0.7
        )
        return reasoning.strip()
    except Exception as e:
        print(f"⚠️ Reasoning error: {e}")
        return None


def generate_style_variant(model, tokenizer, processor, image, style):
    """Generate caption in specific style"""
    
    style_prompts = {
        'sarcastic': "Write a sarcastic, ironic meme caption for this image.",
        'absurd': "Write an absurd, surreal meme caption for this image.",
        'deadpan': "Write a deadpan, matter-of-fact meme caption for this image.",
        'wholesome': "Write a wholesome, positive meme caption for this image.",
        'chaotic': "Write a chaotic, random meme caption for this image."
    }
    
    prompt = style_prompts.get(style, style_prompts['sarcastic'])
    
    try:
        variant = generate_text(
            model, tokenizer, processor,
            image, prompt,
            temperature=1.0
        )
        return variant.strip()
    except Exception as e:
        print(f"⚠️ Style variant error: {e}")
        return None


def augment_sample(model, tokenizer, processor, sample, augmentation_config):
    """Augment a single sample with multiple variants"""
    
    augmented_samples = []
    
    # Original sample
    base_sample = {
        'image': sample['image'],
        'text': sample['text'],
        'cluster_id': sample.get('cluster_id', -1),
        'augmentation_type': 'original'
    }
    augmented_samples.append(base_sample)
    
    # Paraphrased variants
    if augmentation_config.get('paraphrase', True):
        num_para = augmentation_config.get('num_paraphrases', 2)
        paraphrases = paraphrase_caption(
            model, tokenizer, processor,
            sample['image'], sample['text'],
            num_variants=num_para
        )
        
        for para in paraphrases:
            augmented_samples.append({
                'image': sample['image'],
                'text': para,
                'cluster_id': sample.get('cluster_id', -1),
                'augmentation_type': 'paraphrase',
                'original_text': sample['text']
            })
    
    # Reasoning-enhanced (with CoT)
    if augmentation_config.get('reasoning', False):
        reasoning = generate_reasoning(
            model, tokenizer, processor,
            sample['image'], sample['text']
        )
        
        if reasoning:
            # Create training sample with reasoning prefix
            cot_text = f"[Reasoning: {reasoning}] Caption: {sample['text']}"
            augmented_samples.append({
                'image': sample['image'],
                'text': cot_text,
                'cluster_id': sample.get('cluster_id', -1),
                'augmentation_type': 'reasoning',
                'reasoning': reasoning,
                'original_text': sample['text']
            })
    
    # Style variants
    if augmentation_config.get('style_variants', False):
        styles = ['sarcastic', 'absurd', 'deadpan']
        style = random.choice(styles)
        
        style_caption = generate_style_variant(
            model, tokenizer, processor,
            sample['image'], style
        )
        
        if style_caption:
            augmented_samples.append({
                'image': sample['image'],
                'text': style_caption,
                'cluster_id': sample.get('cluster_id', -1),
                'augmentation_type': f'style_{style}',
                'original_text': sample['text']
            })
    
    return augmented_samples


def augment_dataset(model, tokenizer, processor, dataset, split_name, config):
    """Augment entire dataset"""
    
    max_samples = config.get('max_samples_per_split', None)
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    
    all_augmented = []
    
    print(f"\n🔄 Augmenting {split_name} set ({len(dataset)} samples)...")
    
    for idx, sample in enumerate(tqdm(dataset)):
        try:
            augmented = augment_sample(
                model, tokenizer, processor,
                sample, config
            )
            all_augmented.extend(augmented)
            
            # Print first example
            if idx == 0:
                print(f"\n--- Example Augmentation ---")
                print(f"Original: {sample['text']}")
                for aug in augmented[1:]:  # Skip original
                    print(f"{aug['augmentation_type']}: {aug['text'][:100]}...")
                    
        except Exception as e:
            print(f"⚠️ Error augmenting sample {idx}: {e}")
            # Keep original at minimum
            all_augmented.append({
                'image': sample['image'],
                'text': sample['text'],
                'cluster_id': sample.get('cluster_id', -1),
                'augmentation_type': 'original'
            })
    
    return Dataset.from_dict({
        'image': [s['image'] for s in all_augmented],
        'text': [s['text'] for s in all_augmented],
        'cluster_id': [s['cluster_id'] for s in all_augmented],
        'augmentation_type': [s['augmentation_type'] for s in all_augmented]
    })


def main():
    print("="*60)
    print("Stage 2: Data Augmentation with Synthetic Supervision")
    print("="*60)
    
    # Configuration
    augmentation_config = {
        'paraphrase': True,
        'num_paraphrases': 2,  # 2 variants per sample → 3x data
        'reasoning': False,  # Disabled by default (slow)
        'style_variants': False,  # Disabled by default (experimental)
        'max_samples_per_split': None  # Augment all samples
    }
    
    print("\n⚙️ Augmentation Configuration:")
    for key, value in augmentation_config.items():
        print(f"  {key}: {value}")
    
    # Load teacher model
    model, tokenizer, processor = setup_model()
    
    # Load processed datasets
    data_path = Path("./Data/processed/meme_captions")
    
    print("\n📂 Loading processed datasets...")
    train_dataset = load_from_disk(str(data_path / "train"))
    val_dataset = load_from_disk(str(data_path / "validation"))
    test_dataset = load_from_disk(str(data_path / "test"))
    
    print(f"✅ Loaded datasets:")
    print(f"  Train: {len(train_dataset)} samples")
    print(f"  Validation: {len(val_dataset)} samples")
    print(f"  Test: {len(test_dataset)} samples")
    
    # Augment datasets
    augmented_splits = {}
    
    # Train set - full augmentation
    augmented_splits['train'] = augment_dataset(
        model, tokenizer, processor,
        train_dataset, 'train', augmentation_config
    )
    
    # Validation - light augmentation (only paraphrase)
    val_config = augmentation_config.copy()
    val_config['num_paraphrases'] = 1  # Just 1 variant
    augmented_splits['validation'] = augment_dataset(
        model, tokenizer, processor,
        val_dataset, 'validation', val_config
    )
    
    # Test - no augmentation (keep original only)
    print(f"\n📊 Test set: Keeping original {len(test_dataset)} samples (no augmentation)")
    augmented_splits['test'] = test_dataset
    
    # Save augmented datasets
    output_path = Path("./Data/processed/meme_captions_augmented")
    
    print(f"\n💾 Saving augmented datasets to {output_path}...")
    
    for split_name, dataset in augmented_splits.items():
        split_path = output_path / split_name
        dataset.save_to_disk(str(split_path))
        print(f"  ✅ {split_name}: {len(dataset)} samples saved")
    
    # Statistics
    print("\n" + "="*60)
    print("Augmentation Statistics")
    print("="*60)
    
    print(f"\nOriginal dataset sizes:")
    print(f"  Train: {len(train_dataset)}")
    print(f"  Validation: {len(val_dataset)}")
    print(f"  Test: {len(test_dataset)}")
    print(f"  Total: {len(train_dataset) + len(val_dataset) + len(test_dataset)}")
    
    print(f"\nAugmented dataset sizes:")
    print(f"  Train: {len(augmented_splits['train'])} ({len(augmented_splits['train']) / len(train_dataset):.1f}x)")
    print(f"  Validation: {len(augmented_splits['validation'])} ({len(augmented_splits['validation']) / len(val_dataset):.1f}x)")
    print(f"  Test: {len(augmented_splits['test'])} (1.0x)")
    print(f"  Total: {sum(len(d) for d in augmented_splits.values())}")
    
    # Augmentation type breakdown
    if 'augmentation_type' in augmented_splits['train'].features:
        print(f"\nTrain set augmentation types:")
        aug_types = augmented_splits['train']['augmentation_type']
        for aug_type in set(aug_types):
            count = aug_types.count(aug_type)
            print(f"  {aug_type}: {count} ({count/len(aug_types)*100:.1f}%)")
    
    print("\n✅ Data augmentation complete!")
    print(f"📁 Augmented data saved in: {output_path}")
    print("\nNext step: Create training scripts with: python scripts/train_sft.py")


if __name__ == "__main__":
    main()
