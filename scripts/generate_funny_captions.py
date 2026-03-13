"""
Generate humorous meme captions for existing images
Uses the base Qwen2-VL model (or any VLM) to create funny captions
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets import load_from_disk, Dataset
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
import torch
from PIL import Image
from tqdm import tqdm
import json

def generate_funny_caption(model, processor, image, temperature=0.9):
    """Generate a humorous meme-style caption"""
    
    # Meme-style prompts
    prompts = [
        "Create a funny meme caption for this image. Use popular meme formats like 'When you...', 'Nobody: ...', 'POV:', 'Me:', etc. Be creative and humorous.",
        "What would be a hilarious caption for this image? Think of relatable everyday situations that would make people laugh.",
        "Generate a witty, funny narrator-style caption that would work as a meme. Make it relatable and humorous.",
    ]
    
    import random
    prompt = random.choice(prompts)
    
    # Create message
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt}
        ]
    }]
    
    # Process
    text_prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    
    inputs = processor(
        text=[text_prompt],
        images=[image],
        padding=True,
        return_tensors="pt"
    ).to(model.device)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            temperature=temperature,
            do_sample=True,
            top_p=0.95,
            top_k=50,
            repetition_penalty=1.15
        )
    
    # Decode
    generated_ids = [
        out[len(inp):] for inp, out in zip(inputs['input_ids'], outputs)
    ]
    
    caption = processor.batch_decode(
        generated_ids, 
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0].strip()
    
    return caption


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dataset', default='Data/raw_dataset/train',
                        help='Path to input dataset with images')
    parser.add_argument('--output-dir', default='Data/funny_captions',
                        help='Where to save the new dataset')
    parser.add_argument('--num-samples', type=int, default=None,
                        help='Number of samples to process (default: all)')
    parser.add_argument('--model', default='Qwen/Qwen2-VL-7B-Instruct',
                        help='Model to use for caption generation')
    parser.add_argument('--batch-size', type=int, default=1,
                        help='Batch size for processing')
    
    args = parser.parse_args()
    
    print("="*80)
    print("Generating Funny Meme Captions")
    print("="*80)
    
    # Load dataset
    print(f"\n📂 Loading dataset from {args.input_dataset}...")
    dataset = load_from_disk(args.input_dataset)
    
    if args.num_samples:
        dataset = dataset.select(range(min(args.num_samples, len(dataset))))
    
    print(f"   Loaded {len(dataset)} images")
    
    # Load model
    print(f"\n🤖 Loading model: {args.model}")
    print("   This will take a few minutes...")
    
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )
    model.eval()
    
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    
    print("   ✅ Model loaded!")
    
    # Generate captions
    print(f"\n🎨 Generating funny captions for {len(dataset)} images...")
    print("   This may take a while...\n")
    
    new_captions = []
    failed = 0
    
    for i, sample in enumerate(tqdm(dataset)):
        try:
            # Generate funny caption
            funny_caption = generate_funny_caption(
                model, processor, sample['image'], temperature=0.9
            )
            
            new_captions.append({
                'image': sample['image'],
                'text': funny_caption,
                'original_caption': sample['text'],
                'index': i
            })
            
            # Show some examples
            if i < 5 or (i + 1) % 50 == 0:
                print(f"\n--- Sample {i+1} ---")
                print(f"Original: {sample['text']}")
                print(f"Funny:    {funny_caption}")
            
        except Exception as e:
            print(f"\n❌ Failed on sample {i}: {e}")
            failed += 1
            # Keep original if generation fails
            new_captions.append({
                'image': sample['image'],
                'text': sample['text'],  # Fallback to original
                'original_caption': sample['text'],
                'index': i
            })
    
    # Create new dataset
    print(f"\n💾 Saving new dataset to {args.output_dir}...")
    new_dataset = Dataset.from_list(new_captions)
    new_dataset.save_to_disk(args.output_dir)
    
    # Save statistics
    stats = {
        'total_samples': len(dataset),
        'successful': len(new_captions) - failed,
        'failed': failed,
        'model': args.model
    }
    
    stats_path = Path(args.output_dir).parent / 'caption_generation_stats.json'
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"\n{'='*80}")
    print("✅ Caption generation complete!")
    print(f"   Total: {stats['total_samples']}")
    print(f"   Success: {stats['successful']}")
    print(f"   Failed: {stats['failed']}")
    print(f"   Saved to: {args.output_dir}")
    print("="*80)
    
    print("\n🎯 Next steps:")
    print("   1. Review some samples to ensure quality")
    print("   2. Run preprocessing: python scripts/preprocess_data.py")
    print("   3. Train model: python scripts/train_local_8gb.py")


if __name__ == '__main__':
    main()
