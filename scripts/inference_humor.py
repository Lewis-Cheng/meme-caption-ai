"""
Inference Script for Humor Caption Generation
Generate funny text narrations from images using fine-tuned Qwen2-VL-7B
"""
import os
import sys
import yaml
import torch
import argparse
from pathlib import Path
from PIL import Image
import json
from datetime import datetime

sys.path.append(str(Path(__file__).parent.parent))

from src.training.qwen2vl_wrapper import Qwen2VLLoRAWrapper
from src.evaluation.humor_scorer import HumorScorer

from dotenv import load_dotenv
load_dotenv()


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Generate humorous captions from images"
    )
    
    parser.add_argument(
        '--image',
        type=str,
        required=True,
        help='Path to image file or directory of images'
    )
    
    parser.add_argument(
        '--model_path',
        type=str,
        default='./outputs/qwen2_7b_humor_sft/checkpoint-best',
        help='Path to fine-tuned model checkpoint'
    )
    
    parser.add_argument(
        '--model_config',
        type=str,
        default='./configs/model_config.yaml',
        help='Path to model configuration'
    )
    
    parser.add_argument(
        '--style',
        type=str,
        choices=['default', 'sarcastic', 'absurd', 'relatable', 'narrator', 'deadpan', 'designed_1', 'designed_2'],
        default='default',
        help='Humor style for generation'
    )
    
    parser.add_argument(
        '--temperature',
        type=float,
        default=1.0,
        help='Sampling temperature (higher = more creative)'
    )
    
    parser.add_argument(
        '--num_captions',
        type=int,
        default=3,
        help='Number of captions to generate per image'
    )
    
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./outputs/generated_captions',
        help='Directory to save generated captions'
    )
    
    parser.add_argument(
        '--score_humor',
        action='store_true',
        help='Score generated captions for humor'
    )
    
    parser.add_argument(
        '--use_base_model',
        action='store_true',
        help='Use base model without fine-tuning (for comparison)'
    )
    
    return parser.parse_args()


def load_model(model_config_path, checkpoint_path=None, use_base_model=False):
    """Load the model with optional fine-tuned weights"""
    
    print(f"🤖 Loading model...")
    
    with open(model_config_path, 'r') as f:
        model_config = yaml.safe_load(f)
    
    # Initialize model wrapper
    model_wrapper = Qwen2VLLoRAWrapper(
        model_config=model_config['model'],
        lora_config=model_config['model']['lora']
    )
    
    # Load fine-tuned adapter if specified
    if checkpoint_path and not use_base_model:
        print(f"📥 Loading fine-tuned adapter from: {checkpoint_path}")
        model_wrapper.load_adapter(checkpoint_path)
        print("✅ Fine-tuned model loaded")
    else:
        print("✅ Base model loaded (no fine-tuning)")
    
    return model_wrapper


def get_style_prompt(style='designed_1'):
    """Get prompt template for different humor styles"""
    
    style_prompts = {
        'default': (
            "You are a creative meme narrator. Generate a funny, witty, and engaging text "
            "narration for this image. Use popular internet humor styles. "
            "Keep it short (5 - 9 words), punchy, and relatable. Make people laugh!"
        ),
        'sarcastic': (
            "Generate a sarcastic and witty meme caption for this image. "
            "Use dry humor and irony to make it funny."
            "Keep it short (5 - 9 words)."
        ),
        'absurd': (
            "Create an absurd and surreal meme caption for this image. "
            "Make it weird, unexpected, and funny in a random way."
            "Keep it short (5 - 9 words)."
        ),
        'relatable': (
            "Write a highly relatable meme caption for this image. "
            "Use 'when you...' or 'that moment when...' format. "
            "Make it something everyone experiences."
            "Keep it short (5 - 9 words)."
        ),
        'narrator': (
            "Write a funny narrator-style caption for this image. "
            "Describe what's happening in a humorous, witty way. "
            "Like a nature documentary but for internet humor."
            "Keep it short (5 - 9 words)."
        ),
        'deadpan': (
            "Create a deadpan, matter-of-fact meme caption for this image. "
            "State something obvious or mundane in a funny way."
            "Keep it short (5 - 9 words)."
        ),
        'designed_1': (
            "You are a meme creator. Generate short, funny, and sarcastic memes written in colloquial English."
            " Use internet slang, playful exaggeration, and casual tone that feels natural to social media culture. "
            "The meme could in any style or types of humor. Output only the meme text, no explanation."
            "At most 10 words, but make it super funny and relatable to the image."
        ),
        'designed_2': (
            "You are given an image. Analyze the image in detail and create a hilarious internet meme based on it."
            "Rules:"
            " - The meme MUST use the exact same image provided (do not generate a new image)."
            " - Create a hilarious meme caption that perfectly matches what's happening in the image."
            " - ALL text MUST be written in colloquial spoken English ONLY (use casual internet slang like bruh, ngl, lmao, etc.)"
            " - Make it super relatable and funny like classic memes (e.g. Distracted Boyfriend, Drake, This is Fine, or reaction memes), but 100% customized to this image."
            " At most 10 words, but make it super funny and relatable to the image."
        )
    }
    
    return style_prompts.get(style, style_prompts['default'])


def generate_caption(
    model_wrapper,
    image,
    prompt,
    temperature=1.0,
    max_new_tokens=100,
    top_p=0.92
):
    """Generate a single caption for an image"""
    
    try:
        caption = model_wrapper.generate(
            image=image,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p
        )
        return caption
    except Exception as e:
        print(f"❌ Error generating caption: {e}")
        return None


def process_single_image(
    image_path,
    model_wrapper,
    style='default',
    temperature=1.0,
    num_captions=3,
    score_humor=True
):
    """Process a single image and generate captions"""
    
    print(f"\n{'='*70}")
    print(f"📸 Processing: {Path(image_path).name}")
    print(f"{'='*70}")
    
    # Load image
    try:
        image = Image.open(image_path).convert('RGB')
        print(f"✅ Image loaded: {image.size}")
    except Exception as e:
        print(f"❌ Error loading image: {e}")
        return None
    
    # Get prompt for style
    prompt = get_style_prompt(style)
    
    # Generate multiple captions
    captions = []
    humor_scores = []
    
    print(f"\n🎭 Generating {num_captions} caption(s) in '{style}' style...")
    print(f"   Temperature: {temperature}")
    
    for i in range(num_captions):
        print(f"\n  [{i+1}/{num_captions}] Generating...")
        
        caption = generate_caption(
            model_wrapper=model_wrapper,
            image=image,
            prompt=prompt,
            temperature=temperature
        )
        
        if caption:
            captions.append(caption)
            print(f"  Generated: {caption}")
            
            # Score humor if requested
            if score_humor:
                scorer = HumorScorer()
                scores = scorer.score_humor(caption)
                humor_scores.append(scores)
                
                print(f"  Humor Score: {scores['humor_score']:.3f}")
                print(f"    Format: {scores['format_score']:.2f} | "
                      f"Sentiment: {scores['sentiment_score']:.2f} | "
                      f"Surprise: {scores['surprise_score']:.2f}")
    
    # Select best caption if scoring enabled
    if score_humor and humor_scores:
        best_idx = max(range(len(humor_scores)), key=lambda i: humor_scores[i]['humor_score'])
        print(f"\n🏆 Best caption (Humor Score: {humor_scores[best_idx]['humor_score']:.3f}):")
        print(f"   {captions[best_idx]}")
    
    result = {
        'image_path': str(image_path),
        'style': style,
        'temperature': temperature,
        'captions': captions,
    }
    
    if score_humor:
        result['humor_scores'] = humor_scores
    
    return result


def save_results(results, output_dir):
    """Save generation results to file"""
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_dir / f"captions_{timestamp}.json"
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n💾 Results saved to: {output_file}")
    return output_file


def main():
    args = parse_args()
    
    print("="*70)
    print("🎭 Humor Caption Generator")
    print("   Funny Text Narration from Images")
    print("="*70)
    
    # Load model
    model_wrapper = load_model(
        model_config_path=args.model_config,
        checkpoint_path=args.model_path if not args.use_base_model else None,
        use_base_model=args.use_base_model
    )
    
    # Process image(s)
    image_path = Path(args.image)
    all_results = []
    
    if image_path.is_file():
        # Single image
        result = process_single_image(
            image_path=image_path,
            model_wrapper=model_wrapper,
            style=args.style,
            temperature=args.temperature,
            num_captions=args.num_captions,
            score_humor=args.score_humor
        )
        
        if result:
            all_results.append(result)
    
    elif image_path.is_dir():
        # Directory of images
        image_files = list(image_path.glob('*.jpg')) + \
                     list(image_path.glob('*.jpeg')) + \
                     list(image_path.glob('*.png'))
        
        print(f"\n📁 Found {len(image_files)} images in directory")
        
        for img_file in image_files:
            result = process_single_image(
                image_path=img_file,
                model_wrapper=model_wrapper,
                style=args.style,
                temperature=args.temperature,
                num_captions=args.num_captions,
                score_humor=args.score_humor
            )
            
            if result:
                all_results.append(result)
    
    else:
        print(f"❌ Error: {image_path} is not a valid file or directory")
        return
    
    # Save results
    if all_results:
        save_results(all_results, args.output_dir)
        
        print("\n" + "="*70)
        print("✅ Generation complete!")
        print("="*70)
        print(f"Processed {len(all_results)} image(s)")
        print(f"Style: {args.style}")
        print(f"Captions per image: {args.num_captions}")
        if args.score_humor:
            avg_humor = sum(
                max(r['humor_scores'], key=lambda s: s['humor_score'])['humor_score']
                for r in all_results if 'humor_scores' in r
            ) / len(all_results)
            print(f"Average humor score: {avg_humor:.3f}")
        print("="*70)
    else:
        print("\n❌ No results generated")


if __name__ == "__main__":
    main()
