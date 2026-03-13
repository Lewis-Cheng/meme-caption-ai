"""
Inference Script for Trained Meme Caption Model
Loads the fine-tuned Qwen2-VL model and generates captions
"""
import os
import sys
import torch
from PIL import Image
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.training.qwen2vl_wrapper import Qwen2VLLoRAWrapper
from transformers import AutoProcessor
from peft import PeftModel


def load_trained_model(checkpoint_path, base_model_name="Qwen/Qwen2-VL-7B-Instruct"):
    """Load the fine-tuned model from checkpoint"""
    
    print(f"🔄 Loading model from checkpoint: {checkpoint_path}")
    
    # Load base model config
    model_config = {
        'model_name': base_model_name,
        'load_in_4bit': True,
        'bnb_4bit_quant_type': 'nf4',
        'bnb_4bit_use_double_quant': True,
        'torch_dtype': 'bfloat16',
        'gradient_checkpointing': False,  # Not needed for inference
    }
    
    # Load base model (without LoRA initially)
    print("  Loading base model...")
    wrapper = Qwen2VLLoRAWrapper(model_config=model_config, lora_config=None)
    
    # Load LoRA weights from checkpoint
    print("  Loading LoRA weights...")
    wrapper.model = PeftModel.from_pretrained(
        wrapper.model,
        checkpoint_path,
        is_trainable=False
    )
    
    # Merge LoRA weights for faster inference (optional)
    print("  Merging LoRA weights...")
    wrapper.model = wrapper.model.merge_and_unload()
    
    wrapper.model.eval()
    
    print("✅ Model loaded successfully!")
    return wrapper


def generate_caption(model_wrapper, image_path, prompt, max_length=200, temperature=0.7):
    """Generate a caption for the given image"""
    
    print(f"\n📸 Processing image: {image_path}")
    print(f"💬 Prompt: {prompt}")
    
    # Load and process image
    image = Image.open(image_path).convert('RGB')
    
    # Create conversation format
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt}
            ]
        }
    ]
    
    # Process with processor
    text_prompt = model_wrapper.processor.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True
    )
    
    inputs = model_wrapper.processor(
        text=[text_prompt],
        images=[image],
        padding=True,
        return_tensors="pt"
    )
    
    # Move to device
    device = next(model_wrapper.model.parameters()).device
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
              for k, v in inputs.items()}
    
    # Generate
    print("🤖 Generating caption...")
    with torch.no_grad():
        generated_ids = model_wrapper.model.generate(
            **inputs,
            max_new_tokens=max_length,
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
            top_k=50,
            repetition_penalty=1.15,
            num_beams=1  # Use sampling instead of beam search for more diversity
        )
    
    # Decode
    generated_ids_trimmed = [
        out_ids[len(in_ids):] 
        for in_ids, out_ids in zip(inputs['input_ids'], generated_ids)
    ]
    
    caption = model_wrapper.processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]
    
    return caption


def calculate_humor_score(caption):
    """
    Calculate a simple humor score based on caption characteristics
    This is a placeholder - you can integrate a proper humor model later
    """
    score = 0
    
    # Check for humor indicators
    humor_words = ['lol', 'haha', 'funny', 'hilarious', 'joke', 'ironic', 
                   'awkward', 'oops', 'fail', 'epic', 'literally', 'when you']
    
    caption_lower = caption.lower()
    
    # Word-based scoring
    for word in humor_words:
        if word in caption_lower:
            score += 10
    
    # Punctuation-based scoring (exclamation = more humorous)
    score += caption.count('!') * 5
    score += caption.count('?') * 3
    
    # Length scoring (moderate length is better for humor)
    words = caption.split()
    if 10 <= len(words) <= 30:
        score += 15
    elif len(words) < 10:
        score += 5
    
    # Caps lock words (often humorous)
    caps_words = [w for w in words if w.isupper() and len(w) > 2]
    score += len(caps_words) * 8
    
    # Normalize to 0-100
    score = min(score, 100)
    
    return score


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Run inference on trained meme caption model')
    parser.add_argument('--checkpoint', type=str, default='outputs/qwen2vl_meme_sft/checkpoint-final',
                        help='Path to model checkpoint')
    parser.add_argument('--image', type=str, required=True,
                        help='Path to input image')
    parser.add_argument('--prompt', type=str, 
                        default='Help me generate a funny narrator caption from this input image',
                        help='Prompt for caption generation')
    parser.add_argument('--max-length', type=int, default=200,
                        help='Maximum caption length')
    parser.add_argument('--temperature', type=float, default=0.7,
                        help='Sampling temperature')
    parser.add_argument('--num-samples', type=int, default=1,
                        help='Number of captions to generate')
    
    args = parser.parse_args()
    
    # Verify image exists
    if not os.path.exists(args.image):
        print(f"❌ Error: Image not found at {args.image}")
        return
    
    # Verify checkpoint exists
    if not os.path.exists(args.checkpoint):
        print(f"❌ Error: Checkpoint not found at {args.checkpoint}")
        return
    
    print("="*60)
    print("Meme Caption Model - Inference")
    print("="*60)
    
    # Load model
    model_wrapper = load_trained_model(args.checkpoint)
    
    # Generate captions
    print(f"\n🎨 Generating {args.num_samples} caption(s)...")
    print("="*60)
    
    captions = []
    for i in range(args.num_samples):
        if args.num_samples > 1:
            print(f"\n--- Caption {i+1}/{args.num_samples} ---")
        
        caption = generate_caption(
            model_wrapper,
            args.image,
            args.prompt,
            max_length=args.max_length,
            temperature=args.temperature
        )
        
        # Calculate humor score
        humor_score = calculate_humor_score(caption)
        
        print(f"\n📝 Generated Caption:")
        print(f"   {caption}")
        print(f"\n😄 Humor Score: {humor_score}/100")
        
        captions.append({
            'caption': caption,
            'humor_score': humor_score
        })
    
    # Show best caption if multiple
    if args.num_samples > 1:
        best = max(captions, key=lambda x: x['humor_score'])
        print("\n" + "="*60)
        print("🏆 BEST CAPTION:")
        print(f"   {best['caption']}")
        print(f"   Humor Score: {best['humor_score']}/100")
    
    print("\n" + "="*60)
    print("✅ Inference complete!")
    

if __name__ == '__main__':
    main()
