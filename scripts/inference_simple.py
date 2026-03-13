"""
Simple Inference Script for Humor Caption Generation
Uses PEFT LoRA checkpoint directly with transformers
"""
import torch
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from peft import PeftModel
import argparse

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, required=True, help='Path to image')
    parser.add_argument('--checkpoint', type=str, default='./outputs/qwen2_7b_humor_sft/checkpoint-best')
    parser.add_argument('--base_model', type=str, default='Qwen/Qwen2-VL-7B-Instruct')
    return parser.parse_args()

def main():
    args = parse_args()
    
    print("🤖 Loading model...")
    print(f"  Base model: {args.base_model}")
    print(f"  LoRA checkpoint: {args.checkpoint}")
    
    # Load processor
    processor = AutoProcessor.from_pretrained(args.base_model)
    
    # Load base model
    print("  Loading base model...")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    
    # Load LoRA adapters
    print("  Loading LoRA adapters...")
    model = PeftModel.from_pretrained(model, args.checkpoint)
    model.eval()
    
    # Load image
    print(f"\n📷 Loading image: {args.image}")
    image = Image.open(args.image).convert("RGB")
    
    # Prepare prompt
    prompt = "You are a creative meme narrator. Generate a funny, witty, and engaging text narration for this image."
    
    # Process inputs
    print("⚙️ Generating caption...")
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
    
    inputs = processor(
        text=[text],
        images=[image],
        return_tensors="pt",
        padding=True
    ).to(model.device)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            temperature=0.7,
            top_p=0.9,
            do_sample=True
        )
    
    # Decode
    generated_ids = [
        output_ids[len(input_ids):] 
        for input_ids, output_ids in zip(inputs.input_ids, outputs)
    ]
    caption = processor.batch_decode(
        generated_ids, 
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]
    
    print("\n" + "="*70)
    print("🎭 Generated Caption:")
    print("="*70)
    print(caption)
    print("="*70)

if __name__ == "__main__":
    main()
