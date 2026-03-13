"""
Stage 0: Zero-Shot Baseline Evaluation
Evaluates Qwen2-VL-7B on meme captioning without any fine-tuning
This establishes the baseline performance to measure improvement from fine-tuning
"""
import os
import sys
import torch
import json
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
from datasets import load_from_disk
from transformers import Qwen2VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

def setup_model():
    """Load Qwen2-VL model in evaluation mode"""
    model_name = "Qwen/Qwen2-VL-7B-Instruct"
    
    print("🤖 Loading Qwen2-VL-7B-Instruct (zero-shot)...")
    
    # Load model with bf16 for faster inference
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
    print("✅ Model loaded successfully")
    
    return model, tokenizer, processor


def generate_caption(model, tokenizer, processor, image, prompt):
    """Generate caption for a single image"""
    
    # Prepare messages in Qwen2-VL chat format
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt}
            ]
        }
    ]
    
    # Apply chat template
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    
    # Process vision info
    image_inputs, video_inputs = process_vision_info(messages)
    
    # Prepare inputs
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt"
    ).to(model.device)
    
    # Generate
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0.7,
            top_p=0.9,
            do_sample=True
        )
    
    # Decode
    generated_ids = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(inputs.input_ids, output_ids)
    ]
    
    caption = tokenizer.batch_decode(
        generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    
    return caption


def evaluate_dataset(model, tokenizer, processor, dataset, split_name, max_samples=None):
    """Evaluate on a dataset split"""
    
    prompt = (
        "Write a creative and humorous meme caption for this image. "
        "Keep it short, punchy, and capture the essence of internet humor."
    )
    
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    
    results = []
    
    print(f"\n📊 Evaluating {split_name} set ({len(dataset)} samples)...")
    
    for idx, sample in enumerate(tqdm(dataset)):
        try:
            generated = generate_caption(
                model, tokenizer, processor, 
                sample['image'], prompt
            )
            
            results.append({
                'image_idx': idx,
                'reference_caption': sample['text'],
                'generated_caption': generated,
                'cluster_id': sample.get('cluster_id', -1)
            })
            
            # Print first 3 examples
            if idx < 3:
                print(f"\n--- Example {idx+1} ---")
                print(f"Reference: {sample['text']}")
                print(f"Generated: {generated}")
                
        except Exception as e:
            print(f"⚠️ Error on sample {idx}: {e}")
            results.append({
                'image_idx': idx,
                'reference_caption': sample['text'],
                'generated_caption': "[ERROR]",
                'cluster_id': sample.get('cluster_id', -1),
                'error': str(e)
            })
    
    return results


def save_results(results, output_path):
    """Save evaluation results"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"💾 Results saved to {output_path}")


def main():
    print("="*60)
    print("Stage 0: Zero-Shot Baseline Evaluation")
    print("="*60)
    
    # Load model
    model, tokenizer, processor = setup_model()
    
    # Load datasets
    data_path = Path("./Data/processed/meme_captions")
    
    splits = {
        'validation': load_from_disk(str(data_path / "validation")),
        'test': load_from_disk(str(data_path / "test"))
    }
    
    # Evaluate on validation set (full) and test set (sample)
    all_results = {}
    
    # Validation - full evaluation
    val_results = evaluate_dataset(
        model, tokenizer, processor,
        splits['validation'], 
        'validation',
        max_samples=None  # Evaluate all
    )
    all_results['validation'] = val_results
    
    # Test - sample evaluation (to save time)
    test_results = evaluate_dataset(
        model, tokenizer, processor,
        splits['test'],
        'test',
        max_samples=50  # Just 50 samples for quick check
    )
    all_results['test'] = test_results
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("./outputs/baseline_evaluation")
    
    for split_name, results in all_results.items():
        save_results(
            results,
            output_dir / f"{split_name}_baseline_{timestamp}.json"
        )
    
    # Summary statistics
    print("\n" + "="*60)
    print("Summary Statistics")
    print("="*60)
    
    for split_name, results in all_results.items():
        errors = sum(1 for r in results if 'error' in r)
        success = len(results) - errors
        
        print(f"\n{split_name.upper()}:")
        print(f"  Total samples: {len(results)}")
        print(f"  Successful: {success}")
        print(f"  Errors: {errors}")
        
        if success > 0:
            avg_ref_len = sum(len(r['reference_caption'].split()) for r in results if 'error' not in r) / success
            avg_gen_len = sum(len(r['generated_caption'].split()) for r in results if 'error' not in r) / success
            print(f"  Avg reference length: {avg_ref_len:.1f} words")
            print(f"  Avg generated length: {avg_gen_len:.1f} words")
    
    print("\n✅ Baseline evaluation complete!")
    print(f"📁 Results saved in: {output_dir}")
    print("\nNext step: Run data augmentation with: python scripts/augment_data.py")


if __name__ == "__main__":
    main()
