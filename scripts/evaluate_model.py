"""
Comprehensive Evaluation Script
Computes multiple metrics: CLIP similarity, BLEU, ROUGE, diversity
"""
import os
import sys
import torch
import json
import numpy as np
import argparse
from pathlib import Path
from tqdm import tqdm
from collections import Counter
from datetime import datetime
from datasets import load_from_disk
from transformers import AutoTokenizer
import clip
from PIL import Image

sys.path.append(str(Path(__file__).parent.parent))

from src.training.qwen2vl_wrapper import Qwen2VLLoRAWrapper
from dotenv import load_dotenv
load_dotenv()

# Try to import evaluation metrics
try:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from rouge_score import rouge_scorer
    METRICS_AVAILABLE = True
except ImportError:
    print("⚠️ Warning: nltk or rouge-score not installed. Install with:")
    print("   pip install nltk rouge-score")
    METRICS_AVAILABLE = False


def load_clip_model():
    """Load CLIP model for image-text similarity"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    return model, preprocess, device


def compute_clip_similarity(clip_model, preprocess, device, images, texts):
    """Compute CLIP similarity between images and texts"""
    
    clip_model.eval()
    similarities = []
    
    with torch.no_grad():
        for image, text in zip(images, texts):
            # Preprocess image
            image_input = preprocess(image).unsqueeze(0).to(device)
            
            # Tokenize text
            text_input = clip.tokenize([text], truncate=True).to(device)
            
            # Get features
            image_features = clip_model.encode_image(image_input)
            text_features = clip_model.encode_text(text_input)
            
            # Normalize
            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            
            # Compute similarity
            similarity = (image_features @ text_features.T).item()
            similarities.append(similarity)
    
    return similarities


def compute_bleu(references, hypotheses):
    """Compute BLEU scores"""
    if not METRICS_AVAILABLE:
        return None
    
    smoothing = SmoothingFunction().method1
    bleu_scores = []
    
    for ref, hyp in zip(references, hypotheses):
        ref_tokens = ref.lower().split()
        hyp_tokens = hyp.lower().split()
        
        score = sentence_bleu(
            [ref_tokens],
            hyp_tokens,
            smoothing_function=smoothing
        )
        bleu_scores.append(score)
    
    return bleu_scores


def compute_rouge(references, hypotheses):
    """Compute ROUGE scores"""
    if not METRICS_AVAILABLE:
        return None
    
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    
    rouge1_scores = []
    rouge2_scores = []
    rougeL_scores = []
    
    for ref, hyp in zip(references, hypotheses):
        scores = scorer.score(ref, hyp)
        rouge1_scores.append(scores['rouge1'].fmeasure)
        rouge2_scores.append(scores['rouge2'].fmeasure)
        rougeL_scores.append(scores['rougeL'].fmeasure)
    
    return {
        'rouge1': rouge1_scores,
        'rouge2': rouge2_scores,
        'rougeL': rougeL_scores
    }


def compute_diversity_metrics(texts):
    """Compute diversity metrics: distinct-n, self-BLEU"""
    
    # Tokenize all texts
    all_tokens = [text.lower().split() for text in texts]
    
    # Distinct-1 and Distinct-2
    all_unigrams = []
    all_bigrams = []
    
    for tokens in all_tokens:
        all_unigrams.extend(tokens)
        all_bigrams.extend([' '.join(tokens[i:i+2]) for i in range(len(tokens)-1)])
    
    distinct_1 = len(set(all_unigrams)) / len(all_unigrams) if all_unigrams else 0
    distinct_2 = len(set(all_bigrams)) / len(all_bigrams) if all_bigrams else 0
    
    # Self-BLEU (average BLEU against all other sentences)
    self_bleu_scores = []
    
    if METRICS_AVAILABLE and len(texts) > 1:
        smoothing = SmoothingFunction().method1
        
        for i, hyp_tokens in enumerate(all_tokens):
            # Use all other sentences as references
            references = [tokens for j, tokens in enumerate(all_tokens) if j != i]
            
            if references:
                score = sentence_bleu(
                    references[:3],  # Use up to 3 references
                    hyp_tokens,
                    smoothing_function=smoothing
                )
                self_bleu_scores.append(score)
    
    return {
        'distinct_1': distinct_1,
        'distinct_2': distinct_2,
        'self_bleu': np.mean(self_bleu_scores) if self_bleu_scores else None,
        'vocab_size': len(set(all_unigrams)),
        'avg_length': np.mean([len(tokens) for tokens in all_tokens])
    }


def evaluate_model(model_wrapper, dataset, split_name, prompt_template, max_samples=None):
    """Generate and evaluate model outputs"""
    
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    
    print(f"\n🔬 Evaluating on {split_name} set ({len(dataset)} samples)...")
    
    generated_texts = []
    reference_texts = []
    images = []
    
    # Generate captions
    for idx, sample in enumerate(tqdm(dataset, desc="Generating")):
        try:
            generated = model_wrapper.generate(
                sample['image'],
                prompt_template,
                max_new_tokens=100,
                temperature=0.7,
                top_p=0.9
            )
            
            generated_texts.append(generated)
            reference_texts.append(sample['text'])
            images.append(sample['image'])
            
            # Print first 3 examples
            if idx < 3:
                print(f"\n--- Example {idx+1} ---")
                print(f"Reference: {sample['text']}")
                print(f"Generated: {generated}")
                
        except Exception as e:
            print(f"⚠️ Error on sample {idx}: {e}")
            generated_texts.append("[ERROR]")
            reference_texts.append(sample['text'])
            images.append(sample['image'])
    
    return generated_texts, reference_texts, images


def compute_all_metrics(generated_texts, reference_texts, images):
    """Compute all evaluation metrics"""
    
    print("\n📊 Computing metrics...")
    
    metrics = {}
    
    # 1. CLIP Similarity
    print("  Computing CLIP similarity...")
    clip_model, preprocess, device = load_clip_model()
    clip_scores = compute_clip_similarity(clip_model, preprocess, device, images, generated_texts)
    
    metrics['clip_similarity'] = {
        'mean': np.mean(clip_scores),
        'std': np.std(clip_scores),
        'min': np.min(clip_scores),
        'max': np.max(clip_scores)
    }
    
    # 2. BLEU
    if METRICS_AVAILABLE:
        print("  Computing BLEU...")
        bleu_scores = compute_bleu(reference_texts, generated_texts)
        metrics['bleu'] = {
            'mean': np.mean(bleu_scores),
            'std': np.std(bleu_scores)
        }
    
    # 3. ROUGE
    if METRICS_AVAILABLE:
        print("  Computing ROUGE...")
        rouge_scores = compute_rouge(reference_texts, generated_texts)
        metrics['rouge'] = {
            'rouge1': np.mean(rouge_scores['rouge1']),
            'rouge2': np.mean(rouge_scores['rouge2']),
            'rougeL': np.mean(rouge_scores['rougeL'])
        }
    
    # 4. Diversity
    print("  Computing diversity metrics...")
    diversity = compute_diversity_metrics(generated_texts)
    metrics['diversity'] = diversity
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate Qwen2-VL meme captioning model")
    
    parser.add_argument(
        '--model_path',
        type=str,
        required=True,
        help='Path to trained model checkpoint'
    )
    
    parser.add_argument(
        '--model_config',
        type=str,
        default='./configs/model_config.yaml',
        help='Path to model configuration'
    )
    
    parser.add_argument(
        '--data_path',
        type=str,
        default='./Data/processed/meme_captions',
        help='Path to dataset'
    )
    
    parser.add_argument(
        '--split',
        type=str,
        default='test',
        choices=['train', 'validation', 'test'],
        help='Dataset split to evaluate'
    )
    
    parser.add_argument(
        '--max_samples',
        type=int,
        default=None,
        help='Maximum samples to evaluate (None = all)'
    )
    
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./outputs/evaluation',
        help='Directory to save results'
    )
    
    args = parser.parse_args()
    
    print("="*60)
    print("Model Evaluation")
    print("="*60)
    
    # Load model
    print(f"\n🤖 Loading model from: {args.model_path}")
    
    import yaml
    with open(args.model_config, 'r') as f:
        model_config = yaml.safe_load(f)
    
    with open('./configs/training_config.yaml', 'r') as f:
        training_config = yaml.safe_load(f)
    
    prompt_template = training_config['prompts']['instruction_template'].strip()
    
    # Initialize base model
    model_wrapper = Qwen2VLLoRAWrapper(
        model_config=model_config['model'],
        lora_config=None  # Will load adapter separately
    )
    
    # Load trained adapter
    model_wrapper.load_adapter(args.model_path)
    
    # Load dataset
    dataset = load_from_disk(str(Path(args.data_path) / args.split))
    
    # Generate and evaluate
    generated_texts, reference_texts, images = evaluate_model(
        model_wrapper,
        dataset,
        args.split,
        prompt_template,
        args.max_samples
    )
    
    # Compute metrics
    metrics = compute_all_metrics(generated_texts, reference_texts, images)
    
    # Print results
    print("\n" + "="*60)
    print("Evaluation Results")
    print("="*60)
    
    print("\n📊 CLIP Similarity (Image-Text Relevance):")
    print(f"  Mean: {metrics['clip_similarity']['mean']:.4f}")
    print(f"  Std:  {metrics['clip_similarity']['std']:.4f}")
    print(f"  Range: [{metrics['clip_similarity']['min']:.4f}, {metrics['clip_similarity']['max']:.4f}]")
    
    if 'bleu' in metrics:
        print("\n📝 BLEU Score (Caption Similarity to Reference):")
        print(f"  Mean: {metrics['bleu']['mean']:.4f}")
    
    if 'rouge' in metrics:
        print("\n📝 ROUGE Scores:")
        print(f"  ROUGE-1: {metrics['rouge']['rouge1']:.4f}")
        print(f"  ROUGE-2: {metrics['rouge']['rouge2']:.4f}")
        print(f"  ROUGE-L: {metrics['rouge']['rougeL']:.4f}")
    
    print("\n🎨 Diversity Metrics:")
    print(f"  Distinct-1: {metrics['diversity']['distinct_1']:.4f}")
    print(f"  Distinct-2: {metrics['diversity']['distinct_2']:.4f}")
    if metrics['diversity']['self_bleu']:
        print(f"  Self-BLEU: {metrics['diversity']['self_bleu']:.4f} (lower = more diverse)")
    print(f"  Vocab size: {metrics['diversity']['vocab_size']}")
    print(f"  Avg length: {metrics['diversity']['avg_length']:.1f} words")
    
    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = output_dir / f"evaluation_{args.split}_{timestamp}.json"
    
    results = {
        'model_path': args.model_path,
        'dataset_split': args.split,
        'num_samples': len(generated_texts),
        'metrics': metrics,
        'examples': [
            {
                'reference': ref,
                'generated': gen
            }
            for ref, gen in zip(reference_texts[:10], generated_texts[:10])
        ]
    }
    
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    
    print(f"\n💾 Results saved to: {results_file}")
    print("\n✅ Evaluation complete!")


if __name__ == "__main__":
    main()
