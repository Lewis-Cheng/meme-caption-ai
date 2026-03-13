"""
Qwen2-VL Fine-tuning for Humor Caption Generation
Training script with integrated humor scoring
"""
import os
import sys
import yaml
import json
import torch
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
from datasets import load_from_disk
from torch.utils.tensorboard import SummaryWriter

sys.path.append(str(Path(__file__).parent.parent))

from src.training.qwen2vl_wrapper import Qwen2VLLoRAWrapper
from src.training.sft_trainer import SFTTrainer, load_config_from_yaml
from src.evaluation.humor_scorer import HumorScorer

from dotenv import load_dotenv
load_dotenv()


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Train Qwen2-VL-7B for humorous meme caption generation"
    )
    
    parser.add_argument(
        '--model_config',
        type=str,
        default='./configs/model_config.yaml',
        help='Path to model configuration file'
    )
    
    parser.add_argument(
        '--training_config',
        type=str,
        default='./configs/training_config_qwen2_7b_humor.yaml',
        help='Path to training configuration file'
    )
    
    parser.add_argument(
        '--data_path',
        type=str,
        default='./Data/processed/meme_captions',
        help='Path to processed dataset'
    )
    
    parser.add_argument(
        '--use_augmented',
        action='store_true',
        help='Use augmented dataset'
    )
    
    parser.add_argument(
        '--resume_from',
        type=str,
        default=None,
        help='Path to checkpoint to resume from'
    )
    
    parser.add_argument(
        '--eval_only',
        action='store_true',
        help='Run evaluation only (no training)'
    )
    
    parser.add_argument(
        '--humor_eval_samples',
        type=int,
        default=50,
        help='Number of samples to evaluate humor on'
    )
    
    return parser.parse_args()


class HumorAwareTrainer(SFTTrainer):
    """
    Extended trainer with humor-aware evaluation AND humor-weighted training loss
    """
    
    def __init__(self, *args, humor_scorer=None, humor_weight=0.3, **kwargs):
        super().__init__(*args, **kwargs)
        self.humor_scorer = humor_scorer or HumorScorer()
        self.humor_history = []
        self.humor_weight = humor_weight  # Weight for humor loss component
        self.reference_captions = {}  # Cache reference captions for training
        
    def compute_humor_weighted_loss(self, batch, outputs):
        """
        Compute loss with humor scoring as additional signal
        
        Standard loss + humor_weight * (1 - humor_score)
        This encourages the model to generate more humorous captions
        """
        base_loss = outputs.loss
        
        # Every N steps, compute humor-aware loss
        if self.global_step % 10 == 0:  # Compute humor every 10 steps
            # Compute humor score (no gradient needed for this part)
            with torch.no_grad():
                # Generate captions for batch
                generated_captions = []
                reference_captions = []
                
                # Get original data from batch
                images = batch.get('original_images', [])
                texts = batch.get('original_texts', [])
                
                if not images or not texts:
                    # If no original data, skip humor computation
                    return outputs.loss
                
                for idx in range(len(images)):
                    try:
                        # Get reference
                        ref = texts[idx] if idx < len(texts) else ""
                        reference_captions.append(ref)
                        
                        # Generate (quick, greedy)
                        generated = self.model_wrapper.generate(
                            image=images[idx],
                            prompt=self.prompt_template,
                            max_new_tokens=50,
                            temperature=0.7,
                            do_sample=False  # Greedy for speed
                        )
                        generated_captions.append(generated)
                    except:
                        generated_captions.append("")
                
                # Score humor
                if generated_captions:
                    humor_scores = self.humor_scorer.batch_score(
                        captions=generated_captions,
                        reference_captions=reference_captions
                    )
                    
                    # Average humor score (use 'humor_score' key)
                    avg_humor = np.mean([s['humor_score'] for s in humor_scores])
                    
                    # Compute humor multiplier: weight loss more when humor is low
                    # If humor is low (e.g., 0.2), multiplier = 1 + 0.6*(1-0.2) = 1.48
                    # If humor is high (e.g., 0.8), multiplier = 1 + 0.6*(1-0.8) = 1.12
                    humor_multiplier = 1.0 + self.humor_weight * (1.0 - avg_humor)
                    
                    # Log it
                    self.writer.add_scalar('train/humor_score', avg_humor, self.global_step)
                    self.writer.add_scalar('train/humor_multiplier', humor_multiplier, self.global_step)
            
            # Apply humor multiplier to loss (OUTSIDE no_grad to keep gradients)
            if 'humor_multiplier' in locals():
                weighted_loss = base_loss * humor_multiplier
                return weighted_loss
        
        return base_loss
    
    def evaluate_with_humor(self, num_samples=50):
        """
        Evaluate model with humor scoring
        
        Returns:
            dict: Evaluation metrics including humor scores
        """
        print(f"\n🎭 Running humor-aware evaluation on {num_samples} samples...")
        
        # Get a subset of validation data
        eval_subset = self.eval_dataset.select(
            range(min(num_samples, len(self.eval_dataset)))
        )
        
        # Generate captions
        generated_captions = []
        reference_captions = []
        images = []
        
        self.model_wrapper.model.eval()
        
        with torch.no_grad():
            for idx, sample in enumerate(tqdm(eval_subset, desc="Generating")):
                # Prepare input
                image = sample['image']
                reference = sample['text']
                
                # Generate caption
                try:
                    generated = self.model_wrapper.generate(
                        image=image,
                        prompt=self.prompt_template,
                        max_new_tokens=100,
                        temperature=0.9,
                        top_p=0.92
                    )
                    
                    generated_captions.append(generated)
                    reference_captions.append(reference)
                    images.append(image)
                    
                except Exception as e:
                    print(f"Error generating caption for sample {idx}: {e}")
                    continue
        
        # Score humor
        print("📊 Computing humor scores...")
        humor_scores = self.humor_scorer.batch_score(
            captions=generated_captions,
            reference_captions=reference_captions
        )
        
        # Compute average metrics
        avg_humor_metrics = self.humor_scorer.get_average_scores(humor_scores)
        
        # Print examples
        print("\n" + "="*70)
        print("Example Generations:")
        print("="*70)
        
        for i in range(min(5, len(generated_captions))):
            print(f"\n[Example {i+1}]")
            print(f"Reference:  {reference_captions[i]}")
            print(f"Generated:  {generated_captions[i]}")
            print(f"Humor Score: {humor_scores[i]['humor_score']:.3f}")
            print(f"  Format: {humor_scores[i]['format_score']:.2f} | "
                  f"Sentiment: {humor_scores[i]['sentiment_score']:.2f} | "
                  f"Surprise: {humor_scores[i]['surprise_score']:.2f}")
        
        print("\n" + "="*70)
        print("Average Humor Metrics:")
        print("="*70)
        for key, value in avg_humor_metrics.items():
            print(f"  {key}: {value:.4f}")
        print("="*70)
        
        return {
            'avg_humor_metrics': avg_humor_metrics,
            'individual_scores': humor_scores,
            'generated_captions': generated_captions,
            'reference_captions': reference_captions
        }


def load_datasets(data_path):
    """Load train and validation datasets"""
    data_path = Path(data_path)
    
    print(f"📂 Loading datasets from: {data_path}")
    
    train_dataset = load_from_disk(str(data_path / "train"))
    eval_dataset = load_from_disk(str(data_path / "validation"))
    
    print(f"✅ Datasets loaded:")
    print(f"  Train: {len(train_dataset)} samples")
    print(f"  Validation: {len(eval_dataset)} samples")
    
    # Show sample
    print(f"\n📋 Sample data:")
    sample = train_dataset[0]
    print(f"  Keys: {list(sample.keys())}")
    if 'text' in sample:
        print(f"  Sample caption: {sample['text'][:100]}...")
    
    return train_dataset, eval_dataset


def save_humor_metrics(metrics, output_path):
    """Save humor evaluation metrics to file"""
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = output_path / f"humor_metrics_{timestamp}.json"
    
    # Convert numpy types to Python types for JSON serialization
    def convert_to_python_types(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer,)):
            return int(obj)
        elif isinstance(obj, (np.floating,)):
            return float(obj)
        elif isinstance(obj, dict):
            return {key: convert_to_python_types(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_python_types(item) for item in obj]
        return obj
    
    metrics_serializable = convert_to_python_types(metrics)
    
    with open(filename, 'w') as f:
        json.dump(metrics_serializable, f, indent=2)
    
    print(f"💾 Humor metrics saved to: {filename}")
    return filename


def evaluate_model_humor(model_wrapper, eval_dataset, prompt_template, humor_scorer, num_samples=50):
    """
    Standalone function to evaluate model humor without trainer
    """
    import random
    from tqdm import tqdm
    
    # Sample from eval dataset
    indices = random.sample(range(len(eval_dataset)), min(num_samples, len(eval_dataset)))
    
    results = {
        'generated_captions': [],
        'reference_captions': [],
        'humor_scores': [],
        'component_scores': [],
        'errors': []
    }
    
    print(f"\n🎭 Generating captions for {len(indices)} samples...")
    model_wrapper.model.eval()
    
    for idx in tqdm(indices, desc="Generating"):
        try:
            sample = eval_dataset[idx]
            image = sample['image']
            reference = sample['text']
            
            # Generate caption
            generated = model_wrapper.generate(
                image=image,
                prompt=prompt_template,
                max_new_tokens=128,
                temperature=0.7,
                top_p=0.9
            )
            
            results['generated_captions'].append(generated)
            results['reference_captions'].append(reference)
            
        except Exception as e:
            results['errors'].append(f"Error on sample {idx}: {str(e)}")
    
    # Score humor
    if results['generated_captions']:
        print("\n📊 Computing humor scores...")
        for caption in results['generated_captions']:
            try:
                score_dict = humor_scorer.score(caption)
                results['humor_scores'].append(score_dict['overall_score'])
                results['component_scores'].append(score_dict)
            except:
                results['humor_scores'].append(0.0)
                results['component_scores'].append({})
    
    # Compute average scores
    if results['humor_scores']:
        results['avg_humor_score'] = float(np.mean(results['humor_scores']))
        
        # Average component scores
        avg_components = {}
        if results['component_scores']:
            first_score = results['component_scores'][0]
            for key in first_score.keys():
                if key != 'overall_score':
                    values = [s.get(key, 0) for s in results['component_scores']]
                    avg_components[key] = float(np.mean(values))
        results['avg_component_scores'] = avg_components
    
    # Print results
    print("\n" + "="*70)
    print("Example Generations:")
    print("="*70)
    for i in range(min(3, len(results['generated_captions']))):
        print(f"\nSample {i+1}:")
        print(f"  Reference: {results['reference_captions'][i][:100]}")
        print(f"  Generated: {results['generated_captions'][i]}")
        if i < len(results['humor_scores']):
            print(f"  Humor Score: {results['humor_scores'][i]:.3f}")
    print("="*70)
    
    print("\n" + "="*70)
    print("Average Humor Metrics:")
    print("="*70)
    if 'avg_humor_score' in results:
        print(f"Overall Humor Score: {results['avg_humor_score']:.3f}")
        if results['avg_component_scores']:
            for comp, score in results['avg_component_scores'].items():
                print(f"  {comp}: {score:.3f}")
    print("="*70)
    
    return results


def main():
    args = parse_args()
    
    print("="*70)
    print("🎭 Qwen2-VL-7B Humor Caption Fine-tuning")
    print("   Training for Funny Text Narration Generation")
    print("="*70)
    
    # Use augmented data if requested
    if args.use_augmented:
        args.data_path = args.data_path.replace('meme_captions', 'meme_captions_augmented')
        print(f"📌 Using augmented dataset: {args.data_path}")
    
    # Load configurations
    print(f"\n⚙️ Loading configurations...")
    print(f"  Model config: {args.model_config}")
    print(f"  Training config: {args.training_config}")
    
    with open(args.model_config, 'r') as f:
        model_config = yaml.safe_load(f)
    
    with open(args.training_config, 'r') as f:
        full_config = yaml.safe_load(f)
    
    # Update model name to Qwen2-VL-7B if needed
    if 'model' in full_config and 'model_name' in full_config['model']:
        model_config['model']['model_name'] = full_config['model']['model_name']
    
    # Get prompt template
    prompt_template = full_config['prompts']['instruction_template'].strip()
    print(f"\n📝 Prompt template:")
    print(f"  '{prompt_template[:100]}...'")
    
    # Load datasets
    train_dataset, eval_dataset = load_datasets(args.data_path)
    
    # Initialize humor scorer
    print(f"\n🎭 Initializing humor scorer...")
    humor_scorer = HumorScorer()
    
    # Initialize model
    print(f"\n🤖 Initializing Qwen2-VL-7B model...")
    print(f"  Model: {model_config['model']['model_name']}")
    print(f"  Quantization: {'4-bit' if model_config['model']['quantization']['load_in_4bit'] else 'Full'}")
    
    model_wrapper = Qwen2VLLoRAWrapper(
        model_config=model_config['model'],
        lora_config=model_config['model']['lora']
    )
    
    # Resume from checkpoint if specified
    if args.resume_from:
        print(f"\n📥 Resuming from checkpoint: {args.resume_from}")
        model_wrapper.load_adapter(args.resume_from)
    
    # Load training config
    training_config = load_config_from_yaml(args.training_config)
    
    # Extract humor weight from config
    humor_weight = 0.3  # Default
    if 'humor_evaluation' in full_config and full_config['humor_evaluation'].get('enabled', False):
        humor_weight = full_config['humor_evaluation'].get('humor_loss_weight', 0.3)
        print(f"\n🎯 Humor loss weight: {humor_weight} (Higher = more focus on being funny)")
    
    # If eval-only mode, run evaluation without initializing trainer
    if args.eval_only:
        print("\n📊 Running evaluation only (no training)...")
        print("\n🎭 Running humor-aware evaluation...")
        
        # Create humor scorer if not already created
        if humor_scorer is None:
            humor_scorer = HumorScorer()
        
        # Run evaluation
        eval_results = evaluate_model_humor(
            model_wrapper=model_wrapper,
            eval_dataset=eval_dataset,
            prompt_template=prompt_template,
            humor_scorer=humor_scorer,
            num_samples=args.humor_eval_samples
        )
        
        # Save results
        output_path = Path(training_config.output_dir) / "evaluation"
        save_humor_metrics(eval_results, output_path)
        
        print("\n✅ Evaluation complete!")
        return
    
    # Initialize humor-aware trainer for training
    print(f"\n🏋️ Initializing humor-aware trainer...")
    trainer = HumorAwareTrainer(
        model_wrapper=model_wrapper,
        config=training_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        prompt_template=prompt_template,
        humor_scorer=humor_scorer,
        humor_weight=humor_weight  # Pass humor weight to trainer
    )
    
    # Print training summary
    print("\n" + "="*70)
    print("Training Configuration Summary")
    print("="*70)
    print(f"Model: {model_config['model']['model_name']}")
    print(f"LoRA rank: {model_config['model']['lora']['r']}")
    print(f"LoRA alpha: {model_config['model']['lora']['lora_alpha']}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(eval_dataset)}")
    print(f"Epochs: {training_config.num_train_epochs}")
    print(f"Batch size: {training_config.per_device_train_batch_size}")
    print(f"Gradient accumulation: {training_config.gradient_accumulation_steps}")
    print(f"Effective batch size: {training_config.per_device_train_batch_size * training_config.gradient_accumulation_steps}")
    print(f"Learning rate: {training_config.learning_rate}")
    print(f"Output dir: {training_config.output_dir}")
    print(f"Humor evaluation: ENABLED ✅")
    print(f"Humor loss weight: {humor_weight} (impacts training)")
    print("="*70)
    
    # Auto-start training (no interactive prompt)
    print("\n🚀 Starting training...")
    
    # Start training
    try:
        trainer.train()
        
        print("\n" + "="*70)
        print("✅ Training completed successfully!")
        print("="*70)
        
        # Run final humor evaluation
        print("\n🎭 Running final humor evaluation...")
        final_eval = trainer.evaluate_with_humor(num_samples=args.humor_eval_samples)
        
        # Save final metrics
        output_path = Path(training_config.output_dir) / "evaluation"
        save_humor_metrics(final_eval, output_path)
        
        print(f"\n📁 Output directory: {training_config.output_dir}")
        print(f"📊 TensorBoard logs: {training_config.logging_dir}")
        print(f"🏆 Best model saved at: {training_config.output_dir}/checkpoint-best")
        
        print("\n📋 Next steps:")
        print("  1. View training logs: tensorboard --logdir outputs/logs")
        print("  2. Test inference: python scripts/inference_humor.py")
        print("  3. Generate captions: python scripts/generate_humor_captions.py")
        
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user")
        print(f"💾 Checkpoints saved in: {training_config.output_dir}")
        print(f"   Resume with: python scripts/train_humor.py --resume_from <checkpoint_path>")
        
        # Still run evaluation on current model
        print("\n🎭 Running evaluation on current model state...")
        try:
            eval_results = trainer.evaluate_with_humor(num_samples=args.humor_eval_samples)
            output_path = Path(training_config.output_dir) / "evaluation"
            save_humor_metrics(eval_results, output_path)
        except:
            print("⚠️ Could not complete evaluation")
    
    except Exception as e:
        print(f"\n❌ Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        print(f"\n💾 Checkpoints (if any) saved in: {training_config.output_dir}")


if __name__ == "__main__":
    main()
