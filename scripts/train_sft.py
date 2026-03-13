"""
Main Training Script for Qwen2-VL Meme Caption Fine-tuning
Stage 1: Supervised Fine-Tuning (SFT) with LoRA/QLoRA
"""
import os
import sys
import yaml
import argparse
from pathlib import Path
from datasets import load_from_disk

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.training.qwen2vl_wrapper import Qwen2VLLoRAWrapper
from src.training.sft_trainer import SFTTrainer, load_config_from_yaml

from dotenv import load_dotenv
load_dotenv()


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Train Qwen2-VL for meme captioning")
    
    parser.add_argument(
        '--model_config',
        type=str,
        default='./configs/model_config.yaml',
        help='Path to model configuration file'
    )
    
    parser.add_argument(
        '--training_config',
        type=str,
        default='./configs/training_config.yaml',
        help='Path to training configuration file'
    )
    
    parser.add_argument(
        '--data_path',
        type=str,
        default='./Data/processed/meme_captions',
        help='Path to processed dataset (or meme_captions_augmented for augmented data)'
    )
    
    parser.add_argument(
        '--use_augmented',
        action='store_true',
        help='Use augmented dataset instead of original'
    )
    
    parser.add_argument(
        '--resume_from',
        type=str,
        default=None,
        help='Path to checkpoint to resume training from'
    )
    
    return parser.parse_args()


def load_datasets(data_path):
    """Load train and validation datasets"""
    
    data_path = Path(data_path)
    
    print(f"📂 Loading datasets from: {data_path}")
    
    train_dataset = load_from_disk(str(data_path / "train"))
    eval_dataset = load_from_disk(str(data_path / "validation"))
    
    print(f"✅ Datasets loaded:")
    print(f"  Train: {len(train_dataset)} samples")
    print(f"  Validation: {len(eval_dataset)} samples")
    
    return train_dataset, eval_dataset


def main():
    args = parse_args()
    
    print("="*60)
    print("Qwen2-VL Meme Caption Fine-tuning")
    print("Stage 1: Supervised Fine-Tuning (SFT)")
    print("="*60)
    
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
    
    training_config = load_config_from_yaml(args.training_config)
    
    # Get prompt template
    prompt_template = full_config['prompts']['instruction_template'].strip()
    print(f"\n📝 Prompt template:")
    print(f"  '{prompt_template}'")
    
    # Load datasets
    train_dataset, eval_dataset = load_datasets(args.data_path)
    
    # Initialize model
    print(f"\n🤖 Initializing model...")
    model_wrapper = Qwen2VLLoRAWrapper(
        model_config=model_config['model'],
        lora_config=model_config['lora']
    )
    
    # Resume from checkpoint if specified
    if args.resume_from:
        print(f"\n📥 Resuming from checkpoint: {args.resume_from}")
        model_wrapper.load_adapter(args.resume_from)
    
    # Initialize trainer
    print(f"\n🏋️ Initializing trainer...")
    trainer = SFTTrainer(
        model_wrapper=model_wrapper,
        config=training_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        prompt_template=prompt_template
    )
    
    # Print training summary
    print("\n" + "="*60)
    print("Training Configuration Summary")
    print("="*60)
    print(f"Model: {model_config['model']['model_name']}")
    print(f"LoRA rank: {model_config['lora']['r']}")
    print(f"LoRA alpha: {model_config['lora']['lora_alpha']}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(eval_dataset)}")
    print(f"Epochs: {training_config.num_train_epochs}")
    print(f"Batch size: {training_config.per_device_train_batch_size}")
    print(f"Gradient accumulation: {training_config.gradient_accumulation_steps}")
    print(f"Effective batch size: {training_config.per_device_train_batch_size * training_config.gradient_accumulation_steps}")
    print(f"Learning rate: {training_config.learning_rate}")
    print(f"Warmup ratio: {training_config.warmup_ratio}")
    print(f"Early stopping patience: {training_config.early_stopping_patience}")
    print(f"Output dir: {training_config.output_dir}")
    print("="*60)
    
    # Confirm before starting
    response = input("\n▶️ Start training? [Y/n]: ")
    if response.lower() in ['n', 'no']:
        print("❌ Training cancelled")
        return
    
    # Start training
    try:
        trainer.train()
        
        print("\n" + "="*60)
        print("✅ Training completed successfully!")
        print("="*60)
        print(f"\n📁 Output directory: {training_config.output_dir}")
        print(f"📊 TensorBoard logs: {training_config.logging_dir}")
        print(f"🏆 Best model saved at: {training_config.output_dir}/checkpoint-best")
        
        print("\nNext steps:")
        print("  1. View training logs: tensorboard --logdir outputs/logs")
        print("  2. Evaluate model: python scripts/evaluate_model.py")
        print("  3. Deploy to HuggingFace Spaces")
        
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user")
        print(f"💾 Checkpoints saved in: {training_config.output_dir}")
        print("   You can resume with: python scripts/train_sft.py --resume_from <checkpoint_path>")
    
    except Exception as e:
        print(f"\n❌ Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        print(f"\n💾 Checkpoints (if any) saved in: {training_config.output_dir}")


if __name__ == "__main__":
    main()
