"""
Local GPU Training Script - Optimized for RTX 4060 8GB
Memory-efficient training with aggressive optimizations
"""
import os
import sys

# CRITICAL: Set these BEFORE importing torch to prevent parallel loading OOM
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"  # Helps with memory debugging

import yaml
import torch
import gc
from pathlib import Path
from datasets import load_from_disk

sys.path.append(str(Path(__file__).parent.parent))

from src.training.qwen2vl_wrapper import Qwen2VLLoRAWrapper
from src.training.sft_trainer import SFTTrainer, load_config_from_yaml
from dotenv import load_dotenv

load_dotenv()


def clear_memory():
    """Aggressively clear GPU memory"""
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def check_gpu_memory():
    """Check and report GPU memory usage"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        
        print(f"\n🔍 GPU Memory Status:")
        print(f"  Allocated: {allocated:.2f} GB")
        print(f"  Reserved:  {reserved:.2f} GB")
        print(f"  Total:     {total:.2f} GB")
        print(f"  Free:      {total - reserved:.2f} GB")
        
        return allocated, reserved, total
    return 0, 0, 0


def optimize_for_8gb():
    """Apply memory optimizations for 8GB GPU"""
    
    # Set memory optimization flags - aggressive settings for 8GB
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True,max_split_size_mb:128'
    
    # Limit memory allocator caching
    os.environ['PYTORCH_NO_CUDA_MEMORY_CACHING'] = '0'
    
    # Enable TF32 for faster training on Ampere+
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        
        # Set memory fraction (use 92% of GPU to leave buffer)
        torch.cuda.set_per_process_memory_fraction(0.92)
        
        # Clear any cached memory
        torch.cuda.empty_cache()
    
    print("✅ Memory optimizations applied")


def main():
    print("="*60)
    print("Local GPU Training - RTX 4060 8GB Optimized")
    print("="*60)
    
    # Check GPU
    if not torch.cuda.is_available():
        print("❌ No GPU detected! Training will be very slow on CPU.")
        response = input("Continue anyway? [y/N]: ")
        if response.lower() != 'y':
            return
    else:
        print(f"✅ GPU detected: {torch.cuda.get_device_name(0)}")
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"   Total memory: {gpu_mem:.2f} GB")
        
        if gpu_mem < 7.5:
            print(f"⚠️  Warning: Only {gpu_mem:.2f} GB VRAM detected")
            print("   Training might run out of memory. Consider:")
            print("   - Using smaller batch size")
            print("   - Reducing gradient accumulation")
            print("   - Training on fewer samples")
    
    # Apply optimizations
    optimize_for_8gb()
    clear_memory()
    
    # Load configurations
    print("\n⚙️ Loading configurations...")
    
    # Use local-optimized config
    config_file = 'configs/training_config_local_8gb.yaml'
    if not Path(config_file).exists():
        print(f"⚠️  {config_file} not found, using default config")
        config_file = 'configs/training_config.yaml'
    
    with open('configs/model_config.yaml', 'r') as f:
        model_config = yaml.safe_load(f)
    
    with open(config_file, 'r') as f:
        full_config = yaml.safe_load(f)
    
    training_config = load_config_from_yaml(config_file)
    prompt_template = full_config['prompts']['instruction_template'].strip()
    
    # Load datasets
    data_path = 'Data/processed/meme_captions'
    
    print(f"\n📂 Loading datasets from: {data_path}")
    train_dataset = load_from_disk(f"{data_path}/train")
    eval_dataset = load_from_disk(f"{data_path}/validation")
    
    print(f"  Train: {len(train_dataset)} samples")
    print(f"  Validation: {len(eval_dataset)} samples")
    
    # Check initial memory
    check_gpu_memory()
    
    # CRITICAL: Aggressively clear memory before model loading
    print("\n🧹 Clearing memory before model load...")
    for _ in range(3):  # Triple clear
        clear_memory()
    import time
    time.sleep(2)  # Let GPU fully release
    
    # Initialize model
    print(f"\n🤖 Initializing model with 4-bit QLoRA...")
    print("   ⚠️  This takes 5-10 minutes due to memory-safe loading")
    print("   Please be patient - this prevents OOM errors")
    
    # Flatten model config for wrapper - using 5GB GPU limit for safety
    flat_model_config = {
        'model_name': model_config['model']['name'],
        'load_in_4bit': True,  # Force 4-bit
        'bnb_4bit_quant_type': 'nf4',
        'bnb_4bit_use_double_quant': True,
        'torch_dtype': 'bfloat16',
        'gradient_checkpointing': True,
    }
    
    model_wrapper = Qwen2VLLoRAWrapper(
        model_config=flat_model_config,
        lora_config=model_config['model']['lora']
    )
    
    # Check memory after model loading
    print("\n📊 Memory after model loading:")
    allocated, reserved, total = check_gpu_memory()
    
    if reserved > 7.5:
        print("⚠️  WARNING: High memory usage detected!")
        print("   Consider using HuggingFace Spaces if training fails")
    
    # Initialize trainer
    print(f"\n🏋️ Initializing trainer...")
    trainer = SFTTrainer(
        model_wrapper=model_wrapper,
        config=training_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        prompt_template=prompt_template
    )
    
    # Training summary
    print("\n" + "="*60)
    print("Training Configuration Summary")
    print("="*60)
    print(f"Model: {model_config['model']['name']}")
    print(f"Quantization: 4-bit QLoRA")
    print(f"LoRA rank: {model_config['model']['lora']['r']}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(eval_dataset)}")
    print(f"Epochs: {training_config.num_train_epochs}")
    print(f"Batch size: {training_config.per_device_train_batch_size}")
    print(f"Gradient accumulation: {training_config.gradient_accumulation_steps}")
    print(f"Effective batch size: {training_config.per_device_train_batch_size * training_config.gradient_accumulation_steps}")
    print(f"Learning rate: {training_config.learning_rate}")
    print(f"Output dir: {training_config.output_dir}")
    
    # Estimate training time
    steps_per_epoch = len(train_dataset) // (
        training_config.per_device_train_batch_size * 
        training_config.gradient_accumulation_steps
    )
    total_steps = steps_per_epoch * training_config.num_train_epochs
    
    print(f"\n⏱️ Training estimates:")
    print(f"  Steps per epoch: {steps_per_epoch}")
    print(f"  Total steps: {total_steps}")
    print(f"  Estimated time: 6-8 hours")
    print("="*60)
    
    # Auto-start training (no confirmation needed)
    # Start training
    print("\n🚀 Starting training...")
    print("   Monitor with: tensorboard --logdir outputs/logs")
    print("   Press Ctrl+C to stop (checkpoint will be saved)\n")
    
    try:
        trainer.train()
        
        print("\n" + "="*60)
        print("✅ Training completed successfully!")
        print("="*60)
        print(f"\n📁 Output directory: {training_config.output_dir}")
        print(f"📊 TensorBoard logs: {training_config.logging_dir}")
        print(f"🏆 Best model saved at: {training_config.output_dir}/checkpoint-best")
        
        print("\nNext steps:")
        print("  1. Evaluate model: python scripts/evaluate_model.py --model_path outputs/qwen2vl_meme_sft/checkpoint-best")
        print("  2. View logs: tensorboard --logdir outputs/logs")
        
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user")
        print(f"💾 Checkpoints saved in: {training_config.output_dir}")
        print("   Resume with: python scripts/train_sft.py --resume_from <checkpoint_path>")
    
    except RuntimeError as e:
        if "out of memory" in str(e):
            print("\n❌ Out of Memory Error!")
            print("\n🔧 Try these solutions:")
            print("  1. Reduce gradient_accumulation_steps to 4")
            print("  2. Set per_device_eval_batch_size to 1")
            print("  3. Disable evaluation: eval_steps = 1000000")
            print("  4. Train on smaller dataset first")
            print("  5. Use HuggingFace Spaces with A10G GPU")
            
            # Clear memory
            clear_memory()
        else:
            raise
    
    except Exception as e:
        print(f"\n❌ Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        print(f"\n💾 Checkpoints (if any) saved in: {training_config.output_dir}")
    
    finally:
        # Final memory check
        print("\n📊 Final memory status:")
        check_gpu_memory()
        clear_memory()


if __name__ == "__main__":
    main()
