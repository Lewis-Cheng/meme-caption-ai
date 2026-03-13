"""
Supervised Fine-Tuning (SFT) Trainer for Qwen2-VL
Handles training loop, evaluation, and early stopping
"""
import os
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
from typing import Dict, Optional
from dataclasses import dataclass
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from transformers import get_scheduler
from datasets import load_from_disk


@dataclass
class TrainingConfig:
    """Training configuration"""
    output_dir: str
    logging_dir: str
    num_train_epochs: int
    per_device_train_batch_size: int
    per_device_eval_batch_size: int
    gradient_accumulation_steps: int
    learning_rate: float
    weight_decay: float
    lr_scheduler_type: str
    warmup_ratio: float
    logging_steps: int
    eval_steps: int
    save_steps: int
    save_total_limit: int
    early_stopping_patience: int
    early_stopping_threshold: float
    max_grad_norm: float
    seed: int


class EarlyStoppingCallback:
    """Early stopping to avoid overfitting"""
    
    def __init__(self, patience: int, threshold: float, mode: str = 'min'):
        """
        Args:
            patience: Number of evaluations to wait for improvement
            threshold: Minimum change to qualify as improvement
            mode: 'min' for loss, 'max' for accuracy
        """
        self.patience = patience
        self.threshold = threshold
        self.mode = mode
        self.best_value = float('inf') if mode == 'min' else float('-inf')
        self.counter = 0
        self.should_stop = False
    
    def __call__(self, current_value: float) -> bool:
        """
        Check if training should stop
        
        Returns:
            True if should stop, False otherwise
        """
        if self.mode == 'min':
            improved = (self.best_value - current_value) > self.threshold
        else:
            improved = (current_value - self.best_value) > self.threshold
        
        if improved:
            self.best_value = current_value
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                return True
        
        return False


class SFTTrainer:
    """Supervised Fine-Tuning Trainer"""
    
    def __init__(
        self,
        model_wrapper,
        config: TrainingConfig,
        train_dataset,
        eval_dataset,
        prompt_template: str
    ):
        """
        Initialize trainer
        
        Args:
            model_wrapper: Qwen2VLLoRAWrapper instance
            config: TrainingConfig
            train_dataset: Training dataset
            eval_dataset: Evaluation dataset
            prompt_template: Instruction prompt
        """
        self.model_wrapper = model_wrapper
        self.model = model_wrapper.model
        self.config = config
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.prompt_template = prompt_template
        
        # Set seed
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)
        
        # Create output directories
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        Path(config.logging_dir).mkdir(parents=True, exist_ok=True)
        
        # TensorBoard writer
        self.writer = SummaryWriter(log_dir=config.logging_dir)
        
        # Training state
        self.global_step = 0
        self.epoch = 0
        self.best_eval_loss = float('inf')
        
        # Early stopping
        self.early_stopping = EarlyStoppingCallback(
            patience=config.early_stopping_patience,
            threshold=config.early_stopping_threshold,
            mode='min'
        )
        
        # Setup optimizer and scheduler
        self._setup_training()
        
        print("✅ Trainer initialized")
    
    def _setup_training(self):
        """Setup optimizer and learning rate scheduler"""
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        
        # Calculate training steps
        steps_per_epoch = len(self.train_dataset) // (
            self.config.per_device_train_batch_size * 
            self.config.gradient_accumulation_steps
        )
        total_steps = steps_per_epoch * self.config.num_train_epochs
        warmup_steps = int(total_steps * self.config.warmup_ratio)
        
        # Scheduler
        self.scheduler = get_scheduler(
            self.config.lr_scheduler_type,
            optimizer=self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        print(f"📊 Training setup:")
        print(f"  Total steps: {total_steps}")
        print(f"  Steps per epoch: {steps_per_epoch}")
        print(f"  Warmup steps: {warmup_steps}")
    
    def _collate_fn(self, batch):
        """Collate function for DataLoader"""
        # Batch is list of dicts with 'image' and 'text'
        images = [item['image'] for item in batch]
        texts = [item['text'] for item in batch]
        
        batch_dict = {
            'image': images,
            'text': texts
        }
        
        # Prepare inputs using model wrapper
        inputs = self.model_wrapper.prepare_batch(batch_dict, self.prompt_template)
        
        # Create labels (same as input_ids, but mask padding)
        labels = inputs['input_ids'].clone()
        labels[labels == self.model_wrapper.tokenizer.pad_token_id] = -100
        inputs['labels'] = labels
        
        # Keep original data for humor evaluation
        inputs['original_images'] = batch_dict['image']
        inputs['original_texts'] = batch_dict['text']
        
        return inputs
    
    def train(self):
        """Main training loop"""
        
        print("\n" + "="*60)
        print("Starting Training")
        print("="*60)
        
        train_dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.config.per_device_train_batch_size,
            shuffle=True,
            collate_fn=self._collate_fn,
            num_workers=0  # Set to 0 for compatibility
        )
        
        self.model.train()
        
        for epoch in range(self.config.num_train_epochs):
            self.epoch = epoch
            
            print(f"\n📚 Epoch {epoch + 1}/{self.config.num_train_epochs}")
            
            epoch_loss = 0.0
            progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch + 1}")
            
            for step, batch in enumerate(progress_bar):
                # Move to device
                batch = {k: v.to(self.model.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # Forward pass
                outputs = self.model(**batch)
                loss = outputs.loss
                
                # Check if trainer has humor weighting method
                if hasattr(self, 'compute_humor_weighted_loss'):
                    loss = self.compute_humor_weighted_loss(batch, outputs)
                
                # Scale loss for gradient accumulation
                loss = loss / self.config.gradient_accumulation_steps
                loss.backward()
                
                epoch_loss += loss.item()
                
                # Update weights
                if (step + 1) % self.config.gradient_accumulation_steps == 0:
                    # Gradient clipping
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.max_grad_norm
                    )
                    
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()
                    
                    self.global_step += 1
                    
                    # Logging
                    if self.global_step % self.config.logging_steps == 0:
                        current_lr = self.scheduler.get_last_lr()[0]
                        self.writer.add_scalar('train/loss', loss.item() * self.config.gradient_accumulation_steps, self.global_step)
                        self.writer.add_scalar('train/learning_rate', current_lr, self.global_step)
                        
                        progress_bar.set_postfix({
                            'loss': f"{loss.item() * self.config.gradient_accumulation_steps:.4f}",
                            'lr': f"{current_lr:.2e}"
                        })
                    
                    # Evaluation
                    if self.global_step % self.config.eval_steps == 0:
                        eval_metrics = self.evaluate()
                        
                        # Log to TensorBoard
                        for key, value in eval_metrics.items():
                            self.writer.add_scalar(f'eval/{key}', value, self.global_step)
                        
                        # Early stopping check
                        if self.early_stopping(eval_metrics['loss']):
                            print(f"\n⚠️ Early stopping triggered at step {self.global_step}")
                            print(f"   Best eval loss: {self.early_stopping.best_value:.4f}")
                            return
                        
                        # Save checkpoint if best
                        if eval_metrics['loss'] < self.best_eval_loss:
                            self.best_eval_loss = eval_metrics['loss']
                            self.save_checkpoint('best')
                        
                        self.model.train()
                    
                    # Save checkpoint
                    if self.global_step % self.config.save_steps == 0:
                        self.save_checkpoint(f'step_{self.global_step}')
            
            # End of epoch
            avg_epoch_loss = epoch_loss / len(train_dataloader)
            print(f"\n✅ Epoch {epoch + 1} complete - Avg loss: {avg_epoch_loss:.4f}")
        
        print("\n" + "="*60)
        print("Training Complete!")
        print("="*60)
        
        # Final evaluation
        final_metrics = self.evaluate()
        print(f"\nFinal evaluation metrics:")
        for key, value in final_metrics.items():
            print(f"  {key}: {value:.4f}")
        
        # Save final model
        self.save_checkpoint('final')
    
    def evaluate(self) -> Dict[str, float]:
        """Evaluate on validation set"""
        
        print("\n📊 Running evaluation...")
        
        self.model.eval()
        
        eval_dataloader = DataLoader(
            self.eval_dataset,
            batch_size=self.config.per_device_eval_batch_size,
            shuffle=False,
            collate_fn=self._collate_fn,
            num_workers=0
        )
        
        total_loss = 0.0
        total_samples = 0
        
        with torch.no_grad():
            for batch in tqdm(eval_dataloader, desc="Evaluating"):
                batch = {k: v.to(self.model.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                outputs = self.model(**batch)
                loss = outputs.loss
                
                total_loss += loss.item() * batch['input_ids'].size(0)
                total_samples += batch['input_ids'].size(0)
        
        avg_loss = total_loss / total_samples
        perplexity = torch.exp(torch.tensor(avg_loss)).item()
        
        metrics = {
            'loss': avg_loss,
            'perplexity': perplexity
        }
        
        print(f"  Eval loss: {avg_loss:.4f}")
        print(f"  Perplexity: {perplexity:.2f}")
        
        return metrics
    
    def save_checkpoint(self, name: str):
        """Save model checkpoint"""
        
        checkpoint_dir = Path(self.config.output_dir) / f"checkpoint-{name}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        self.model_wrapper.save_model(str(checkpoint_dir))
        
        # Save training state
        state = {
            'global_step': self.global_step,
            'epoch': self.epoch,
            'best_eval_loss': self.best_eval_loss,
            'optimizer_state': self.optimizer.state_dict(),
            'scheduler_state': self.scheduler.state_dict(),
        }
        
        torch.save(state, checkpoint_dir / 'training_state.pt')
        
        print(f"💾 Checkpoint saved: {checkpoint_dir}")
        
        # Cleanup old checkpoints (keep only save_total_limit)
        self._cleanup_checkpoints()
    
    def _cleanup_checkpoints(self):
        """Keep only the N most recent checkpoints"""
        checkpoints = sorted(
            Path(self.config.output_dir).glob('checkpoint-step_*'),
            key=lambda x: int(x.name.split('_')[1])
        )
        
        # Keep best and final, cleanup others
        while len(checkpoints) > self.config.save_total_limit:
            oldest = checkpoints.pop(0)
            if 'best' not in oldest.name and 'final' not in oldest.name:
                print(f"🗑️ Removing old checkpoint: {oldest.name}")
                import shutil
                shutil.rmtree(oldest)


def load_config_from_yaml(config_path):
    """Load training config from YAML"""
    import yaml
    
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    training_config = config_dict['training']
    
    return TrainingConfig(
        output_dir=training_config['output_dir'],
        logging_dir=training_config['logging_dir'],
        num_train_epochs=training_config['num_train_epochs'],
        per_device_train_batch_size=training_config['per_device_train_batch_size'],
        per_device_eval_batch_size=training_config['per_device_eval_batch_size'],
        gradient_accumulation_steps=training_config['gradient_accumulation_steps'],
        learning_rate=training_config['learning_rate'],
        weight_decay=training_config['weight_decay'],
        lr_scheduler_type=training_config['lr_scheduler_type'],
        warmup_ratio=training_config['warmup_ratio'],
        logging_steps=training_config['logging_steps'],
        eval_steps=training_config['eval_steps'],
        save_steps=training_config['save_steps'],
        save_total_limit=training_config['save_total_limit'],
        early_stopping_patience=training_config['early_stopping_patience'],
        early_stopping_threshold=training_config['early_stopping_threshold'],
        max_grad_norm=training_config['max_grad_norm'],
        seed=training_config['seed']
    )
