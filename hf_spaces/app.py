"""
HuggingFace Spaces Training App
Optimized for 25-minute daily GPU sessions with aggressive checkpointing
"""
import os
import sys
import gradio as gr
import torch
import yaml
import json
from pathlib import Path
from datetime import datetime
import time
import threading

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.training.qwen2vl_wrapper import Qwen2VLLoRAWrapper
from src.training.sft_trainer import SFTTrainer, load_config_from_yaml
from datasets import load_from_disk

# Global training state
training_state = {
    'is_training': False,
    'current_step': 0,
    'total_steps': 0,
    'current_loss': 0.0,
    'status': 'Ready',
    'time_remaining': 0,
    'trainer': None
}


class TimeLimitedTrainer(SFTTrainer):
    """Extended trainer with time limits and frequent checkpointing"""
    
    def __init__(self, *args, time_limit_minutes=20, **kwargs):
        super().__init__(*args, **kwargs)
        self.time_limit_minutes = time_limit_minutes
        self.start_time = None
        self.should_stop = False
        
    def train(self):
        """Training with time limit"""
        self.start_time = time.time()
        
        print(f"\n⏱️ Time-limited training: {self.time_limit_minutes} minutes")
        print("="*60)
        
        train_dataloader = self._create_dataloader(self.train_dataset, shuffle=True)
        
        self.model.train()
        
        for epoch in range(self.config.num_train_epochs):
            if self.should_stop or self._time_exceeded():
                break
                
            self.epoch = epoch
            print(f"\n📚 Epoch {epoch + 1}/{self.config.num_train_epochs}")
            
            for step, batch in enumerate(train_dataloader):
                # Check time limit before each step
                if self._time_exceeded():
                    print(f"\n⏱️ Time limit reached! Saving checkpoint...")
                    self.save_checkpoint(f'time_limit_step_{self.global_step}')
                    self.should_stop = True
                    break
                
                # Move to device
                batch = {k: v.to(self.model.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # Forward pass
                outputs = self.model(**batch)
                loss = outputs.loss
                loss = loss / self.config.gradient_accumulation_steps
                loss.backward()
                
                training_state['current_loss'] = loss.item() * self.config.gradient_accumulation_steps
                training_state['current_step'] = self.global_step
                
                # Update weights
                if (step + 1) % self.config.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.max_grad_norm
                    )
                    
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()
                    
                    self.global_step += 1
                    
                    # Update time remaining
                    elapsed = (time.time() - self.start_time) / 60
                    training_state['time_remaining'] = max(0, self.time_limit_minutes - elapsed)
                    
                    # Logging
                    if self.global_step % self.config.logging_steps == 0:
                        current_lr = self.scheduler.get_last_lr()[0]
                        self.writer.add_scalar('train/loss', loss.item() * self.config.gradient_accumulation_steps, self.global_step)
                        self.writer.add_scalar('train/learning_rate', current_lr, self.global_step)
                        
                        print(f"Step {self.global_step}: loss={loss.item() * self.config.gradient_accumulation_steps:.4f}, "
                              f"lr={current_lr:.2e}, time_left={training_state['time_remaining']:.1f}min")
                    
                    # Evaluation (less frequent)
                    if self.global_step % self.config.eval_steps == 0:
                        eval_metrics = self.evaluate()
                        
                        for key, value in eval_metrics.items():
                            self.writer.add_scalar(f'eval/{key}', value, self.global_step)
                        
                        if self.early_stopping(eval_metrics['loss']):
                            print(f"\n⚠️ Early stopping triggered at step {self.global_step}")
                            self.save_checkpoint('early_stop')
                            return
                        
                        if eval_metrics['loss'] < self.best_eval_loss:
                            self.best_eval_loss = eval_metrics['loss']
                            self.save_checkpoint('best')
                        
                        self.model.train()
                    
                    # Frequent checkpointing (every 20 steps for 25-min sessions)
                    if self.global_step % 20 == 0:
                        self.save_checkpoint(f'autosave_step_{self.global_step}')
            
            if self.should_stop:
                break
        
        # Save final checkpoint
        if not self.should_stop:
            print("\n✅ Training session complete!")
            self.save_checkpoint('session_end')
        
        return self.global_step
    
    def _time_exceeded(self):
        """Check if time limit is exceeded"""
        if self.start_time is None:
            return False
        elapsed_minutes = (time.time() - self.start_time) / 60
        return elapsed_minutes >= self.time_limit_minutes
    
    def _create_dataloader(self, dataset, shuffle=False):
        """Create dataloader"""
        from torch.utils.data import DataLoader
        return DataLoader(
            dataset,
            batch_size=self.config.per_device_train_batch_size,
            shuffle=shuffle,
            collate_fn=self._collate_fn,
            num_workers=0
        )


def load_or_create_trainer(resume_from=None, use_augmented=False):
    """Load trainer, resuming from checkpoint if available"""
    
    print("⚙️ Loading configuration...")
    
    with open('configs/model_config.yaml', 'r') as f:
        model_config = yaml.safe_load(f)
    
    with open('configs/training_config.yaml', 'r') as f:
        full_config = yaml.safe_load(f)
    
    training_config = load_config_from_yaml('configs/training_config.yaml')
    prompt_template = full_config['prompts']['instruction_template'].strip()
    
    # Load datasets
    data_path = 'Data/processed/meme_captions_augmented' if use_augmented else 'Data/processed/meme_captions'
    
    if not Path(data_path).exists():
        print(f"⚠️ Augmented data not found, using original dataset")
        data_path = 'Data/processed/meme_captions'
    
    print(f"📂 Loading datasets from: {data_path}")
    train_dataset = load_from_disk(f"{data_path}/train")
    eval_dataset = load_from_disk(f"{data_path}/validation")
    
    print(f"  Train: {len(train_dataset)} samples")
    print(f"  Validation: {len(eval_dataset)} samples")
    
    # Initialize model
    print("🤖 Initializing model...")
    model_wrapper = Qwen2VLLoRAWrapper(
        model_config=model_config['model'],
        lora_config=model_config['lora']
    )
    
    # Resume from checkpoint if specified
    if resume_from and Path(resume_from).exists():
        print(f"📥 Resuming from checkpoint: {resume_from}")
        model_wrapper.load_adapter(resume_from)
    
    # Create trainer with 20-minute time limit (leave 5 min buffer)
    print("🏋️ Creating time-limited trainer...")
    trainer = TimeLimitedTrainer(
        model_wrapper=model_wrapper,
        config=training_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        prompt_template=prompt_template,
        time_limit_minutes=20  # 20 min training, 5 min buffer
    )
    
    return trainer


def find_latest_checkpoint():
    """Find the most recent checkpoint"""
    checkpoint_dir = Path("outputs/qwen2vl_meme_sft")
    
    if not checkpoint_dir.exists():
        return None
    
    # Look for autosave checkpoints
    checkpoints = sorted(
        checkpoint_dir.glob("checkpoint-autosave_step_*"),
        key=lambda x: int(x.name.split('_')[-1]),
        reverse=True
    )
    
    if checkpoints:
        return str(checkpoints[0])
    
    # Look for other checkpoints
    other_checkpoints = [
        checkpoint_dir / "checkpoint-best",
        checkpoint_dir / "checkpoint-session_end",
    ]
    
    for ckpt in other_checkpoints:
        if ckpt.exists():
            return str(ckpt)
    
    return None


def train_model(resume_from_latest, use_augmented, time_limit):
    """Training function for Gradio"""
    
    if training_state['is_training']:
        return "⚠️ Training already in progress!"
    
    training_state['is_training'] = True
    training_state['status'] = 'Initializing...'
    
    try:
        # Find checkpoint if resuming
        checkpoint = None
        if resume_from_latest:
            checkpoint = find_latest_checkpoint()
            if checkpoint:
                yield f"📥 Found checkpoint: {checkpoint}\n"
            else:
                yield "ℹ️ No checkpoint found, starting from scratch\n"
        
        yield "⚙️ Loading trainer...\n"
        
        trainer = load_or_create_trainer(
            resume_from=checkpoint,
            use_augmented=use_augmented
        )
        
        trainer.time_limit_minutes = time_limit
        training_state['trainer'] = trainer
        
        yield f"\n{'='*60}\n"
        yield f"🚀 Starting training session ({time_limit} minutes)\n"
        yield f"{'='*60}\n\n"
        
        # Start training
        training_state['status'] = 'Training...'
        final_step = trainer.train()
        
        yield f"\n{'='*60}\n"
        yield f"✅ Training session complete!\n"
        yield f"   Final step: {final_step}\n"
        yield f"   Best eval loss: {trainer.best_eval_loss:.4f}\n"
        yield f"   Checkpoints saved in: outputs/qwen2vl_meme_sft/\n"
        yield f"{'='*60}\n"
        
        training_state['status'] = 'Complete'
        
    except Exception as e:
        error_msg = f"\n❌ Error during training: {str(e)}\n"
        yield error_msg
        import traceback
        yield traceback.format_exc()
        training_state['status'] = 'Error'
    
    finally:
        training_state['is_training'] = False


def get_training_status():
    """Get current training status"""
    if not training_state['is_training']:
        return "Status: Ready"
    
    return (f"Status: {training_state['status']}\n"
            f"Step: {training_state['current_step']}\n"
            f"Loss: {training_state['current_loss']:.4f}\n"
            f"Time remaining: {training_state['time_remaining']:.1f} min")


def list_checkpoints():
    """List all available checkpoints"""
    checkpoint_dir = Path("outputs/qwen2vl_meme_sft")
    
    if not checkpoint_dir.exists():
        return "No checkpoints found"
    
    checkpoints = list(checkpoint_dir.glob("checkpoint-*"))
    
    if not checkpoints:
        return "No checkpoints found"
    
    output = "📁 Available Checkpoints:\n\n"
    for ckpt in sorted(checkpoints, key=lambda x: x.stat().st_mtime, reverse=True):
        size_mb = sum(f.stat().st_size for f in ckpt.rglob('*') if f.is_file()) / (1024 * 1024)
        mtime = datetime.fromtimestamp(ckpt.stat().st_mtime)
        output += f"• {ckpt.name}\n  Size: {size_mb:.1f} MB, Modified: {mtime.strftime('%Y-%m-%d %H:%M')}\n\n"
    
    return output


# Gradio Interface
with gr.Blocks(title="Meme Caption AI - Training") as demo:
    gr.Markdown("""
    # 🎓 Meme Caption AI - Training Interface
    
    **⏱️ HuggingFace Spaces GPU Limit: 25 minutes/day**
    
    This interface is optimized for short training sessions with automatic checkpointing every 20 steps.
    You can resume training across multiple days.
    """)
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 🎛️ Training Configuration")
            
            resume_checkbox = gr.Checkbox(
                label="Resume from latest checkpoint",
                value=True,
                info="Automatically find and resume from most recent checkpoint"
            )
            
            augmented_checkbox = gr.Checkbox(
                label="Use augmented dataset",
                value=True,
                info="Train on augmented data (~3x more samples)"
            )
            
            time_slider = gr.Slider(
                minimum=5,
                maximum=20,
                value=20,
                step=1,
                label="Training time limit (minutes)",
                info="Leave 5 min buffer for saving"
            )
            
            train_button = gr.Button("🚀 Start Training Session", variant="primary", size="lg")
            
            gr.Markdown("### 📊 Training Status")
            status_text = gr.Textbox(
                label="Current Status",
                value="Ready",
                interactive=False,
                lines=5
            )
            
            refresh_button = gr.Button("🔄 Refresh Status")
            
        with gr.Column():
            gr.Markdown("### 📝 Training Log")
            log_output = gr.Textbox(
                label="Training Output",
                lines=20,
                max_lines=30,
                interactive=False
            )
            
            gr.Markdown("### 💾 Checkpoints")
            checkpoint_list = gr.Textbox(
                label="Available Checkpoints",
                lines=10,
                interactive=False
            )
            
            list_button = gr.Button("📁 List Checkpoints")
    
    gr.Markdown("""
    ---
    
    ### 📊 TensorBoard
    
    Monitor training in real-time:
    ```bash
    tensorboard --logdir outputs/logs --host 0.0.0.0 --port 6006
    ```
    
    Then access at: `http://your-space-url:6006` (if enabled in Space settings)
    
    ### ⚠️ Important Notes
    
    1. **Checkpoints are saved every 20 steps** to ensure progress is preserved
    2. **Training auto-stops at time limit** with checkpoint saved
    3. **Resume training** by checking "Resume from latest checkpoint"
    4. **Each session**: ~20 min training + 5 min buffer = 25 min total
    5. **Progress**: Check `outputs/qwen2vl_meme_sft/` for checkpoints
    
    ### 📈 Expected Progress
    
    - **Per session**: ~40-100 steps (depending on dataset size)
    - **Total needed**: ~800-1200 steps for 4 epochs
    - **Days needed**: 10-30 sessions = 10-30 days
    """)
    
    # Event handlers
    train_button.click(
        fn=train_model,
        inputs=[resume_checkbox, augmented_checkbox, time_slider],
        outputs=log_output
    )
    
    refresh_button.click(
        fn=get_training_status,
        outputs=status_text
    )
    
    list_button.click(
        fn=list_checkpoints,
        outputs=checkpoint_list
    )
    
    # Auto-refresh status every 10 seconds during training
    demo.load(fn=get_training_status, outputs=status_text, every=10)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
