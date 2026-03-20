"""
Qwen2-VL Fine-tuning with Chinglish In-Context Learning (ICL)

Trains the model on meme captions where every prompt is prefixed with
few-shot Chinglish examples, teaching the model to generate humorous
Chinese-English mixed captions through both QLoRA and in-context learning.
"""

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

sys.path.append(str(Path(__file__).parent.parent))

from src.data.chinglish_dataset import ChinglishDataset, load_chinglish_dataset
from src.training.qwen2vl_wrapper import Qwen2VLLoRAWrapper
from src.training.sft_trainer import SFTTrainer, TrainingConfig
from src.evaluation.humor_scorer import HumorScorer

from dotenv import load_dotenv

load_dotenv()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train Qwen2-VL-7B with Chinglish ICL for meme caption generation"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="./configs/chinglish_icl_config.yaml",
        help="Path to Chinglish ICL configuration file",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default=None,
        help="Override dataset path from config",
    )
    parser.add_argument(
        "--examples_path",
        type=str,
        default=None,
        help="Path to custom Chinglish examples JSON (overrides config)",
    )
    parser.add_argument(
        "--n_shots",
        type=int,
        default=None,
        help="Override number of ICL shots from config",
    )
    parser.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="Resume training from a checkpoint directory",
    )
    parser.add_argument(
        "--eval_only",
        action="store_true",
        help="Run evaluation only (skip training)",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Limit dataset to this many samples (useful for quick tests)",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# ICL-aware trainer
# ---------------------------------------------------------------------------

class ChinglishICLTrainer(SFTTrainer):
    """
    Extends SFTTrainer to inject Chinglish ICL examples into every training
    prompt, and adds humor-aware evaluation with Chinglish-specific metrics.
    """

    def __init__(
        self,
        *args,
        icl_dataset: ChinglishDataset,
        n_shots: int = 3,
        humor_scorer: HumorScorer = None,
        humor_weight: float = 0.5,
        **kwargs,
    ):
        """
        Args:
            icl_dataset: ChinglishDataset providing few-shot examples.
            n_shots: Number of examples to include per prompt.
            humor_scorer: Optional HumorScorer for evaluation.
            humor_weight: Weight for the humor loss component (0-1).
        """
        super().__init__(*args, **kwargs)
        self.icl_dataset = icl_dataset
        self.n_shots = n_shots
        self.humor_scorer = humor_scorer or HumorScorer()
        self.humor_weight = humor_weight
        self.humor_history: list = []

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    def _build_prompt(self, exclude_index: int = None) -> str:
        """Build an ICL-augmented prompt, optionally excluding one example."""
        exclude_indices = [exclude_index] if exclude_index is not None else None
        return self.icl_dataset.build_training_prompt(
            n_shots=self.n_shots,
            exclude_indices=exclude_indices,
        )

    # ------------------------------------------------------------------
    # Loss with humor signal
    # ------------------------------------------------------------------

    def compute_humor_weighted_loss(self, batch, outputs):
        """
        Augment the standard cross-entropy loss with a humor signal.

        Every ``compute_humor_every_n_steps`` steps the trainer generates
        captions for the batch and multiplies the base loss by a factor that
        is larger when the generated captions are less funny.
        """
        base_loss = outputs.loss

        compute_every = getattr(self, "compute_humor_every_n_steps", 10)
        if self.global_step % compute_every != 0:
            return base_loss

        with torch.no_grad():
            images = batch.get("original_images", [])
            texts = batch.get("original_texts", [])

            if not images or not texts:
                return base_loss

            generated_captions = []
            reference_captions = []

            for idx in range(len(images)):
                ref = texts[idx] if idx < len(texts) else ""
                reference_captions.append(ref)
                try:
                    prompt = self._build_prompt()
                    generated = self.model_wrapper.generate(
                        image=images[idx],
                        prompt=prompt,
                        max_new_tokens=50,
                        temperature=0.7,
                        do_sample=False,
                    )
                    generated_captions.append(generated)
                except Exception:
                    generated_captions.append("")

            if not generated_captions:
                return base_loss

            humor_scores = self.humor_scorer.batch_score(
                captions=generated_captions,
                reference_captions=reference_captions,
            )
            avg_humor = np.mean([s["humor_score"] for s in humor_scores])

            # Higher multiplier when humor is low → pushes model to be funnier
            humor_multiplier = 1.0 + self.humor_weight * (1.0 - avg_humor)

            self.writer.add_scalar(
                "train/chinglish_humor_score", avg_humor, self.global_step
            )
            self.writer.add_scalar(
                "train/humor_multiplier", humor_multiplier, self.global_step
            )

        return base_loss * humor_multiplier

    # ------------------------------------------------------------------
    # Humor evaluation
    # ------------------------------------------------------------------

    def evaluate_with_humor(self, num_samples: int = 30) -> dict:
        """
        Generate captions for a validation subset using ICL prompts and
        score them for humor quality.
        """
        print(f"\n🎭 Chinglish ICL evaluation on {num_samples} samples…")

        eval_subset = self.eval_dataset.select(
            range(min(num_samples, len(self.eval_dataset)))
        )

        generated_captions = []
        reference_captions = []

        self.model_wrapper.model.eval()

        with torch.no_grad():
            for sample in tqdm(eval_subset, desc="Generating"):
                image = sample["image"]
                reference = sample["text"]
                prompt = self._build_prompt()

                try:
                    generated = self.model_wrapper.generate(
                        image=image,
                        prompt=prompt,
                        max_new_tokens=80,
                        temperature=0.9,
                        top_p=0.92,
                    )
                    generated_captions.append(generated)
                    reference_captions.append(reference)
                except Exception as e:
                    print(f"  ⚠️  Generation error: {e}")
                    continue

        humor_scores = self.humor_scorer.batch_score(
            captions=generated_captions,
            reference_captions=reference_captions,
        )
        avg_metrics = self.humor_scorer.get_average_scores(humor_scores)

        print("\n" + "=" * 70)
        print("Chinglish ICL — Example Generations:")
        print("=" * 70)
        for i in range(min(5, len(generated_captions))):
            print(f"\n[Example {i + 1}]")
            print(f"  Reference : {reference_captions[i]}")
            print(f"  Generated : {generated_captions[i]}")
            print(f"  Humor     : {humor_scores[i]['humor_score']:.3f}")

        print("\n" + "=" * 70)
        print("Average Humor Metrics:")
        for k, v in avg_metrics.items():
            print(f"  {k}: {v:.4f}")
        print("=" * 70)

        return {
            "avg_humor_metrics": avg_metrics,
            "individual_scores": humor_scores,
            "generated_captions": generated_captions,
            "reference_captions": reference_captions,
        }


# ---------------------------------------------------------------------------
# Dataset utilities
# ---------------------------------------------------------------------------

def load_datasets(data_path: str, max_samples: int = None):
    """Load processed train / validation splits."""
    data_path = Path(data_path)
    print(f"📂 Loading datasets from: {data_path}")

    train_dataset = load_from_disk(str(data_path / "train"))
    eval_dataset = load_from_disk(str(data_path / "validation"))

    if max_samples is not None:
        train_dataset = train_dataset.select(
            range(min(max_samples, len(train_dataset)))
        )
        eval_dataset = eval_dataset.select(
            range(min(max(1, max_samples // 10), len(eval_dataset)))
        )

    print(f"✅ Train: {len(train_dataset)} | Validation: {len(eval_dataset)}")
    return train_dataset, eval_dataset


def save_metrics(metrics: dict, output_path: str) -> Path:
    """Persist evaluation metrics as JSON."""
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = output_path / f"chinglish_icl_metrics_{timestamp}.json"

    def _to_python(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, dict):
            return {k: _to_python(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_to_python(i) for i in obj]
        return obj

    with open(filename, "w") as f:
        json.dump(_to_python(metrics), f, indent=2)

    print(f"💾 Metrics saved to: {filename}")
    return filename


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    print("=" * 70)
    print("🀄 Chinglish In-Context Learning Training")
    print("   QLoRA + Few-Shot Chinglish Meme Caption Generation")
    print("=" * 70)

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    training_cfg = config["training"]
    model_cfg = config["model"]
    icl_cfg = config["icl"]

    # CLI overrides
    data_path = args.data_path or training_cfg["dataset_path"]
    examples_path = args.examples_path or icl_cfg.get("examples_path")
    n_shots = args.n_shots if args.n_shots is not None else icl_cfg["n_shots"]
    max_samples = args.max_samples or training_cfg.get("max_samples")

    # Initialise ICL dataset
    print(f"\n📚 Initialising Chinglish ICL dataset (n_shots={n_shots})…")
    icl_dataset = load_chinglish_dataset(
        examples_path=examples_path,
        seed=icl_cfg["seed"],
    )
    print(f"   Available examples: {len(icl_dataset)}")

    # Preview sample prompt
    print("\n--- Sample ICL Prompt Preview ---")
    sample_prompt = icl_dataset.build_icl_prompt(n_shots=n_shots)
    print(sample_prompt[:500] + ("…" if len(sample_prompt) > 500 else ""))
    print("-" * 35)

    # Load model
    print("\n🤖 Loading model…")
    model_wrapper = Qwen2VLLoRAWrapper(
        model_config=model_cfg,
        lora_config=model_cfg["lora"],
    )

    if args.resume_from:
        print(f"📥 Resuming from checkpoint: {args.resume_from}")
        model_wrapper.load_adapter(args.resume_from)

    # Load datasets
    train_dataset, eval_dataset = load_datasets(data_path, max_samples=max_samples)

    # Build TrainingConfig
    tc = training_cfg
    train_config = TrainingConfig(
        output_dir=tc["output_dir"],
        logging_dir=tc["logging_dir"],
        num_train_epochs=tc["num_train_epochs"],
        per_device_train_batch_size=tc["per_device_train_batch_size"],
        per_device_eval_batch_size=tc["per_device_eval_batch_size"],
        gradient_accumulation_steps=tc["gradient_accumulation_steps"],
        learning_rate=tc["learning_rate"],
        weight_decay=tc["weight_decay"],
        lr_scheduler_type=tc["lr_scheduler_type"],
        warmup_ratio=tc["warmup_ratio"],
        logging_steps=tc["logging_steps"],
        eval_steps=tc["eval_steps"],
        save_steps=tc["save_steps"],
        save_total_limit=tc["save_total_limit"],
        early_stopping_patience=tc["early_stopping_patience"],
        early_stopping_threshold=tc["early_stopping_threshold"],
        max_grad_norm=tc["max_grad_norm"],
        seed=tc["seed"],
    )

    # Build trainer
    humor_cfg = config.get("humor_evaluation", {})
    humor_scorer = HumorScorer()

    trainer = ChinglishICLTrainer(
        model_wrapper=model_wrapper,
        config=train_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        prompt_template=icl_dataset.build_icl_prompt(n_shots=n_shots),
        icl_dataset=icl_dataset,
        n_shots=n_shots,
        humor_scorer=humor_scorer,
        humor_weight=humor_cfg.get("humor_loss_weight", 0.5),
    )
    trainer.compute_humor_every_n_steps = humor_cfg.get(
        "compute_humor_every_n_steps", 10
    )

    # Eval-only mode
    if args.eval_only:
        print("\n📊 Running evaluation only…")
        metrics = trainer.evaluate_with_humor(
            num_samples=humor_cfg.get("eval_sample_size", 30)
        )
        save_metrics(metrics, tc["output_dir"])
        return

    # Train
    print("\n🚀 Starting Chinglish ICL training…")
    trainer.train()

    # Post-training evaluation
    print("\n📊 Running post-training evaluation…")
    metrics = trainer.evaluate_with_humor(
        num_samples=humor_cfg.get("eval_sample_size", 30)
    )
    save_metrics(metrics, tc["output_dir"])

    print("\n" + "=" * 70)
    print("✅ Chinglish ICL training complete!")
    print(f"   Checkpoint saved to: {tc['output_dir']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
