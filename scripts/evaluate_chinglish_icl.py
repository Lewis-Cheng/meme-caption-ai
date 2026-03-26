"""
Chinglish ICL Performance Evaluation

Loads the humor fine-tuned Qwen2-VL model (outputs/qwen2_7b_humor_sft) and
benchmarks it under two conditions for every test image:

  (A) Standard prompt  — regular humor instruction (baseline)
  (B) Chinglish ICL    — few-shot Chinglish examples prepended

Metrics computed per condition:
  - Humor score (overall + component breakdown)
  - Chinglish mixing rate (% captions containing CJK characters)
  - Caption length statistics
  - Vocabulary diversity (distinct-1, distinct-2)

A side-by-side comparison table is printed to the console and the full
results are saved as a timestamped JSON file.

Usage examples:
  # Evaluate on the built-in ICL examples (no GPU-heavy dataset required)
  python scripts/evaluate_chinglish_icl.py \
      --model_path ./outputs/qwen2_7b_humor_sft

  # Evaluate on a directory of your own images
  python scripts/evaluate_chinglish_icl.py \
      --model_path ./outputs/qwen2_7b_humor_sft \
      --image_dir ./inference

  # Evaluate on the processed meme-caption dataset split
  python scripts/evaluate_chinglish_icl.py \
      --model_path ./outputs/qwen2_7b_humor_sft \
      --dataset_path ./Data/processed/meme_captions \
      --dataset_split test \
      --max_samples 50
"""

import sys
import json
import yaml
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from PIL import Image

sys.path.append(str(Path(__file__).parent.parent))

from src.data.chinglish_dataset import ChinglishDataset
from src.training.qwen2vl_wrapper import Qwen2VLLoRAWrapper
from src.evaluation.humor_scorer import HumorScorer

from dotenv import load_dotenv

load_dotenv()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

STANDARD_PROMPT = (
    "You are a meme creator. Generate a short, funny, and sarcastic meme caption "
    "written in colloquial English. Use internet slang, playful exaggeration, and "
    "casual tone. Output only the meme text, no explanation. At most 10 words."
)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Benchmark humor fine-tuned model with Chinglish ICL prompts"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="./outputs/qwen2_7b_humor_sft",
        help="Path to humor fine-tuned model checkpoint (default: outputs/qwen2_7b_humor_sft)",
    )
    parser.add_argument(
        "--model_config",
        type=str,
        default="./configs/model_config.yaml",
        help="Path to model YAML config",
    )
    parser.add_argument(
        "--icl_config",
        type=str,
        default="./configs/chinglish_icl_config.yaml",
        help="Path to Chinglish ICL config",
    )
    parser.add_argument(
        "--image_dir",
        type=str,
        default=None,
        help="Directory of PNG/JPG images to evaluate on",
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default=None,
        help="Path to processed HuggingFace dataset (e.g. ./Data/processed/meme_captions)",
    )
    parser.add_argument(
        "--dataset_split",
        type=str,
        default="test",
        choices=["train", "validation", "test"],
        help="Dataset split when --dataset_path is set",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=20,
        help="Maximum number of images to evaluate (default: 20)",
    )
    parser.add_argument(
        "--n_shots",
        type=int,
        default=None,
        help="Number of ICL few-shot examples (overrides config)",
    )
    parser.add_argument(
        "--examples_path",
        type=str,
        default=None,
        help="Path to custom Chinglish examples JSON",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.9,
        help="Sampling temperature",
    )
    parser.add_argument(
        "--num_captions",
        type=int,
        default=1,
        help="Captions to generate per image per condition (best-of-N scored)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs/chinglish_icl_eval",
        help="Directory to write JSON report",
    )
    parser.add_argument(
        "--skip_standard",
        action="store_true",
        help="Skip the standard-prompt baseline (only run ICL condition)",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _has_cjk(text: str) -> bool:
    """Return True if the text contains any CJK (Chinese/Japanese/Korean) character."""
    for ch in text:
        cp = ord(ch)
        # CJK Unified Ideographs and common CJK blocks
        if (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or (0xF900 <= cp <= 0xFAFF):
            return True
    return False


def _diversity_metrics(texts: list) -> dict:
    """Compute distinct-1 and distinct-2 from a list of caption strings."""
    all_tokens = [t.lower().split() for t in texts]
    flat_uni = [tok for tokens in all_tokens for tok in tokens]
    flat_bi = [
        f"{tokens[i]} {tokens[i + 1]}"
        for tokens in all_tokens
        for i in range(len(tokens) - 1)
    ]
    return {
        "distinct_1": len(set(flat_uni)) / len(flat_uni) if flat_uni else 0.0,
        "distinct_2": len(set(flat_bi)) / len(flat_bi) if flat_bi else 0.0,
        "avg_word_count": float(np.mean([len(t) for t in all_tokens])) if all_tokens else 0.0,
        "vocab_size": len(set(flat_uni)),
    }


def _aggregate_humor_scores(score_list: list) -> dict:
    """Average a list of HumorScorer result dicts."""
    if not score_list:
        return {}
    all_keys = set()
    for d in score_list:
        all_keys.update(d.keys())
    return {k: float(np.mean([d.get(k, 0.0) for d in score_list])) for k in sorted(all_keys)}


def _generate_best_of(
    model_wrapper,
    image,
    prompt: str,
    temperature: float,
    n: int,
    scorer: HumorScorer,
) -> tuple:
    """Generate *n* captions and return the best one (by humor_score)."""
    captions = []
    for _ in range(n):
        try:
            cap = model_wrapper.generate(
                image=image,
                prompt=prompt,
                max_new_tokens=80,
                temperature=temperature,
                top_p=0.92,
            )
            captions.append(cap)
        except Exception as e:
            print(f"    ⚠️  Generation error: {e}")

    if not captions:
        return "", {}

    if len(captions) == 1:
        scores = scorer.score_humor(captions[0])
        return captions[0], scores

    all_scores = [scorer.score_humor(c) for c in captions]
    best_idx = max(range(len(all_scores)), key=lambda i: all_scores[i]["humor_score"])
    return captions[best_idx], all_scores[best_idx]


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------

def _load_images_from_dir(image_dir: str, max_samples: int) -> list:
    """Load PIL images from a directory."""
    exts = ("*.jpg", "*.jpeg", "*.png", "*.webp")
    paths = []
    for ext in exts:
        paths.extend(Path(image_dir).glob(ext))
    paths = sorted(paths)[:max_samples]

    images = []
    for p in paths:
        try:
            images.append((str(p), Image.open(p).convert("RGB")))
        except Exception as e:
            print(f"  ⚠️  Could not load {p}: {e}")
    return images


def _load_images_from_dataset(dataset_path: str, split: str, max_samples: int) -> list:
    """Load images from a saved HuggingFace dataset."""
    from datasets import load_from_disk

    ds = load_from_disk(str(Path(dataset_path) / split))
    ds = ds.select(range(min(max_samples, len(ds))))

    images = []
    for idx, sample in enumerate(ds):
        img = sample["image"]
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img).convert("RGB")
        else:
            img = img.convert("RGB")
        images.append((f"{split}_{idx}", img))
    return images


def _load_default_images(max_samples: int) -> list:
    """Use the sample image shipped with the repo, repeated to hit max_samples."""
    default = Path(__file__).parent.parent / "inference" / "image.png"
    if not default.exists():
        print("⚠️  No test images found. Provide --image_dir or --dataset_path.")
        return []
    img = Image.open(default).convert("RGB")
    return [(f"sample_{i}", img) for i in range(min(max_samples, 5))]


# ---------------------------------------------------------------------------
# Core evaluation loop
# ---------------------------------------------------------------------------

def run_evaluation(
    model_wrapper: Qwen2VLLoRAWrapper,
    images: list,
    standard_prompt: str,
    icl_prompt: str,
    temperature: float,
    num_captions: int,
    skip_standard: bool,
) -> dict:
    """
    Run both conditions (standard + ICL) on every image.

    Returns a dict with per-image records and aggregate stats.
    """
    scorer = HumorScorer()
    records = []

    print(f"\n{'=' * 70}")
    print(f"  Running evaluation on {len(images)} image(s), {num_captions} caption(s) each…")
    print(f"{'=' * 70}")

    for img_id, image in tqdm(images, desc="Images"):
        record = {"image_id": img_id}

        # ── Condition A: Standard prompt ────────────────────────────────────
        if not skip_standard:
            caption_std, scores_std = _generate_best_of(
                model_wrapper, image, standard_prompt, temperature, num_captions, scorer
            )
            record["standard"] = {
                "caption": caption_std,
                "scores": scores_std,
                "has_cjk": _has_cjk(caption_std),
            }

        # ── Condition B: Chinglish ICL prompt ────────────────────────────────
        caption_icl, scores_icl = _generate_best_of(
            model_wrapper, image, icl_prompt, temperature, num_captions, scorer
        )
        record["icl"] = {
            "caption": caption_icl,
            "scores": scores_icl,
            "has_cjk": _has_cjk(caption_icl),
        }

        # Print side-by-side
        print(f"\n  🖼️  {img_id}")
        if not skip_standard:
            print(f"  [Standard] {record['standard']['caption']}")
            print(f"             humor={scores_std.get('humor_score', 0):.3f}  "
                  f"CJK={record['standard']['has_cjk']}")
        print(f"  [ICL]      {caption_icl}")
        print(f"             humor={scores_icl.get('humor_score', 0):.3f}  "
              f"CJK={record['icl']['has_cjk']}")

        records.append(record)

    # ── Aggregate ────────────────────────────────────────────────────────────
    icl_captions = [r["icl"]["caption"] for r in records if r["icl"]["caption"]]
    icl_humor_scores = [r["icl"]["scores"] for r in records if r["icl"]["scores"]]
    icl_cjk_rate = (
        sum(r["icl"]["has_cjk"] for r in records) / len(records) if records else 0.0
    )

    aggregate = {
        "icl": {
            "avg_humor": _aggregate_humor_scores(icl_humor_scores),
            "chinglish_mixing_rate": icl_cjk_rate,
            "diversity": _diversity_metrics(icl_captions),
            "n_samples": len(icl_captions),
        }
    }

    if not skip_standard:
        std_captions = [r["standard"]["caption"] for r in records if r["standard"]["caption"]]
        std_humor_scores = [r["standard"]["scores"] for r in records if r["standard"]["scores"]]
        std_cjk_rate = (
            sum(r["standard"]["has_cjk"] for r in records) / len(records) if records else 0.0
        )
        aggregate["standard"] = {
            "avg_humor": _aggregate_humor_scores(std_humor_scores),
            "chinglish_mixing_rate": std_cjk_rate,
            "diversity": _diversity_metrics(std_captions),
            "n_samples": len(std_captions),
        }

    return {"records": records, "aggregate": aggregate}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def print_report(results: dict, skip_standard: bool) -> None:
    """Print a formatted performance comparison table to the console."""
    agg = results["aggregate"]
    icl = agg["icl"]

    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║{:^68}║".format("📊  CHINGLISH ICL EVALUATION REPORT"))
    print("╠" + "═" * 68 + "╣")

    col_w = 24

    def row(label, std_val, icl_val):
        if skip_standard:
            print(f"║  {label:<{col_w}}  {'ICL':>8} : {icl_val:<26}║")
        else:
            print(f"║  {label:<{col_w}}  {'Std':>8} : {std_val:<10}  {'ICL':>5} : {icl_val:<10}║")

    def section(title):
        print("╠" + "═" * 68 + "╣")
        print(f"║  {title:<66}║")

    # Header row
    if not skip_standard:
        print(f"║  {'Metric':<{col_w}}  {'Standard':>8}   {'Chinglish ICL':>18}{'':>10}║")
    else:
        print(f"║  {'Metric':<{col_w}}  {'Chinglish ICL':>32}{'':>3}║")
    print("╠" + "═" * 68 + "╣")

    def _fv(d, key):
        return f"{d.get(key, 0.0):.4f}" if d else "N/A"

    std = agg.get("standard", {})
    std_h = std.get("avg_humor", {})
    icl_h = icl.get("avg_humor", {})

    section("Humor Scores")
    for metric in ["humor_score", "format_score", "sentiment_score",
                   "surprise_score", "length_score", "punctuation_score", "informality_score"]:
        row(metric, _fv(std_h, metric), _fv(icl_h, metric))

    section("Chinglish Mixing")
    row("CJK mixing rate",
        f"{std.get('chinglish_mixing_rate', 0):.1%}",
        f"{icl.get('chinglish_mixing_rate', 0):.1%}")

    section("Diversity")
    std_d = std.get("diversity", {})
    icl_d = icl.get("diversity", {})
    row("distinct-1", _fv(std_d, "distinct_1"), _fv(icl_d, "distinct_1"))
    row("distinct-2", _fv(std_d, "distinct_2"), _fv(icl_d, "distinct_2"))
    row("avg word count",
        f"{std_d.get('avg_word_count', 0):.1f}",
        f"{icl_d.get('avg_word_count', 0):.1f}")
    row("vocab size",
        str(std_d.get("vocab_size", 0)),
        str(icl_d.get("vocab_size", 0)))

    section("Sample count")
    row("n_samples",
        str(std.get("n_samples", 0)),
        str(icl.get("n_samples", 0)))

    print("╚" + "═" * 68 + "╝")

    # Delta summary (only when comparing)
    if not skip_standard and "standard" in agg:
        delta_humor = icl_h.get("humor_score", 0) - std_h.get("humor_score", 0)
        delta_cjk = icl.get("chinglish_mixing_rate", 0) - std.get("chinglish_mixing_rate", 0)
        sign = "+" if delta_humor >= 0 else ""
        print(f"\n  Δ Humor score (ICL − Standard): {sign}{delta_humor:.4f}")
        sign_cjk = "+" if delta_cjk >= 0 else ""
        print(f"  Δ CJK mixing rate (ICL − Standard): {sign_cjk}{delta_cjk:.1%}")


def save_report(results: dict, output_dir: str, model_path: str, n_shots: int) -> Path:
    """Save the full results as a JSON report."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    report_path = output_dir / f"chinglish_icl_eval_{timestamp}.json"

    def _serialise(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, (np.floating, float)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    payload = {
        "model_path": model_path,
        "n_shots": n_shots,
        "timestamp": timestamp,
        **results,
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=_serialise)

    print(f"\n💾 Report saved → {report_path}")
    return report_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    print("=" * 70)
    print("🀄  Chinglish ICL — Performance Evaluation")
    print(f"   Model : {args.model_path}")
    print("=" * 70)

    # ── Load configs ─────────────────────────────────────────────────────────
    with open(args.model_config, "r") as f:
        model_cfg = yaml.safe_load(f)

    with open(args.icl_config, "r") as f:
        icl_cfg = yaml.safe_load(f)

    n_shots = args.n_shots if args.n_shots is not None else icl_cfg["icl"]["n_shots"]
    examples_path = args.examples_path or icl_cfg["icl"].get("examples_path")

    # ── Build prompts ─────────────────────────────────────────────────────────
    icl_dataset = ChinglishDataset(
        examples_path=examples_path,
        seed=icl_cfg["icl"]["seed"],
    )
    icl_prompt = icl_dataset.build_icl_prompt(n_shots=n_shots)

    print(f"\n📚 ICL dataset: {len(icl_dataset)} examples  |  n_shots={n_shots}")
    print("--- ICL Prompt (first 300 chars) ---")
    print(icl_prompt[:300] + ("…" if len(icl_prompt) > 300 else ""))
    print("---")

    # ── Load model ────────────────────────────────────────────────────────────
    print("\n🤖 Loading humor fine-tuned model…")
    model_wrapper = Qwen2VLLoRAWrapper(
        model_config=model_cfg["model"],
        lora_config=model_cfg["model"]["lora"],
    )

    checkpoint = Path(args.model_path)
    # Accept either a direct adapter dir or a parent with 'checkpoint-best'
    if not checkpoint.exists():
        print(f"❌ Model path not found: {checkpoint}")
        print("   Set --model_path to the directory containing adapter_config.json")
        return

    adapter_candidates = [
        checkpoint,
        checkpoint / "checkpoint-best",
        checkpoint / "final",
    ]
    adapter_dir = next((p for p in adapter_candidates if (p / "adapter_config.json").exists()), None)

    if adapter_dir:
        print(f"📥 Loading adapter from: {adapter_dir}")
        model_wrapper.load_adapter(str(adapter_dir))
    else:
        print("⚠️  No adapter_config.json found — using model without LoRA adapter.")
        print("    (This is still valid: the base model will be used.)")

    # ── Load test images ──────────────────────────────────────────────────────
    if args.dataset_path:
        images = _load_images_from_dataset(
            args.dataset_path, args.dataset_split, args.max_samples
        )
        print(f"\n📂 Loaded {len(images)} images from dataset split '{args.dataset_split}'")
    elif args.image_dir:
        images = _load_images_from_dir(args.image_dir, args.max_samples)
        print(f"\n📂 Loaded {len(images)} images from {args.image_dir}")
    else:
        images = _load_default_images(args.max_samples)
        print(f"\n📂 Using {len(images)} built-in sample image(s)")

    if not images:
        print("❌ No images to evaluate. Exiting.")
        return

    # ── Run evaluation ────────────────────────────────────────────────────────
    results = run_evaluation(
        model_wrapper=model_wrapper,
        images=images,
        standard_prompt=STANDARD_PROMPT,
        icl_prompt=icl_prompt,
        temperature=args.temperature,
        num_captions=args.num_captions,
        skip_standard=args.skip_standard,
    )

    # ── Report ────────────────────────────────────────────────────────────────
    print_report(results, skip_standard=args.skip_standard)
    report_path = save_report(results, args.output_dir, str(args.model_path), n_shots)

    print("\n" + "=" * 70)
    print("✅ Evaluation complete!")
    print(f"   Report: {report_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
