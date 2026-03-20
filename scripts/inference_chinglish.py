"""
Inference Script for Chinglish Meme Caption Generation

Generates humorous Chinese-English mixed (Chinglish) captions from images
using Qwen2-VL-7B with in-context learning (ICL) prompts.  The script
supports both the ICL-fine-tuned checkpoint (recommended) and the base
humor model.
"""

import sys
import yaml
import json
import argparse
from pathlib import Path
from PIL import Image
from datetime import datetime

sys.path.append(str(Path(__file__).parent.parent))

from src.data.chinglish_dataset import ChinglishDataset, load_chinglish_dataset
from src.training.qwen2vl_wrapper import Qwen2VLLoRAWrapper
from src.evaluation.humor_scorer import HumorScorer

from dotenv import load_dotenv

load_dotenv()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate Chinglish meme captions from images using ICL"
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to an image file or a directory of images",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="./outputs/chinglish_icl_sft/checkpoint-best",
        help="Path to the fine-tuned ICL model checkpoint",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="./configs/chinglish_icl_config.yaml",
        help="Path to Chinglish ICL config file",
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
        help="Number of few-shot examples to include in each prompt",
    )
    parser.add_argument(
        "--style",
        type=str,
        choices=[
            "default",
            "chinglish_relatable",
            "chinglish_sarcastic",
            "chinglish_absurd",
            "chinglish_deadpan",
        ],
        default="default",
        help="Chinglish humor style for generation",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.9,
        help="Sampling temperature (higher = more creative)",
    )
    parser.add_argument(
        "--num_captions",
        type=int,
        default=3,
        help="Number of captions to generate per image",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs/chinglish_captions",
        help="Directory to save generated captions",
    )
    parser.add_argument(
        "--score_humor",
        action="store_true",
        help="Score generated captions for humor quality",
    )
    parser.add_argument(
        "--use_base_model",
        action="store_true",
        help="Use base humor model without the Chinglish ICL adapter",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(config: dict, checkpoint_path: str = None, use_base_model: bool = False):
    """Load the Qwen2-VL model with optional fine-tuned adapter."""
    print("🤖 Loading model…")

    model_wrapper = Qwen2VLLoRAWrapper(
        model_config=config["model"],
        lora_config=config["model"]["lora"],
    )

    if checkpoint_path and not use_base_model:
        print(f"📥 Loading Chinglish ICL adapter from: {checkpoint_path}")
        model_wrapper.load_adapter(checkpoint_path)
        print("✅ ICL-fine-tuned model loaded")
    else:
        print("✅ Base model loaded (no ICL adapter)")

    return model_wrapper


# ---------------------------------------------------------------------------
# Prompt helpers
# ---------------------------------------------------------------------------

def build_generation_prompt(
    icl_dataset: ChinglishDataset,
    style: str,
    n_shots: int,
    chinglish_styles: dict,
) -> str:
    """
    Build the full generation prompt.

    * For ``style="default"`` or any ``chinglish_*`` style the prompt includes
      the ICL few-shot examples produced by the ChinglishDataset, optionally
      followed by a style-specific instruction suffix.
    * Chinglish style suffixes are loaded from the config's ``chinglish_styles``
      section.
    """
    style_filter = None
    if style.startswith("chinglish_"):
        style_filter = style.replace("chinglish_", "")

    # Build base ICL prompt
    prompt = icl_dataset.build_icl_prompt(
        n_shots=n_shots,
        style_filter=style_filter,
    )

    # Append style-specific suffix when a config entry exists
    if style in chinglish_styles:
        suffix = chinglish_styles[style].strip()
        prompt = f"{prompt}\n\nAdditional style guidance:\n{suffix}"

    return prompt


# ---------------------------------------------------------------------------
# Single-image processing
# ---------------------------------------------------------------------------

def process_single_image(
    image_path,
    model_wrapper: Qwen2VLLoRAWrapper,
    prompt: str,
    temperature: float = 0.9,
    num_captions: int = 3,
    score_humor: bool = False,
) -> dict:
    """Generate Chinglish captions for a single image."""
    print(f"\n{'=' * 70}")
    print(f"📸 Processing: {Path(image_path).name}")
    print(f"{'=' * 70}")

    try:
        image = Image.open(image_path).convert("RGB")
        print(f"✅ Image loaded: {image.size}")
    except Exception as e:
        print(f"❌ Error loading image: {e}")
        return None

    captions = []
    humor_scores = []
    humor_scorer = HumorScorer() if score_humor else None

    print(f"\n🀄 Generating {num_captions} Chinglish caption(s)…")
    print(f"   Temperature: {temperature}")

    for i in range(num_captions):
        print(f"\n  [{i + 1}/{num_captions}] Generating…")
        try:
            caption = model_wrapper.generate(
                image=image,
                prompt=prompt,
                max_new_tokens=80,
                temperature=temperature,
                top_p=0.92,
            )
            captions.append(caption)
            print(f"  Caption: {caption}")

            if score_humor and humor_scorer:
                scores = humor_scorer.score_humor(caption)
                humor_scores.append(scores)
                print(f"  Humor Score: {scores['humor_score']:.3f}")
        except Exception as e:
            print(f"  ❌ Generation error: {e}")

    # Highlight the best caption
    if score_humor and humor_scores:
        best_idx = max(
            range(len(humor_scores)),
            key=lambda j: humor_scores[j]["humor_score"],
        )
        print(
            f"\n🏆 Best caption (humor={humor_scores[best_idx]['humor_score']:.3f}):"
        )
        print(f"   {captions[best_idx]}")

    result = {
        "image_path": str(image_path),
        "temperature": temperature,
        "captions": captions,
    }
    if score_humor:
        result["humor_scores"] = humor_scores

    return result


# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------

def save_results(results: list, output_dir: str) -> Path:
    """Persist results to a timestamped JSON file."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_dir / f"chinglish_captions_{timestamp}.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n💾 Results saved to: {output_file}")
    return output_file


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    print("=" * 70)
    print("🀄 Chinglish Meme Caption Generator")
    print("   Humorous Chinese-English Mixed Captions via ICL")
    print("=" * 70)

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    icl_cfg = config["icl"]
    n_shots = args.n_shots if args.n_shots is not None else icl_cfg["n_shots"]
    examples_path = args.examples_path or icl_cfg.get("examples_path")
    chinglish_styles = config.get("chinglish_styles", {})

    # Initialise ICL dataset
    print(f"\n📚 Initialising Chinglish dataset (n_shots={n_shots})…")
    icl_dataset = load_chinglish_dataset(
        examples_path=examples_path,
        seed=icl_cfg["seed"],
    )
    print(f"   Available examples: {len(icl_dataset)}")

    # Build prompt
    prompt = build_generation_prompt(
        icl_dataset=icl_dataset,
        style=args.style,
        n_shots=n_shots,
        chinglish_styles=chinglish_styles,
    )

    print("\n--- Prompt Preview (first 300 chars) ---")
    print(prompt[:300] + ("…" if len(prompt) > 300 else ""))
    print("-" * 35)

    # Load model
    model_wrapper = load_model(
        config=config,
        checkpoint_path=args.model_path if not args.use_base_model else None,
        use_base_model=args.use_base_model,
    )

    # Process images
    image_path = Path(args.image)
    all_results = []

    if image_path.is_file():
        result = process_single_image(
            image_path=image_path,
            model_wrapper=model_wrapper,
            prompt=prompt,
            temperature=args.temperature,
            num_captions=args.num_captions,
            score_humor=args.score_humor,
        )
        if result:
            all_results.append(result)

    elif image_path.is_dir():
        image_files = (
            list(image_path.glob("*.jpg"))
            + list(image_path.glob("*.jpeg"))
            + list(image_path.glob("*.png"))
        )
        print(f"\n📁 Found {len(image_files)} image(s) in directory")

        for img_file in image_files:
            result = process_single_image(
                image_path=img_file,
                model_wrapper=model_wrapper,
                prompt=prompt,
                temperature=args.temperature,
                num_captions=args.num_captions,
                score_humor=args.score_humor,
            )
            if result:
                all_results.append(result)
    else:
        print(f"❌ '{image_path}' is not a valid file or directory.")
        return

    # Save and summarise
    if all_results:
        save_results(all_results, args.output_dir)

        print("\n" + "=" * 70)
        print("✅ Generation complete!")
        print("=" * 70)
        print(f"  Images processed : {len(all_results)}")
        print(f"  Captions/image   : {args.num_captions}")
        print(f"  Style            : {args.style}")
        print(f"  ICL shots        : {n_shots}")

        if args.score_humor:
            scored = [r for r in all_results if "humor_scores" in r and r["humor_scores"]]
            if scored:
                avg_humor = sum(
                    max(r["humor_scores"], key=lambda s: s["humor_score"])["humor_score"]
                    for r in scored
                ) / len(scored)
                print(f"  Avg humor score  : {avg_humor:.3f}")
        print("=" * 70)
    else:
        print("\n❌ No results generated.")


if __name__ == "__main__":
    main()
