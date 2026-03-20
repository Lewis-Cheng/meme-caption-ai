"""
Chinglish Meme Dataset Handler with In-Context Learning (ICL) Support

Manages a small dataset of Chinglish meme examples and constructs
few-shot ICL prompts that guide the model to produce humorous
Chinglish (Chinese-English mixed) captions.
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Built-in Chinglish ICL examples (image description → Chinglish caption)
# These cover diverse meme archetypes so the model sees a varied signal.
# ---------------------------------------------------------------------------
DEFAULT_CHINGLISH_EXAMPLES: List[Dict[str, str]] = [
    {
        "image_description": "A student sitting at a desk buried under stacks of books, looking exhausted",
        "caption": "我 study 一整天，but 腦袋 still empty 😭",
        "style": "relatable",
    },
    {
        "image_description": "Someone checking their phone instead of doing homework",
        "caption": "先滑一下 IG... 然後 5 hours passed",
        "style": "relatable",
    },
    {
        "image_description": "A person eating an enormous plate of food",
        "caption": "Bro 說 我不餓，then ate 三碗飯",
        "style": "sarcastic",
    },
    {
        "image_description": "A very excited person on Day 1 of a new workout routine",
        "caption": "Day 1: 好！加油！ Day 2: ......",
        "style": "relatable",
    },
    {
        "image_description": "Someone still in bed looking at the clock showing noon",
        "caption": "早上說 I'll wake up early... 現在: 12pm",
        "style": "relatable",
    },
    {
        "image_description": "A dog sitting in a burning room, calmly drinking coffee",
        "caption": "這就是 fine... 都 fine 啦",
        "style": "absurd",
    },
    {
        "image_description": "Two friends pointing at each other in surprise",
        "caption": "When you find out 你朋友 also 不知道 what they're doing",
        "style": "relatable",
    },
    {
        "image_description": "A person trying to smile for a photo but clearly tired",
        "caption": "POV: 你 pretend to be okay in front of 大家",
        "style": "deadpan",
    },
    {
        "image_description": "A cat knocking items off a table on purpose",
        "caption": "我 就是 要 這樣，你 can't stop me, goodbye",
        "style": "absurd",
    },
    {
        "image_description": "Someone staring blankly at a computer screen at midnight",
        "caption": "凌晨 3 點 still working... this is fine, right?",
        "style": "deadpan",
    },
    {
        "image_description": "A person looking shocked and pointing at a price tag",
        "caption": "我的錢包: 沒有。 但 my heart: 好想要",
        "style": "sarcastic",
    },
    {
        "image_description": "A group photo where everyone is smiling except one person",
        "caption": "Me 想說：Guys 先 stop... but 還是 smiled anyway",
        "style": "relatable",
    },
    {
        "image_description": "A bear giving an overly confident thumbs-up",
        "caption": "不知道 what I'm doing but very confident about it lol",
        "style": "absurd",
    },
    {
        "image_description": "An alarm clock ringing while someone refuses to wake up",
        "caption": "鬧鐘: 起床了！ 我: 五分鐘… 五分鐘… 五分鐘…",
        "style": "relatable",
    },
    {
        "image_description": "A person presenting a terrible plan to a crowd that is cheering",
        "caption": "我的 plan 爛到爆，but everyone just 說 yes 😂",
        "style": "sarcastic",
    },
]


class ChinglishDataset:
    """
    Manages Chinglish meme examples and builds in-context learning prompts.

    The class can be initialised with either the built-in examples or a custom
    JSON file of the same schema:
    [
      {
        "image_description": "<text>",
        "caption": "<Chinglish caption>",
        "style": "<optional style tag>"
      },
      ...
    ]
    """

    def __init__(
        self,
        examples_path: Optional[str] = None,
        seed: int = 42,
    ):
        """
        Args:
            examples_path: Optional path to a JSON file of Chinglish examples.
                           If None, the built-in DEFAULT_CHINGLISH_EXAMPLES are used.
            seed: Random seed for reproducible example selection.
        """
        self.rng = random.Random(seed)

        if examples_path is not None:
            self.examples = self._load_examples(examples_path)
            print(f"📂 Loaded {len(self.examples)} Chinglish examples from {examples_path}")
        else:
            self.examples = list(DEFAULT_CHINGLISH_EXAMPLES)
            print(f"📝 Using {len(self.examples)} built-in Chinglish examples")

    # ------------------------------------------------------------------
    # Loading helpers
    # ------------------------------------------------------------------

    def _load_examples(self, path: str) -> List[Dict[str, str]]:
        """Load examples from a JSON file and validate schema."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, list):
            raise ValueError("Examples JSON must be a list of objects.")

        validated = []
        for i, item in enumerate(data):
            if "image_description" not in item or "caption" not in item:
                raise ValueError(
                    f"Example at index {i} must have 'image_description' and 'caption' keys."
                )
            validated.append(
                {
                    "image_description": str(item["image_description"]).strip(),
                    "caption": str(item["caption"]).strip(),
                    "style": str(item.get("style", "general")).strip(),
                }
            )

        return validated

    # ------------------------------------------------------------------
    # Example selection
    # ------------------------------------------------------------------

    def get_examples(
        self,
        n_shots: int = 3,
        style_filter: Optional[str] = None,
        exclude_indices: Optional[List[int]] = None,
    ) -> List[Dict[str, str]]:
        """
        Return *n_shots* ICL examples.

        Args:
            n_shots: Number of few-shot examples to return.
            style_filter: If provided, prefer examples with this style tag.
            exclude_indices: Indices to exclude from selection (e.g. the
                             current training sample).

        Returns:
            List of example dicts with keys: image_description, caption, style.
        """
        pool = [
            (i, ex) for i, ex in enumerate(self.examples)
            if exclude_indices is None or i not in exclude_indices
        ]

        if not pool:
            return []

        # Prefer style-matched examples first, then fill with others
        if style_filter:
            preferred = [(i, ex) for i, ex in pool if ex["style"] == style_filter]
            other = [(i, ex) for i, ex in pool if ex["style"] != style_filter]
        else:
            preferred, other = [], pool

        combined = preferred + other
        self.rng.shuffle(combined)

        selected = combined[:n_shots]
        return [ex for _, ex in selected]

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    def build_icl_prompt(
        self,
        n_shots: int = 3,
        style_filter: Optional[str] = None,
        exclude_indices: Optional[List[int]] = None,
    ) -> str:
        """
        Build a few-shot in-context learning prompt for Chinglish caption generation.

        The returned string is intended to be used as the *user* text when the
        model also receives the query image.  Example layout::

            You are a Chinglish meme creator. Mix Chinese and English to write
            short, funny, relatable captions. Here are some examples:

            Example 1:
            Image: A student buried under books
            Caption: 我 study 一整天，but 腦袋 still empty 😭

            ...

            Now create a Chinglish meme caption for the image provided.
            Mix Chinese and English naturally. Keep it short (5-15 words),
            funny, and relatable. Output only the caption text.

        Args:
            n_shots: Number of few-shot examples to embed.
            style_filter: Optional style preference for example selection.
            exclude_indices: Example indices to exclude.

        Returns:
            Fully formatted ICL prompt string.
        """
        examples = self.get_examples(
            n_shots=n_shots,
            style_filter=style_filter,
            exclude_indices=exclude_indices,
        )

        header = (
            "You are a Chinglish meme creator who mixes Chinese (Traditional or "
            "Simplified) and English naturally to write short, funny, and relatable "
            "captions. Study these examples carefully:\n"
        )

        example_lines = []
        for i, ex in enumerate(examples, start=1):
            example_lines.append(
                f"Example {i}:\n"
                f"Image: {ex['image_description']}\n"
                f"Caption: {ex['caption']}"
            )

        footer = (
            "\nNow create a Chinglish meme caption for the image provided above.\n"
            "Rules:\n"
            "- Mix Chinese and English naturally (Chinglish style)\n"
            "- Keep it short (5-15 words)\n"
            "- Make it funny, witty, and relatable\n"
            "- Use emojis if they add to the humor\n"
            "- Output ONLY the caption text, no explanation"
        )

        parts = [header] + example_lines + [footer]
        return "\n\n".join(parts)

    def build_training_prompt(
        self,
        n_shots: int = 3,
        exclude_indices: Optional[List[int]] = None,
    ) -> str:
        """
        Build the ICL prompt specifically for a training sample.

        Identical to `build_icl_prompt` but always shuffles examples so each
        training step sees a different ordering, improving generalisation.

        Args:
            n_shots: Number of few-shot examples.
            exclude_indices: Indices to exclude (pass the current sample's index
                             to avoid data leakage).

        Returns:
            Formatted ICL prompt string.
        """
        return self.build_icl_prompt(
            n_shots=n_shots,
            exclude_indices=exclude_indices,
        )

    # ------------------------------------------------------------------
    # Dataset utilities
    # ------------------------------------------------------------------

    def save_examples(self, output_path: str) -> None:
        """Persist current examples to a JSON file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.examples, f, ensure_ascii=False, indent=2)

        print(f"💾 Saved {len(self.examples)} examples to {output_path}")

    def add_example(
        self,
        image_description: str,
        caption: str,
        style: str = "general",
    ) -> None:
        """Add a single example to the in-memory dataset."""
        self.examples.append(
            {
                "image_description": image_description.strip(),
                "caption": caption.strip(),
                "style": style.strip(),
            }
        )

    def get_all_captions(self) -> List[str]:
        """Return all caption strings (useful for quick sanity checks)."""
        return [ex["caption"] for ex in self.examples]

    def __len__(self) -> int:
        return len(self.examples)

    def __repr__(self) -> str:  # pragma: no cover
        return f"ChinglishDataset(n_examples={len(self.examples)})"


# ---------------------------------------------------------------------------
# Convenience helpers used by training / inference scripts
# ---------------------------------------------------------------------------

def load_chinglish_dataset(
    examples_path: Optional[str] = None,
    seed: int = 42,
) -> ChinglishDataset:
    """
    Factory function to create a ChinglishDataset.

    Args:
        examples_path: Path to custom examples JSON, or None for built-ins.
        seed: Random seed.

    Returns:
        Initialised ChinglishDataset.
    """
    return ChinglishDataset(examples_path=examples_path, seed=seed)


def get_icl_prompt(
    n_shots: int = 3,
    examples_path: Optional[str] = None,
    style_filter: Optional[str] = None,
    seed: int = 42,
) -> str:
    """
    Quick helper: build an ICL prompt without manually constructing the dataset.

    Args:
        n_shots: Number of few-shot examples.
        examples_path: Optional path to custom examples JSON.
        style_filter: Optional style preference.
        seed: Random seed.

    Returns:
        ICL prompt string ready to pass to the model.
    """
    dataset = ChinglishDataset(examples_path=examples_path, seed=seed)
    return dataset.build_icl_prompt(n_shots=n_shots, style_filter=style_filter)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ds = ChinglishDataset()

    print("=" * 70)
    print(f"Dataset size: {len(ds)}")
    print("=" * 70)

    print("\n--- Sample 3-shot ICL prompt ---\n")
    prompt = ds.build_icl_prompt(n_shots=3)
    print(prompt)

    print("\n--- Sample 5-shot ICL prompt (relatable style) ---\n")
    prompt2 = ds.build_icl_prompt(n_shots=5, style_filter="relatable")
    print(prompt2)
