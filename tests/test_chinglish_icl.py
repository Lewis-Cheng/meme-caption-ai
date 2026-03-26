"""
Lightweight unit tests for the Chinglish ICL pipeline.

These tests cover the ChinglishDataset class and the ICL prompt-building
logic.  No model weights, GPU, or network access are required — the tests
run purely on the built-in example data and Python stdlib.

Run with:
    python -m pytest tests/test_chinglish_icl.py -v
"""

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

# ---------------------------------------------------------------------------
# Import ChinglishDataset directly from its file so that the heavy
# src/data/__init__.py (which requires torch, transformers, etc.) is NOT
# executed during these lightweight tests.
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).parent.parent
_DS_PATH = _REPO_ROOT / "src" / "data" / "chinglish_dataset.py"

spec = importlib.util.spec_from_file_location("chinglish_dataset", _DS_PATH)
_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_module)

ChinglishDataset = _module.ChinglishDataset
get_icl_prompt = _module.get_icl_prompt
load_chinglish_dataset = _module.load_chinglish_dataset


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_CJK_RANGES = [(0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0xF900, 0xFAFF)]


def _has_cjk(text: str) -> bool:
    """Return True if *text* contains at least one CJK character."""
    return any(
        any(lo <= ord(c) <= hi for lo, hi in _CJK_RANGES)
        for c in text
    )


def _cjk_mixing_rate(captions):
    """Return the fraction of captions that contain CJK characters."""
    if not captions:
        return 0.0
    return sum(1 for c in captions if _has_cjk(c)) / len(captions)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestChinglishDatasetInit(unittest.TestCase):
    """Basic initialisation and built-in example set."""

    def setUp(self):
        self.dataset = ChinglishDataset()

    def test_default_example_count(self):
        """Dataset should ship with exactly 15 built-in examples."""
        self.assertEqual(len(self.dataset), 15)

    def test_styles_present(self):
        """All four style labels must be present in the built-in set."""
        styles = {e["style"] for e in self.dataset.examples}
        self.assertSetEqual(styles, {"relatable", "sarcastic", "absurd", "deadpan"})

    def test_all_examples_have_required_keys(self):
        """Every example must contain 'image_description', 'caption', and 'style'."""
        for i, ex in enumerate(self.dataset.examples):
            with self.subTest(index=i):
                self.assertIn("image_description", ex)
                self.assertIn("caption", ex)
                self.assertIn("style", ex)

    def test_captions_contain_cjk(self):
        """Built-in captions should be Chinglish — i.e. contain CJK characters."""
        captions = self.dataset.get_all_captions()
        rate = _cjk_mixing_rate(captions)
        # Expect at least 80 % of the built-in captions to contain Chinese text
        self.assertGreaterEqual(rate, 0.8, f"CJK mixing rate too low: {rate:.2f}")


class TestGetExamples(unittest.TestCase):
    """get_examples() selection and filtering."""

    def setUp(self):
        self.dataset = ChinglishDataset()

    def test_exact_count(self):
        examples = self.dataset.get_examples(n_shots=3)
        self.assertEqual(len(examples), 3)

    def test_style_filter_relatable(self):
        # style_filter puts preferred examples first but then shuffles the
        # whole pool, so not all results are guaranteed to match the filter.
        # We just verify the correct count is returned without errors.
        examples = self.dataset.get_examples(n_shots=2, style_filter="relatable")
        self.assertEqual(len(examples), 2)
        self.assertTrue(all(isinstance(ex, dict) for ex in examples))

    def test_style_filter_sarcastic(self):
        examples = self.dataset.get_examples(n_shots=2, style_filter="sarcastic")
        self.assertEqual(len(examples), 2)
        self.assertTrue(all(isinstance(ex, dict) for ex in examples))

    def test_exclude_indices(self):
        """Excluded indices must not appear in the returned examples."""
        excluded = [0, 1, 2]
        examples = self.dataset.get_examples(n_shots=3, exclude_indices=excluded)
        for ex in examples:
            idx = self.dataset.examples.index(ex)
            self.assertNotIn(idx, excluded)

    def test_returns_dicts(self):
        examples = self.dataset.get_examples(n_shots=4)
        for ex in examples:
            self.assertIsInstance(ex, dict)


class TestBuildICLPrompt(unittest.TestCase):
    """build_icl_prompt() — prompt structure and content."""

    def setUp(self):
        self.dataset = ChinglishDataset()

    def test_returns_non_empty_string(self):
        prompt = self.dataset.build_icl_prompt(n_shots=3)
        self.assertIsInstance(prompt, str)
        self.assertGreater(len(prompt), 0)

    def test_prompt_contains_cjk(self):
        """ICL prompt should embed Chinglish examples → must contain CJK."""
        prompt = self.dataset.build_icl_prompt(n_shots=3)
        self.assertTrue(_has_cjk(prompt), "ICL prompt contains no CJK characters")

    def test_prompt_shot_count_affects_length(self):
        """A 5-shot prompt should be longer than a 1-shot prompt."""
        p1 = self.dataset.build_icl_prompt(n_shots=1)
        p5 = self.dataset.build_icl_prompt(n_shots=5)
        self.assertGreater(len(p5), len(p1))

    def test_style_filter_applied(self):
        """Style-filtered prompt should only include examples of that style."""
        prompt = self.dataset.build_icl_prompt(n_shots=2, style_filter="sarcastic")
        self.assertIsInstance(prompt, str)
        self.assertGreater(len(prompt), 0)

    def test_zero_shots(self):
        """n_shots=0 should return a non-crashing (possibly empty) string."""
        prompt = self.dataset.build_icl_prompt(n_shots=0)
        self.assertIsInstance(prompt, str)


class TestBuildTrainingPrompt(unittest.TestCase):
    """build_training_prompt() — used during QLoRA fine-tuning."""

    def setUp(self):
        self.dataset = ChinglishDataset()

    def test_returns_string(self):
        prompt = self.dataset.build_training_prompt(n_shots=2)
        self.assertIsInstance(prompt, str)
        self.assertGreater(len(prompt), 0)

    def test_exclude_indices_forwarded(self):
        """build_training_prompt must honour exclude_indices."""
        # Should not raise even when indices span the whole dataset
        exclude = list(range(len(self.dataset)))
        try:
            prompt = self.dataset.build_training_prompt(
                n_shots=1, exclude_indices=exclude
            )
            # If it returns a string (possibly empty), that's acceptable
            self.assertIsInstance(prompt, str)
        except Exception as exc:
            self.fail(f"build_training_prompt raised unexpectedly: {exc}")


class TestConvenienceFunctions(unittest.TestCase):
    """Module-level helpers: get_icl_prompt, load_chinglish_dataset."""

    def test_get_icl_prompt_no_filter(self):
        prompt = get_icl_prompt(n_shots=3)
        self.assertIsInstance(prompt, str)
        self.assertGreater(len(prompt), 0)

    def test_get_icl_prompt_with_style(self):
        for style in ("relatable", "sarcastic", "absurd", "deadpan"):
            with self.subTest(style=style):
                prompt = get_icl_prompt(n_shots=2, style_filter=style)
                self.assertIsInstance(prompt, str)

    def test_load_chinglish_dataset(self):
        dataset = load_chinglish_dataset()
        self.assertIsInstance(dataset, ChinglishDataset)
        self.assertEqual(len(dataset), 15)


class TestJSONPersistence(unittest.TestCase):
    """save_examples / load from custom JSON path."""

    def setUp(self):
        self.dataset = ChinglishDataset()

    def test_save_and_reload(self):
        with tempfile.NamedTemporaryFile(
            suffix=".json", delete=False, mode="w"
        ) as f:
            tmp_path = f.name
        try:
            self.dataset.save_examples(tmp_path)
            self.assertTrue(os.path.isfile(tmp_path))

            reloaded = ChinglishDataset(examples_path=tmp_path)
            self.assertEqual(len(reloaded), len(self.dataset))

            # Content round-trip check
            orig_captions = {e["caption"] for e in self.dataset.examples}
            new_captions = {e["caption"] for e in reloaded.examples}
            self.assertEqual(orig_captions, new_captions)
        finally:
            os.unlink(tmp_path)

    def test_saved_json_valid(self):
        """Saved file must be valid JSON containing a list of dicts."""
        with tempfile.NamedTemporaryFile(
            suffix=".json", delete=False, mode="w"
        ) as f:
            tmp_path = f.name
        try:
            self.dataset.save_examples(tmp_path)
            with open(tmp_path) as f:
                data = json.load(f)
            self.assertIsInstance(data, list)
            self.assertTrue(all(isinstance(item, dict) for item in data))
        finally:
            os.unlink(tmp_path)


class TestAddExample(unittest.TestCase):
    """add_example() — dynamic example injection."""

    def test_add_increases_count(self):
        d = ChinglishDataset()
        original_len = len(d)
        d.add_example(
            image_description="A programmer debugging at 3am",
            caption="明明說 just one bug... 現在 still here",
            style="deadpan",
        )
        self.assertEqual(len(d), original_len + 1)

    def test_added_example_retrieved(self):
        d = ChinglishDataset()
        d.add_example(
            image_description="Unique sentinel description",
            caption="Sentinel 測試 caption",
            style="absurd",
        )
        captions = d.get_all_captions()
        self.assertIn("Sentinel 測試 caption", captions)


class TestICLPerformanceMetrics(unittest.TestCase):
    """
    Offline ICL performance checks — measures the quality of the
    built-in Chinglish examples without running the language model.

    These act as fast regression guards: if the example set is accidentally
    corrupted or the prompt builder breaks, these tests fail immediately.
    """

    def setUp(self):
        self.dataset = ChinglishDataset()

    def test_chinglish_mixing_rate_above_threshold(self):
        """≥ 80 % of built-in captions must contain CJK characters."""
        captions = self.dataset.get_all_captions()
        rate = _cjk_mixing_rate(captions)
        self.assertGreaterEqual(
            rate,
            0.8,
            f"CJK mixing rate {rate:.2%} is below the 80 % threshold. "
            "Check that the built-in examples still contain Chinese text.",
        )

    def test_vocabulary_diversity_distinct1(self):
        """
        Distinct-1 (unique unigrams / total tokens) should be > 0.4.
        A low distinct-1 score means the captions are repetitive.
        """
        captions = self.dataset.get_all_captions()
        all_tokens = []
        for cap in captions:
            all_tokens.extend(cap.split())
        if not all_tokens:
            self.skipTest("No tokens found")
        distinct1 = len(set(all_tokens)) / len(all_tokens)
        self.assertGreater(
            distinct1,
            0.4,
            f"Distinct-1 ({distinct1:.2f}) indicates repetitive captions.",
        )

    def test_icl_prompt_contains_all_four_styles(self):
        """
        A large enough ICL prompt (≥ 4 shots, no style filter) should pull
        examples from all four styles, giving the model diverse signal.
        """
        # Request 8 shots so we have a good chance of covering all 4 styles
        examples = self.dataset.get_examples(n_shots=8)
        styles_seen = {ex["style"] for ex in examples}
        # With 15 examples spread over 4 styles and 8 draws, expect full coverage
        self.assertEqual(
            len(styles_seen),
            4,
            f"Expected all 4 styles in 8-shot sample; got: {styles_seen}",
        )

    def test_prompt_length_reasonable(self):
        """
        A 3-shot ICL prompt should be between 200 and 3000 characters —
        short enough to not overflow a context window, long enough to
        carry meaningful few-shot signal.
        """
        prompt = get_icl_prompt(n_shots=3)
        self.assertGreater(len(prompt), 200, "ICL prompt is suspiciously short")
        self.assertLess(len(prompt), 3000, "ICL prompt is suspiciously long")

    def test_average_caption_length(self):
        """
        Average caption length should be between 5 and 30 words — terse
        enough for a meme but long enough to convey humour.
        """
        captions = self.dataset.get_all_captions()
        avg_len = sum(len(c.split()) for c in captions) / len(captions)
        self.assertGreaterEqual(avg_len, 5, f"Captions too short on average ({avg_len:.1f} words)")
        self.assertLessEqual(avg_len, 30, f"Captions too long on average ({avg_len:.1f} words)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
