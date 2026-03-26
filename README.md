# meme-caption-ai

Generates humorous meme captions from images using **Qwen2-VL-7B-Instruct** with QLoRA fine-tuning and Chinglish in-context learning (ICL).

---

## Project overview

| Stage | What it does |
|---|---|
| **Data** | Downloads / preprocesses meme datasets; builds a 15-example Chinglish ICL bank |
| **Training** | QLoRA SFT on humor prompts (`train_humor.py`); Chinglish ICL trainer (`train_chinglish_icl.py`) |
| **Inference** | Single-image or batch caption generation in English or Chinglish |
| **Evaluation** | Humor scoring (6 sub-scores) + Chinglish CJK mixing rate + vocabulary diversity |

---

## Repository structure

```
meme-caption-ai/
├── configs/
│   ├── model_config.yaml          # Base model / LoRA / quantisation settings
│   └── chinglish_icl_config.yaml  # ICL shot count, 4 style prompts, humor weights
│
├── src/
│   ├── data/
│   │   ├── preprocessing.py       # HuggingFace dataset pipeline
│   │   └── chinglish_dataset.py   # ChinglishDataset — 15 built-in examples, ICL prompt builder
│   ├── training/
│   │   └── qwen2vl_wrapper.py     # Qwen2-VL + LoRA adapter wrapper
│   └── evaluation/
│       └── humor_scorer.py        # HumorScorer (format, sentiment, surprise, length, …)
│
├── scripts/
│   ├── train_humor.py             # Standard humor SFT
│   ├── train_chinglish_icl.py     # ChinglishICLTrainer (few-shot ICL + humor-weighted loss)
│   ├── inference_humor.py         # English humor inference
│   ├── inference_chinglish.py     # Chinglish ICL inference (base or fine-tuned)
│   ├── evaluate_model.py          # General model evaluation
│   └── evaluate_chinglish_icl.py  # Side-by-side benchmark: standard vs Chinglish ICL
│
├── tests/
│   └── test_chinglish_icl.py      # 28 lightweight unit tests (no GPU required)
│
├── run_inference.sh               # Baseline: 4 conditions × English humor prompts
├── run_chinglish_icl.sh           # Interactive menu: train / eval / inference
├── run_chinglish_inference.sh     # Feature-rich pipeline with argument parsing
└── run_chinglish_icl_inference.sh # Simple flat script (mirrors run_inference.sh style)
```

---

## Quick start

### 1 — English humor inference (baseline)

```bash
# Uses the built-in sample image; runs all 4 prompt conditions sequentially
bash run_inference.sh
```

### 2 — Chinglish ICL inference (all four conditions + benchmark)

```bash
# Simple flat script — drop on server and run directly
bash run_chinglish_icl_inference.sh

# Feature-rich version with custom options
bash run_chinglish_inference.sh \
    --image ./inference/image.png \
    --style chinglish_sarcastic \
    --num_captions 3
```

### 3 — Run individual scripts

```bash
# Chinglish ICL with the fine-tuned adapter
python3 scripts/inference_chinglish.py \
    --image inference/image.png \
    --model_path ./outputs/chinglish_icl_sft/checkpoint-best \
    --config configs/chinglish_icl_config.yaml \
    --style default \
    --num_captions 3 \
    --score_humor

# Benchmark humor model vs Chinglish ICL prompts
python3 scripts/evaluate_chinglish_icl.py \
    --model_path ./outputs/qwen2_7b_humor_sft \
    --image_dir ./inference \
    --num_captions 3

# Against the processed test split (up to 50 samples)
python3 scripts/evaluate_chinglish_icl.py \
    --model_path ./outputs/qwen2_7b_humor_sft \
    --dataset_path ./Data/processed/meme_captions \
    --dataset_split test \
    --max_samples 50
```

---

## Chinglish ICL — design notes

- **`ChinglishDataset`** ships with **15 built-in example pairs** (`image_description → Chinglish caption`) covering four humour styles: `relatable`, `sarcastic`, `absurd`, `deadpan`.
- Examples are **text-only** (image descriptions, not raw images), so few-shot context fits any context window without multi-image overhead.
- `exclude_indices` prevents the current training sample from leaking into its own few-shot context.
- Drop a custom JSON file via `--examples_path` to swap in your own examples without changing code.
- The evaluation script accepts three image sources: a directory (`--image_dir`), a HuggingFace dataset split (`--dataset_path` / `--dataset_split`), or the built-in sample image.

```python
from src.data.chinglish_dataset import get_icl_prompt

# 3-shot relatable-style ICL prompt, ready to pass to the model
prompt = get_icl_prompt(n_shots=3, style_filter="relatable")
```

---

## Evaluation metrics

| Metric | Description |
|---|---|
| **Humor score** | Overall weighted score via `HumorScorer` |
| **Sub-scores** | Format, sentiment, surprise, length, punctuation, informality |
| **CJK mixing rate** | % of captions containing Chinese characters |
| **Distinct-1 / 2** | Vocabulary diversity (unique unigrams / bigrams) |
| **Avg word count** | Mean caption length |

Results are printed as a side-by-side comparison table and saved as a timestamped JSON in `outputs/chinglish_icl_eval/`.

---

## Running the tests

```bash
python3 -m pytest tests/test_chinglish_icl.py -v
```

The 28 unit tests cover `ChinglishDataset` initialisation, `get_examples` selection, `build_icl_prompt` / `build_training_prompt` correctness, JSON persistence, and offline ICL performance metrics (CJK mixing rate ≥ 80 %, distinct-1 > 0.40, prompt length bounds). No model weights or GPU are required.

---

## Output layout

```
outputs/
├── qwen2_7b_humor_sft/            # Humor fine-tuned checkpoint
├── chinglish_icl_sft/             # Chinglish ICL fine-tuned checkpoint
├── chinglish_icl_results/         # run_chinglish_icl_inference.sh outputs
│   ├── en_base_d1/
│   ├── en_finetuned_d1/
│   ├── icl_base/
│   ├── icl_finetuned/
│   └── eval/
└── chinglish_icl_eval/            # evaluate_chinglish_icl.py timestamped reports
```
