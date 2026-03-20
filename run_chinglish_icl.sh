#!/bin/bash
# =============================================================================
# Chinglish In-Context Learning — Quick Start Script
#
# Combines QLoRA fine-tuning with few-shot Chinglish (Chinese-English mixed)
# examples to generate humorous meme captions.
#
# Usage:
#   bash run_chinglish_icl.sh          — show interactive menu
#   bash run_chinglish_icl.sh train    — start training directly
#   bash run_chinglish_icl.sh infer    — run inference directly
# =============================================================================

set -euo pipefail

CONFIG="./configs/chinglish_icl_config.yaml"
OUTPUT_DIR="./outputs/chinglish_icl_sft"
CHECKPOINT="${OUTPUT_DIR}/checkpoint-best"
SAMPLE_IMAGE="./inference/image.png"

# ── helpers ──────────────────────────────────────────────────────────────────

print_header() {
    echo ""
    echo "╔══════════════════════════════════════════════════════════════════╗"
    echo "║          🀄  Chinglish ICL Meme Caption AI                       ║"
    echo "║   QLoRA + Few-Shot In-Context Learning for Chinglish Humor       ║"
    echo "╚══════════════════════════════════════════════════════════════════╝"
    echo ""
}

check_env() {
    if ! python -c "import torch" &>/dev/null; then
        echo "❌  PyTorch not found. Install dependencies first:"
        echo "    pip install -r requirements.txt"
        exit 1
    fi
    if ! python -c "from src.data.chinglish_dataset import ChinglishDataset" &>/dev/null; then
        echo "❌  ChinglishDataset not importable. Make sure you are running from"
        echo "    the repository root: cd /path/to/meme-caption-ai"
        exit 1
    fi
    echo "✅  Environment OK"
}

# ── actions ──────────────────────────────────────────────────────────────────

action_preview_prompt() {
    echo ""
    echo "📋  Sample ICL prompt (3-shot, default style):"
    echo "────────────────────────────────────────────────"
    python - <<'PYEOF'
import sys
sys.path.insert(0, ".")
from src.data.chinglish_dataset import ChinglishDataset
ds = ChinglishDataset()
print(ds.build_icl_prompt(n_shots=3))
PYEOF
    echo "────────────────────────────────────────────────"
}

action_train_full() {
    echo ""
    echo "🚀  Starting full Chinglish ICL training…"
    echo "    Config  : ${CONFIG}"
    echo "    Output  : ${OUTPUT_DIR}"
    echo ""
    python scripts/train_chinglish_icl.py \
        --config "${CONFIG}"
}

action_train_quick() {
    echo ""
    echo "⚡  Quick-test training (100 samples, 1 epoch)…"
    echo ""
    python scripts/train_chinglish_icl.py \
        --config "${CONFIG}" \
        --max_samples 100
}

action_eval_only() {
    echo ""
    echo "📊  Running evaluation only on existing checkpoint…"
    echo ""
    python scripts/train_chinglish_icl.py \
        --config "${CONFIG}" \
        --eval_only
}

action_infer_single() {
    echo ""
    read -rp "Enter image path [${SAMPLE_IMAGE}]: " img_path || true
    img_path="${img_path:-${SAMPLE_IMAGE}}"

    echo ""
    echo "Humor styles available:"
    echo "  1. default (ICL only)"
    echo "  2. chinglish_relatable"
    echo "  3. chinglish_sarcastic"
    echo "  4. chinglish_absurd"
    echo "  5. chinglish_deadpan"
    read -rp "Choose style [1-5, default=1]: " style_choice || true

    case "${style_choice}" in
        2) style="chinglish_relatable" ;;
        3) style="chinglish_sarcastic" ;;
        4) style="chinglish_absurd"    ;;
        5) style="chinglish_deadpan"   ;;
        *)  style="default"             ;;
    esac

    echo ""
    echo "🀄  Generating Chinglish captions for: ${img_path}"
    echo "    Style: ${style}"
    echo ""
    python scripts/inference_chinglish.py \
        --image "${img_path}" \
        --model_path "${CHECKPOINT}" \
        --config "${CONFIG}" \
        --style "${style}" \
        --num_captions 3 \
        --score_humor
}

action_infer_base_model() {
    echo ""
    read -rp "Enter image path [${SAMPLE_IMAGE}]: " img_path || true
    img_path="${img_path:-${SAMPLE_IMAGE}}"

    echo ""
    echo "🤖  Generating with BASE model (no ICL adapter)…"
    python scripts/inference_chinglish.py \
        --image "${img_path}" \
        --config "${CONFIG}" \
        --style default \
        --num_captions 3 \
        --score_humor \
        --use_base_model
}

action_gpu_status() {
    echo ""
    python - <<'PYEOF'
import torch
print("PyTorch version :", torch.__version__)
print("CUDA available  :", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU             :", torch.cuda.get_device_name(0))
    mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"VRAM            : {mem:.1f} GB")
PYEOF
}

# ── menu / entry point ───────────────────────────────────────────────────────

run_menu() {
    print_header
    check_env

    while true; do
        echo ""
        echo "  Select an action:"
        echo "  ─────────────────────────────────────────────────"
        echo "  1. Preview sample ICL prompt"
        echo "  2. Train (full dataset)"
        echo "  3. Train (quick test — 100 samples)"
        echo "  4. Evaluate existing checkpoint"
        echo "  5. Generate captions — fine-tuned ICL model"
        echo "  6. Generate captions — base model (comparison)"
        echo "  7. Check GPU status"
        echo "  0. Exit"
        echo "  ─────────────────────────────────────────────────"
        read -rp "  Choice: " choice || true

        case "${choice}" in
            1) action_preview_prompt ;;
            2) action_train_full     ;;
            3) action_train_quick    ;;
            4) action_eval_only      ;;
            5) action_infer_single   ;;
            6) action_infer_base_model ;;
            7) action_gpu_status     ;;
            0) echo ""; echo "Goodbye! 再見 👋"; echo ""; break ;;
            *) echo "  ⚠️  Invalid choice, try again." ;;
        esac
    done
}

# Direct invocation (non-interactive CI / scripted use)
case "${1:-menu}" in
    train) print_header; check_env; action_train_full ;;
    infer) print_header; check_env; action_infer_single ;;
    eval)  print_header; check_env; action_eval_only ;;
    menu)  run_menu ;;
    *)
        echo "Usage: $0 [train|infer|eval|menu]"
        exit 1
        ;;
esac
