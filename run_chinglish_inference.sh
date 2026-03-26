#!/bin/bash
# =============================================================================
#  run_chinglish_inference.sh
#
#  End-to-end inference pipeline for the Chinglish ICL + Humor-tuned Qwen model.
#
#  Runs all four inference conditions sequentially:
#    Step 1 — Standard English humor   (inference_humor.py,      base model)
#    Step 2 — Standard English humor   (inference_humor.py,      fine-tuned)
#    Step 3 — Chinglish ICL            (inference_chinglish.py,  base model)
#    Step 4 — Chinglish ICL            (inference_chinglish.py,  fine-tuned)
#    Step 5 — Side-by-side benchmark   (evaluate_chinglish_icl.py)
#
#  Usage:
#    bash run_chinglish_inference.sh                       # uses defaults below
#    bash run_chinglish_inference.sh --image path/to/img.png
#    bash run_chinglish_inference.sh --image path/to/img.png --style chinglish_sarcastic
#    bash run_chinglish_inference.sh --skip_eval           # skip Step 5
#    bash run_chinglish_inference.sh --help
#
#  Configurable variables (edit section below or pass as env vars):
#    IMAGE          path to the input image / image directory
#    HUMOR_MODEL    path to the humor fine-tuned checkpoint
#    ICL_MODEL      path to the Chinglish ICL fine-tuned checkpoint
#    STYLE          Chinglish style (default | chinglish_relatable |
#                                    chinglish_sarcastic | chinglish_absurd |
#                                    chinglish_deadpan)
#    NUM_CAPTIONS   captions to generate per image
#    OUTPUT_DIR     root output directory for generated captions
# =============================================================================

set -euo pipefail

# ── Default configuration ─────────────────────────────────────────────────────

IMAGE="${IMAGE:-./inference/image.png}"
HUMOR_MODEL="${HUMOR_MODEL:-./outputs/qwen2_7b_humor_sft}"
ICL_MODEL="${ICL_MODEL:-./outputs/chinglish_icl_sft/checkpoint-best}"
ICL_CONFIG="${ICL_CONFIG:-./configs/chinglish_icl_config.yaml}"
MODEL_CONFIG="${MODEL_CONFIG:-./configs/model_config.yaml}"
STYLE="${STYLE:-default}"
NUM_CAPTIONS="${NUM_CAPTIONS:-3}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/chinglish_inference_run}"
SKIP_EVAL="${SKIP_EVAL:-false}"

# ── Argument parsing ──────────────────────────────────────────────────────────

while [[ $# -gt 0 ]]; do
    case "$1" in
        --image)          IMAGE="$2";        shift 2 ;;
        --humor_model)    HUMOR_MODEL="$2";  shift 2 ;;
        --icl_model)      ICL_MODEL="$2";    shift 2 ;;
        --style)          STYLE="$2";        shift 2 ;;
        --num_captions)   NUM_CAPTIONS="$2"; shift 2 ;;
        --output_dir)     OUTPUT_DIR="$2";   shift 2 ;;
        --skip_eval)      SKIP_EVAL="true";  shift   ;;
        --help|-h)
            sed -n '2,30p' "$0"   # print the top comment block
            exit 0
            ;;
        *)
            echo "⚠️  Unknown argument: $1"
            echo "    Run '$0 --help' for usage."
            exit 1
            ;;
    esac
done

# ── Helpers ───────────────────────────────────────────────────────────────────

STEP=0

step_header() {
    STEP=$(( STEP + 1 ))
    echo ""
    echo "╔══════════════════════════════════════════════════════════════════╗"
    printf  "║  Step %-2s %-57s║\n" "${STEP}" "$1"
    echo "╚══════════════════════════════════════════════════════════════════╝"
}

check_file() {
    # Warn if path doesn't exist, but do not abort (model may be downloaded later)
    if [[ ! -e "$1" ]]; then
        echo "  ⚠️  Not found: $1  (continuing anyway)"
    fi
}

print_summary() {
    echo ""
    echo "╔══════════════════════════════════════════════════════════════════╗"
    echo "║            🎉  Chinglish Inference Pipeline — Complete           ║"
    echo "╠══════════════════════════════════════════════════════════════════╣"
    printf "║  Image           : %-46s║\n" "${IMAGE}"
    printf "║  Style           : %-46s║\n" "${STYLE}"
    printf "║  Captions/image  : %-46s║\n" "${NUM_CAPTIONS}"
    printf "║  Output root     : %-46s║\n" "${OUTPUT_DIR}"
    echo "╠══════════════════════════════════════════════════════════════════╣"
    echo "║  Output sub-dirs:                                                ║"
    printf "║    en_base/      English humor   (base model)  %-16s║\n" ""
    printf "║    en_tuned/     English humor   (fine-tuned)  %-16s║\n" ""
    printf "║    icl_base/     Chinglish ICL   (base model)  %-16s║\n" ""
    printf "║    icl_tuned/    Chinglish ICL   (fine-tuned)  %-16s║\n" ""
    if [[ "${SKIP_EVAL}" == "false" ]]; then
    printf "║    eval/         Benchmark report              %-16s║\n" ""
    fi
    echo "╚══════════════════════════════════════════════════════════════════╝"
    echo ""
}

# ── Pre-flight ────────────────────────────────────────────────────────────────

echo ""
echo "╔══════════════════════════════════════════════════════════════════╗"
echo "║   🀄  Chinglish ICL + Humor Qwen — Inference Pipeline            ║"
echo "╚══════════════════════════════════════════════════════════════════╝"
echo ""
echo "  Image       : ${IMAGE}"
echo "  Humor model : ${HUMOR_MODEL}"
echo "  ICL model   : ${ICL_MODEL}"
echo "  Style       : ${STYLE}"
echo "  Captions    : ${NUM_CAPTIONS}"
echo "  Output dir  : ${OUTPUT_DIR}"
echo "  Skip eval   : ${SKIP_EVAL}"
echo ""

check_file "${IMAGE}"
check_file "${ICL_CONFIG}"
check_file "${MODEL_CONFIG}"

mkdir -p "${OUTPUT_DIR}"

# ── Step 1: English humor — base model (baseline) ────────────────────────────

step_header "English humor — BASE model (baseline)"

python3 scripts/inference_humor.py \
    --image         "${IMAGE}" \
    --model_config  "${MODEL_CONFIG}" \
    --style         designed_1 \
    --num_captions  "${NUM_CAPTIONS}" \
    --output_dir    "${OUTPUT_DIR}/en_base" \
    --score_humor \
    --use_base_model

echo "  ✅  Results → ${OUTPUT_DIR}/en_base/"

# ── Step 2: English humor — fine-tuned model ─────────────────────────────────

step_header "English humor — FINE-TUNED model"

python3 scripts/inference_humor.py \
    --image         "${IMAGE}" \
    --model_path    "${HUMOR_MODEL}" \
    --model_config  "${MODEL_CONFIG}" \
    --style         designed_1 \
    --num_captions  "${NUM_CAPTIONS}" \
    --output_dir    "${OUTPUT_DIR}/en_tuned" \
    --score_humor

echo "  ✅  Results → ${OUTPUT_DIR}/en_tuned/"

# ── Step 3: Chinglish ICL — base model (no adapter) ──────────────────────────

step_header "Chinglish ICL — BASE model (no adapter)"

python3 scripts/inference_chinglish.py \
    --image         "${IMAGE}" \
    --config        "${ICL_CONFIG}" \
    --style         "${STYLE}" \
    --num_captions  "${NUM_CAPTIONS}" \
    --output_dir    "${OUTPUT_DIR}/icl_base" \
    --score_humor \
    --use_base_model

echo "  ✅  Results → ${OUTPUT_DIR}/icl_base/"

# ── Step 4: Chinglish ICL — fine-tuned model (main result) ───────────────────

step_header "Chinglish ICL — FINE-TUNED model (main result)"

python3 scripts/inference_chinglish.py \
    --image         "${IMAGE}" \
    --model_path    "${ICL_MODEL}" \
    --config        "${ICL_CONFIG}" \
    --style         "${STYLE}" \
    --num_captions  "${NUM_CAPTIONS}" \
    --output_dir    "${OUTPUT_DIR}/icl_tuned" \
    --score_humor

echo "  ✅  Results → ${OUTPUT_DIR}/icl_tuned/"

# ── Step 5: Side-by-side benchmark (optional) ────────────────────────────────

if [[ "${SKIP_EVAL}" == "false" ]]; then
    step_header "Side-by-side benchmark (evaluate_chinglish_icl.py)"

    # Decide image source flag: directory vs single file
    if [[ -d "${IMAGE}" ]]; then
        IMAGE_ARG="--image_dir ${IMAGE}"
    else
        # Wrap the single image in a temp directory so the eval script sees a dir
        TMPIMG_DIR=$(mktemp -d)
        EXT="${IMAGE##*.}"
        cp "${IMAGE}" "${TMPIMG_DIR}/image.${EXT}"
        IMAGE_ARG="--image_dir ${TMPIMG_DIR}"
    fi

    python3 scripts/evaluate_chinglish_icl.py \
        --model_path    "${HUMOR_MODEL}" \
        --icl_config    "${ICL_CONFIG}" \
        --model_config  "${MODEL_CONFIG}" \
        ${IMAGE_ARG} \
        --num_captions  "${NUM_CAPTIONS}" \
        --output_dir    "${OUTPUT_DIR}/eval"

    # Clean up temp dir if we created one
    if [[ -n "${TMPIMG_DIR:-}" ]]; then
        rm -rf "${TMPIMG_DIR}"
    fi

    echo "  ✅  Benchmark report → ${OUTPUT_DIR}/eval/"
fi

# ── Done ──────────────────────────────────────────────────────────────────────

print_summary
