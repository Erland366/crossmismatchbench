#!/bin/bash
# E15, MI210 side via `cmb` inside containers/vllm-rocm.sif (via `gpu-run`) with explicit TRITON_ATTN.
#
# Modes:
#   1. Standalone MI210 runs (serial-1, serial-2, batch-1, batch-2) + self-repeat & batching comparisons:
#        bash scripts/e15/run_mi210_triton.sh [--gpu N] [--out runs/e15/mi210-triton]
#   2. Full replay from a copied-back A100 bundle root (serial-1/2, batch-1/2) + self-repeat & cross-vendor comparisons:
#        bash scripts/e15/run_mi210_triton.sh --ref-root runs/e15/a100-triton [--gpu N] [--out runs/e15/mi210-triton]
#   3. Single-run replay from one A100 reference bundle + cross-vendor comparison:
#        bash scripts/e15/run_mi210_triton.sh --from-reference runs/e15/a100-triton/serial-1 [--gpu N] [--out runs/e15/mi210-triton/serial-1]
#
# Queue example (from repo root):
#   gpu-pool submit --name xmb_e15_mi210_triton --gpus 1 -- 'bash scripts/e15/run_mi210_triton.sh --gpu $HIP_VISIBLE_DEVICES'
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO"

GPU="${HIP_VISIBLE_DEVICES:-0}"
OUT="runs/e15/mi210-triton"
OUT_EXPLICIT=0
REF_ROOT=""
FROM_REF=""
ATTN="TRITON_ATTN"
LOGIT_PROMPTS="all"
LOGIT_PROMPTS_EXPLICIT=0
MODEL_ID="unsloth/Llama-3.1-8B-Instruct"
MODEL_REV="4699cc75b550f9c6f3173fb80f4703b62d946aa5"
HF_CACHE="${HF_HOME:-/vast/users/qirong.ho/.cache/huggingface}"
MODEL="$HF_CACHE/hub/models--unsloth--Llama-3.1-8B-Instruct/snapshots/$MODEL_REV"

usage() {
  sed -n '2,13p' "$0"
  exit "${1:-0}"
}

fail() {
  echo "E15_MI210_FAIL: $*" >&2
  exit 1
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --gpu)
      [ "$#" -ge 2 ] || fail "--gpu requires an argument"
      GPU="$2"; shift 2 ;;
    --out)
      [ "$#" -ge 2 ] || fail "--out requires an argument"
      OUT="$2"; OUT_EXPLICIT=1; shift 2 ;;
    --ref-root)
      [ "$#" -ge 2 ] || fail "--ref-root requires an argument"
      REF_ROOT="$2"; shift 2 ;;
    --from-reference)
      [ "$#" -ge 2 ] || fail "--from-reference requires an argument"
      FROM_REF="$2"; shift 2 ;;
    --attention)
      [ "$#" -ge 2 ] || fail "--attention requires an argument"
      ATTN="$2"; shift 2 ;;
    --logit-prompts)
      [ "$#" -ge 2 ] || fail "--logit-prompts requires an argument"
      LOGIT_PROMPTS="$2"; LOGIT_PROMPTS_EXPLICIT=1; shift 2 ;;
    --model)
      [ "$#" -ge 2 ] || fail "--model requires an argument"
      MODEL="$2"; shift 2 ;;
    -h|--help)
      usage 0 ;;
    *)
      fail "unknown argument: $1" ;;
  esac
done

if [ -n "$REF_ROOT" ] && [ -n "$FROM_REF" ]; then
  fail "pass at most one of --ref-root and --from-reference"
fi

# Prerequisites
command -v gpu-run > /dev/null || fail "gpu-run not found on PATH"
[ -f "$REPO/containers/vllm-rocm.sif" ] || fail "missing $REPO/containers/vllm-rocm.sif"
CMB_PYTHON="$REPO/.venv/bin/python"
[ -x "$CMB_PYTHON" ] || fail "missing $CMB_PYTHON (create with: uv venv .venv && uv pip install -p .venv/bin/python -e '.[dev]')"
[ -f "$MODEL/config.json" ] || fail "missing model snapshot at $MODEL"
(cd "$MODEL" && sha256sum -c --quiet "$REPO/scripts/e15/a100_weights.sha256") \
  || fail "model files at $MODEL differ from scripts/e15/a100_weights.sha256"

cmb_host() {
  PYTHONPATH="$REPO/src" "$CMB_PYTHON" -m crossmismatchbench.cli "$@"
}

record_from_ref() {
  local ref_dir="$1"
  local tgt_dir="$2"
  local tag="$3"
  [ -d "$ref_dir" ] || fail "reference run directory not found: $ref_dir"
  [ ! -e "$tgt_dir" ] || fail "refusing to overwrite existing output: $tgt_dir"
  cmb_host verify "$ref_dir" || fail "reference bundle failed verify: $ref_dir"
  local extra_args=()
  if [ "$LOGIT_PROMPTS_EXPLICIT" -eq 1 ]; then
    extra_args=(--logit-prompts "$LOGIT_PROMPTS")
  fi
  echo "== replay $tag (from $ref_dir -> $tgt_dir, attention=$ATTN, gpu=$GPU)"
  gpu-run --gpu "$GPU" --log "e15_mi210_triton_${tag}" --image vllm -- \
    python3 -m crossmismatchbench.cli record \
      --from-reference "$ref_dir" \
      --model "$MODEL" \
      --attention "$ATTN" \
      "${extra_args[@]}" \
      --out "$tgt_dir" \
    || fail "record failed for $tag"
  cmb_host verify "$tgt_dir" || fail "target bundle failed verify: $tgt_dir"
}

record_fresh() {
  local batching="$1"
  local tgt_dir="$2"
  local tag="$3"
  local cont_from="${4:-}"
  [ ! -e "$tgt_dir" ] || fail "refusing to overwrite existing output: $tgt_dir"
  for p in workloads/e5/mmlu32.json workloads/e5/gsm8k32-answerline.json; do
    [ -f "$p" ] || fail "missing workload file: $p"
  done
  local extra_args=()
  if [ -n "$cont_from" ]; then
    extra_args=(--continuations-from "$cont_from")
  fi
  echo "== record $tag (batching=$batching, attention=$ATTN, gpu=$GPU -> $tgt_dir)"
  gpu-run --gpu "$GPU" --log "e15_mi210_triton_${tag}" --image vllm -- \
    python3 -m crossmismatchbench.cli record \
      --model "$MODEL" \
      --model-id "$MODEL_ID" \
      --revision "$MODEL_REV" \
      --prompts mmlu:workloads/e5/mmlu32.json:1:mmlu \
      --prompts gsm8k:workloads/e5/gsm8k32-answerline.json:512:gsm8k \
      --dtype bfloat16 \
      --batching "$batching" \
      --attention "$ATTN" \
      --mode both \
      --top-k 20 \
      --logit-prompts "$LOGIT_PROMPTS" \
      "${extra_args[@]}" \
      --out "$tgt_dir" \
    || fail "record failed for $tag"
  cmb_host verify "$tgt_dir" || fail "bundle failed verify: $tgt_dir"
}

compare_pair() {
  local ref_dir="$1"
  local tgt_dir="$2"
  local cmp_dir="$3"
  [ ! -e "$cmp_dir" ] || fail "refusing to overwrite existing comparison: $cmp_dir"
  echo "== compare $ref_dir vs $tgt_dir -> $cmp_dir"
  cmb_host compare "$ref_dir" "$tgt_dir" --out "$cmp_dir" \
    || fail "compare failed: $ref_dir vs $tgt_dir"
  cat "$cmp_dir/report.md"
}

if [ -n "$FROM_REF" ]; then
  ref_name=$(basename "${FROM_REF%/}")
  if [ "$OUT_EXPLICIT" -eq 1 ]; then
    tgt_dir="$OUT"
    cmp_dir="$(dirname "${OUT%/}")/compare/ref-vs-${ref_name}"
  else
    tgt_dir="$OUT/$ref_name"
    cmp_dir="$OUT/compare/ref-vs-${ref_name}"
  fi
  record_from_ref "$FROM_REF" "$tgt_dir" "$ref_name"
  compare_pair "$FROM_REF" "$tgt_dir" "$cmp_dir"
  echo "E15_MI210_TRITON_DONE ($tgt_dir)"
  exit 0
fi

# Four-run suite: serial-1, batch-1, serial-2, batch-2
for f in serial-1 serial-2 batch-1 batch-2 compare; do
  [ ! -e "$OUT/$f" ] || fail "$OUT/$f exists; nothing is overwritten"
done

for n in 1 2; do
  for b in serial batch; do
    name="${b}-${n}"
    if [ -n "$REF_ROOT" ]; then
      record_from_ref "$REF_ROOT/$name" "$OUT/$name" "$name"
    else
      if [ "$b" = "batch" ]; then
        record_fresh "$b" "$OUT/$name" "$name" "$OUT/serial-1"
      else
        record_fresh "$b" "$OUT/$name" "$name"
      fi
    fi
  done
done

echo "== MI210 self-repeats and batching"
compare_pair "$OUT/serial-1" "$OUT/serial-2" "$OUT/compare/serial-1-vs-serial-2"
compare_pair "$OUT/batch-1" "$OUT/batch-2" "$OUT/compare/batch-1-vs-batch-2"
compare_pair "$OUT/serial-1" "$OUT/batch-1" "$OUT/compare/serial-1-vs-batch-1"

if [ -n "$REF_ROOT" ]; then
  echo "== cross-vendor (reference vs MI210)"
  compare_pair "$REF_ROOT/serial-1" "$OUT/serial-1" "$OUT/compare/a100-vs-mi210-serial-1"
  compare_pair "$REF_ROOT/batch-1" "$OUT/batch-1" "$OUT/compare/a100-vs-mi210-batch-1"
fi

echo "E15_MI210_TRITON_DONE ($OUT)"
