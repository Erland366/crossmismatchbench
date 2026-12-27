#!/bin/bash
#SBATCH -J e15-a100-p2diag
#SBATCH -A cscc-users
#SBATCH -p cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 02:00:00
#SBATCH --open-mode=append
#SBATCH --exclude=gpu-03,gpu-04,gpu-08,gpu-49,gpu-52,gpu-54
#SBATCH -o /nfs-stor/qirong.ho/erland/crossmismatchbench/runs/e15/a100-triton-diag-bf16-rpr-false/logs/%x-%j.out
# Phase 2 diagnostic-only A100 controls: allow_bf16_reduced_precision_reduction=False.
# Standing rule (global #8): A100 out-of-the-box defaults remain the sole clean deployment reference;
# these runs are diagnostic attribution measurements ONLY (never a mitigation).
#
# Runs:
#   Part A (PyTorch E5): score-mode GSM8K (32 prompts + 4 step captures) on runs/e5/a100/gen-gsm8k-reference
#                        continuations with --bf16-reduced-precision-reduction false ->
#                        runs/e5/a100-diag-bf16-rpr-false/score-gsm8k-eager
#   Part B (vLLM E15):   serial-1 and batch-1 replayed --from-reference runs/e15/a100-triton/{serial-1,batch-1}
#                        with --bf16-reduced-precision-reduction false ->
#                        runs/e15/a100-triton-diag-bf16-rpr-false/{serial-1,batch-1}
#
# Resumable across CIAI preemption requeues. Ends with E15_PHASE2_DIAG_A100_DONE.
set -euo pipefail

WS=/nfs-stor/qirong.ho/erland/crossmismatchbench
E5_REF_ROOT=$WS/runs/e5/a100
E5_OUT=$WS/runs/e5/a100-diag-bf16-rpr-false
E15_REF_DIR="${E15_REF_ROOT:-$WS/runs/e15/a100-triton-clean}"
E15_OUT_DIR="${E15_DIAG_OUT:-$WS/runs/e15/a100-triton-diag-bf16-rpr-false}"
ATTN=TRITON_ATTN
KV_NEEDED=24000
MODEL_REV=4699cc75b550f9c6f3173fb80f4703b62d946aa5

fail() { echo "E15_PHASE2_FAIL: $*"; exit 1; }
cd "$WS"
: "${CUDA_VISIBLE_DEVICES:?E15_PHASE2_FAIL: Slurm did not set CUDA_VISIBLE_DEVICES}"
mkdir -p "$E5_OUT" "$E15_OUT_DIR/logs" "$E15_OUT_DIR/compare"

echo "== host and GPU"
hostname; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

# -----------------------------------------------------------------------------
# Part A: PyTorch E5 diagnostic (allow_bf16_reduced_precision_reduction=False)
# -----------------------------------------------------------------------------
echo "== Part A: PyTorch E5 GSM8K diagnostic (bf16_reduced_precision_reduction=false)"
if [ ! -f "$E5_OUT/SHA256SUMS" ]; then
  (
    set -euo pipefail
    source /nfs-stor/qirong.ho/erland/deadline_runs/env.sh
    : "${PY:?env.sh did not set PY}" "${HF_HOME:?env.sh did not set HF_HOME}"
    export PYTHONPATH=$WS/src PATH=$(dirname "$PY"):$PATH HF_HUB_OFFLINE=1
    MODEL=$HF_HOME/hub/models--unsloth--Llama-3.1-8B-Instruct/snapshots/$MODEL_REV
    [ -f "$MODEL/config.json" ] || fail "missing model at $MODEL"
    [ -f "$E5_REF_ROOT/gen-gsm8k-reference/tokens.json" ] || fail "missing E5 A100 continuations at $E5_REF_ROOT/gen-gsm8k-reference"

    E5_RUN=$E5_OUT/score-gsm8k-eager
    if [ -f "$E5_RUN/record.json" ]; then
      echo "skip completed PyTorch E5 diagnostic run"
    else
      if [ -e "$E5_RUN" ]; then
        mv "$E5_RUN" "$E5_OUT/preempted-score-gsm8k-eager-${SLURM_JOB_ID:-requeue}-$(date +%s)"
      fi
      python scripts/run_workload.py \
        --run-dir "$E5_RUN" \
        --role target \
        --model-path "$MODEL" \
        --model-id unsloth/Llama-3.1-8B-Instruct \
        --revision "$MODEL_REV" \
        --vendor nvidia \
        --device-name A100 \
        --generation a100-mi210 \
        --component model_impl=hf:5.13.0 \
        --component attention=eager:2.7.1 \
        --component gemm=cuBLASLt:torch2.7.1+cu128 \
        --setting dtype=bf16 \
        --setting batch_size=1 \
        --setting kv_cache=false \
        --workload-name e5-gsm8k \
        --track inference \
        --mode score \
        --prompts workloads/e5/gsm8k32-answernumber.json \
        --continuations-from "$E5_REF_ROOT/gen-gsm8k-reference" \
        --logit-prompts 32 \
        --probe-prompts 4 \
        --capture-steps all \
        --sites sites/llama-3.1-8b.yaml \
        --inventory inventories/llama-3.1-8b/hf-a100.yaml \
        --device cuda:0 \
        --bf16-reduced-precision-reduction false \
        > "$E5_OUT/score-gsm8k-eager.log" 2>&1 \
        || fail "PyTorch E5 diagnostic failed, see $E5_OUT/score-gsm8k-eager.log"
      grep -q '"bf16_reduced_precision_reduction": "False"' "$E5_RUN/record.json" \
        || fail "PyTorch E5 record.json does not confirm bf16_reduced_precision_reduction=False"
    fi

    if [ ! -f "$E5_OUT/cmp-default-vs-flag-off.json" ]; then
      python scripts/compare_runs.py \
        --reference "$E5_REF_ROOT/score-gsm8k-reference-eager" \
        --target "$E5_RUN" \
        --kind calibration \
        --purpose "diagnostic: allow_bf16_reduced_precision_reduction=False on A100" \
        --sites sites/llama-3.1-8b.yaml \
        --reference-inventory inventories/llama-3.1-8b/hf-a100.yaml \
        --target-inventory inventories/llama-3.1-8b/hf-a100.yaml \
        --out "$E5_OUT/cmp-default-vs-flag-off.json" \
        || fail "PyTorch E5 calibration comparison failed"
    fi
    (cd "$E5_OUT" && find . -type f ! -name SHA256SUMS ! -path './preempted-*' -print0 | xargs -0 sha256sum > SHA256SUMS)
  )
  echo "ok Part A (PyTorch E5 diagnostic)"
else
  echo "skip completed Part A ($E5_OUT/SHA256SUMS exists)"
fi

# -----------------------------------------------------------------------------
# Part B: vLLM E15 diagnostic (allow_bf16_reduced_precision_reduction=False)
# -----------------------------------------------------------------------------
echo "== Part B: vLLM E15 serial-1 and batch-1 diagnostic (bf16_reduced_precision_reduction=false)"
if [ ! -f "$E15_OUT_DIR/SHA256SUMS" ]; then
  (
    set -euo pipefail
    source scripts/e15/a100_version.sh
    VENV=$WS/$E15_VENV
    [ -x "$VENV/bin/python" ] || fail "no environment at $VENV, run scripts/e15/setup_a100.sh"
    [ -f "$E15_REF_DIR/SHA256SUMS" ] || fail "Phase 1 reference not complete at $E15_REF_DIR"

    HF_HOME=$(set +eu; source /nfs-stor/qirong.ho/erland/deadline_runs/env.sh > /dev/null; printf %s "$HF_HOME")
    [ -n "$HF_HOME" ] || fail "env.sh did not set HF_HOME"
    for v in $(compgen -v VLLM_) $(compgen -v TORCH_) $(compgen -v PYTORCH_); do unset "$v"; done
    unset PYTHONPATH PYTHONHOME VIRTUAL_ENV LD_LIBRARY_PATH LD_PRELOAD
    CACHE=$WS/runs/e15/a100-triton-diag-cache/$SLURM_JOB_ID
    mkdir -p "$CACHE"
    export HF_HOME HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 PYTHONNOUSERSITE=1
    export PATH=$VENV/bin:$PATH TRITON_CACHE_DIR=$CACHE/triton VLLM_CACHE_ROOT=$CACHE/vllm
    export VLLM_ATTENTION_BACKEND=$ATTN E15_ATTENTION=$ATTN
    export VLLM_ENABLE_V1_MULTIPROCESSING=0

    if [ -f runs/e15/a100_cmb_git.txt ]; then
      CMB_GIT_COMMIT=$(head -n 1 runs/e15/a100_cmb_git.txt)
      CMB_GIT_DIRTY=$([ "$(wc -l < runs/e15/a100_cmb_git.txt)" -gt 1 ] && echo true || echo false)
    elif git rev-parse HEAD >/dev/null 2>&1; then
      CMB_GIT_COMMIT=$(git rev-parse HEAD)
      CMB_GIT_DIRTY=$([ -n "$(git status --porcelain)" ] && echo true || echo false)
    else
      CMB_GIT_COMMIT=unknown
      CMB_GIT_DIRTY=unknown
    fi
    export CMB_GIT_COMMIT CMB_GIT_DIRTY

    MODEL=$HF_HOME/hub/models--unsloth--Llama-3.1-8B-Instruct/snapshots/$MODEL_REV
    [ -f "$MODEL/config.json" ] || fail "missing model at $MODEL"

    for name in serial-1 batch-1; do
      echo "-- vLLM diagnostic $name"
      if [ -f "$E15_OUT_DIR/$name/SHA256SUMS" ] && PYTHONPATH="$WS/src" python -m crossmismatchbench.cli verify "$E15_OUT_DIR/$name" >/dev/null 2>&1; then
        echo "skip completed vLLM diagnostic $name (verified)"
        continue
      fi
      if [ -e "$E15_OUT_DIR/$name" ]; then
        mv "$E15_OUT_DIR/$name" "$E15_OUT_DIR/preempted-$name-${SLURM_JOB_ID:-requeue}-$(date +%s)"
      fi
      PYTHONPATH="$WS/src" python -m crossmismatchbench.cli record \
        --from-reference "$E15_REF_DIR/$name" \
        --model "$MODEL" \
        --attention "$ATTN" \
        --bf16-reduced-precision-reduction false \
        --out "$E15_OUT_DIR/$name" \
        > "$E15_OUT_DIR/$name.log" 2>&1 \
        || fail "vLLM diagnostic $name failed, see $E15_OUT_DIR/$name.log"
      grep -q '"bf16_reduced_precision_reduction": "False"' "$E15_OUT_DIR/$name/record.json" \
        || fail "$name record.json does not confirm bf16_reduced_precision_reduction=False"
      kv=$(grep -o "GPU KV cache size: [0-9,]*" "$E15_OUT_DIR/$name.log" | tr -cd 0-9)
      [ "${kv:-0}" -ge "$KV_NEEDED" ] \
        || fail "$name: KV cache of ${kv:-unknown} tokens, want $KV_NEEDED"
      PYTHONPATH="$WS/src" python -m crossmismatchbench.cli verify "$E15_OUT_DIR/$name" \
        || fail "verify $name"
    done

    for name in serial-1 batch-1; do
      cmp_dir="$E15_OUT_DIR/compare/default-vs-flag-off-$name"
      if [ ! -f "$cmp_dir/summary.json" ]; then
        if [ -e "$cmp_dir" ]; then
          mv "$cmp_dir" "$E15_OUT_DIR/compare/preempted-$name-${SLURM_JOB_ID:-requeue}-$(date +%s)"
        fi
        PYTHONPATH="$WS/src" python -m crossmismatchbench.cli compare \
          "$E15_REF_DIR/$name" "$E15_OUT_DIR/$name" \
          --out "$cmp_dir" \
          || fail "compare default vs flag-off $name"
      fi
      cat "$cmp_dir/report.md"
    done

    (cd "$E15_OUT_DIR" && find . -type f ! -name SHA256SUMS ! -path './logs/*' ! -path './preempted-*' -print0 | xargs -0 sha256sum > SHA256SUMS)
  )
  echo "ok Part B (vLLM E15 diagnostic)"
else
  echo "skip completed Part B ($E15_OUT_DIR/SHA256SUMS exists)"
fi

du -sh "$E5_OUT" "$E15_OUT_DIR"
echo E15_PHASE2_DIAG_A100_DONE
