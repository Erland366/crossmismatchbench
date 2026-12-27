#!/bin/bash
#SBATCH -J e15-a100-cmb
#SBATCH -A cscc-users
#SBATCH -p cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 02:00:00
#SBATCH --open-mode=append
#SBATCH --exclude=gpu-03,gpu-04,gpu-08,gpu-49,gpu-52,gpu-54
#SBATCH -o /nfs-stor/qirong.ho/erland/crossmismatchbench/runs/e15/a100-triton-clean/logs/%x-%j.out
# E15, A100 side via `cmb` (scripts/e15/a100_version.sh) on one CIAI A100 (docs/pilots/E15-vllm-mi210.md).
# Records four runs with explicit TRITON_ATTN: serial twice, batch twice, each in its own process, into
# runs/e15/a100-triton/<batching>-<1|2>, verifies each bundle, and runs self-repeat & batching comparisons.
#
# Commands, from Erland's Mac (AMD_cluster and AkhmedCIAI1 are its ssh aliases). R and W hold the two repo folders:
#   R=/vast/users/qirong.ho/erland/Python_project/crossmismatchbench; W=/nfs-stor/qirong.ho/erland/crossmismatchbench
# 1. Copy source, scripts and workloads:
#   ssh AMD_cluster "cd $R && mkdir -p runs/e15 && { git rev-parse HEAD; git status --porcelain src/crossmismatchbench scripts/e15 workloads/e5; } > runs/e15/a100_cmb_git.txt && tar czf - runs/e15/a100_cmb_git.txt src/crossmismatchbench workloads/e5/{mmlu32.json,mmlu32.json.manifest.json,gsm8k32-answerline.json,gsm8k32-answerline.json.manifest.json} scripts/e15/{check_a100_stack.py,setup_a100.sh,a100_version.sh,a100_cmb.sbatch,a100.lock.txt,a100_weights.sha256}" | ssh AkhmedCIAI1 "mkdir -p $W/runs/e15/a100-triton/logs && tar xzf - -C $W && echo COPY OK"
# 2. Set up, once (about 5 GB of downloads; skip if already set up for a100.sbatch; must end E15_SETUP_OK):
#   ssh AkhmedCIAI1 "cd $W && E15_SKIP_INPUTS_SHA=1 bash scripts/e15/setup_a100.sh"
# 3. Submit (default E15_LOGIT_PROMPTS=all saves ~1.3 GB full logits per run; pass --export=ALL,E15_LOGIT_PROMPTS=8 for ~160 MB/run):
#   ssh AkhmedCIAI1 "cd $W && mkdir -p runs/e15/a100-triton/logs && sbatch scripts/e15/a100_cmb.sbatch"
# 4. Check (finished when the log shows E15_A100_CMB_DONE; any problem prints E15_FAIL):
#   ssh AkhmedCIAI1 "squeue -u \$USER -n e15-a100-cmb; cat $W/runs/e15/a100-triton/logs/e15-a100-cmb-*.out"
# 5. Copy back (~5 GB with E15_LOGIT_PROMPTS=all, or ~640 MB with =8) and verify:
#   ssh AkhmedCIAI1 "cd $W/runs/e15 && tar cf - a100-triton" | ssh AMD_cluster "cd $R/runs/e15 && test ! -e a100-triton && tar xf - && cd a100-triton && sha256sum -c --quiet SHA256SUMS && echo RESULTS OK"
# 6. On the AMD cluster (replay MI210 from the A100 reference bundles and compare):
#   bash scripts/e15/run_mi210_triton.sh --gpu "${HIP_VISIBLE_DEVICES:-0}" --ref-root runs/e15/a100-triton --out runs/e15/mi210-triton-from-a100
set -euo pipefail

# The attention backend is named, not left to vLLM: by itself vLLM takes FLASH_ATTN on an A100, and AMD's image takes
# ROCM_ATTN. TRITON_ATTN is one algorithm, in one unchanged source file, that both have. The comparison is fair only if
# the MI210 runs also use --attention TRITON_ATTN with VLLM_ROCM_USE_AITER=0 (set by containers/run.conf).
ATTN=TRITON_ATTN
LOGIT_PROMPTS="${E15_LOGIT_PROMPTS:-all}"
# With room for all 64 requests at full length (6,270 prompt + 16,416 new tokens, rounded up to blocks), no request is
# ever evicted and computed again, so 40 GB against 64 GB of memory does not change the batches.
KV_NEEDED=24000
WS=/nfs-stor/qirong.ho/erland/crossmismatchbench
OUT="${E15_OUT:-$WS/runs/e15/a100-triton-clean}"
MODEL_ID=unsloth/Llama-3.1-8B-Instruct
MODEL_REV=4699cc75b550f9c6f3173fb80f4703b62d946aa5

fail() { echo "E15_FAIL: $*"; exit 1; }
cd "$WS"
source scripts/e15/a100_version.sh
VENV=$WS/$E15_VENV
[ -x "$VENV/bin/python" ] || fail "no environment at $VENV, run scripts/e15/setup_a100.sh"
: "${CUDA_VISIBLE_DEVICES:?E15_FAIL: Slurm did not set CUDA_VISIBLE_DEVICES}"   # kept as Slurm set it
mkdir -p "$OUT" "$OUT/logs"
if [ -f "$OUT/SHA256SUMS" ]; then
  echo "E15_A100_CMB_ALREADY_DONE ($OUT/SHA256SUMS exists)"
  exit 0
fi

# Only the model cache path comes from the paper's settings; its Python, its paths and the login shell's are left out.
HF_HOME=$(set +eu; source /nfs-stor/qirong.ho/erland/deadline_runs/env.sh > /dev/null; printf %s "$HF_HOME")
[ -n "$HF_HOME" ] || fail "env.sh did not set HF_HOME"
for v in $(compgen -v VLLM_) $(compgen -v TORCH_) $(compgen -v PYTORCH_); do unset "$v"; done
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV LD_LIBRARY_PATH LD_PRELOAD   # a host CUDA library must not replace the wheels' own
CACHE=$WS/runs/e15/a100-triton-cache/$SLURM_JOB_ID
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
  fail "missing runs/e15/a100_cmb_git.txt and not a git checkout"
fi
export CMB_GIT_COMMIT CMB_GIT_DIRTY

echo "== checks"
hostname; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
for p in workloads/e5/mmlu32.json workloads/e5/gsm8k32-answerline.json src/crossmismatchbench/cli.py; do
  [ -f "$p" ] || fail "missing required file $p"
done
MODEL=$HF_HOME/hub/models--unsloth--Llama-3.1-8B-Instruct/snapshots/$MODEL_REV
[ -f "$MODEL/config.json" ] || fail "no model at $MODEL"
(cd "$MODEL" && sha256sum -c --quiet "$WS/scripts/e15/a100_weights.sha256") || fail "the model files differ from the E5 ones"
command -v gcc > /dev/null || command -v clang > /dev/null || fail "Triton needs gcc or clang on this node"
python scripts/e15/check_a100_stack.py "$OUT/stack.json" || fail "stack check, see above"
cp "$VENV/frozen.txt" "$VENV/wheel.sha256" "$OUT/"

for n in 1 2; do
  for b in serial batch; do
    echo "== $b-$n"
    if [ -f "$OUT/$b-$n/SHA256SUMS" ] && PYTHONPATH="$WS/src" python -m crossmismatchbench.cli verify "$OUT/$b-$n" >/dev/null 2>&1; then
      echo "skip completed $b-$n (verified)"
      continue
    fi
    if [ -e "$OUT/$b-$n" ]; then
      mv "$OUT/$b-$n" "$OUT/preempted-$b-$n-${SLURM_JOB_ID:-requeue}-$(date +%s)"
    fi
    EXTRA_ARGS=()
    if [ "$b" = "batch" ]; then
      # Score batch runs on serial-1's continuations so serial-1 vs batch-1 compares score logprobs on identical tokens.
      EXTRA_ARGS=(--continuations-from "$OUT/serial-1")
    fi
    PYTHONPATH="$WS/src" python -m crossmismatchbench.cli record \
      --model "$MODEL" \
      --model-id "$MODEL_ID" \
      --revision "$MODEL_REV" \
      --prompts mmlu:workloads/e5/mmlu32.json:1:mmlu \
      --prompts gsm8k:workloads/e5/gsm8k32-answerline.json:512:gsm8k \
      --dtype bfloat16 \
      --batching "$b" \
      --attention "$ATTN" \
      --mode both \
      --top-k 20 \
      --logit-prompts "$LOGIT_PROMPTS" \
      "${EXTRA_ARGS[@]}" \
      --out "$OUT/$b-$n" \
      > "$OUT/$b-$n.log" 2>&1 \
      || fail "$b-$n, see $OUT/$b-$n.log"
    grep -q "\"attention_backend\": \"$ATTN\"" "$OUT/$b-$n/record.json" \
      || fail "$b-$n record.json does not confirm attention_backend=$ATTN"
    kv=$(grep -o "GPU KV cache size: [0-9,]*" "$OUT/$b-$n.log" | tr -cd 0-9)
    [ "${kv:-0}" -ge "$KV_NEEDED" ] \
      || fail "$b-$n: KV cache of ${kv:-unknown} tokens, want $KV_NEEDED"
    PYTHONPATH="$WS/src" python -m crossmismatchbench.cli verify "$OUT/$b-$n" \
      || fail "verify $b-$n"
    echo "ok $b-$n"
  done
done

echo "== repeats, then batching alone"
for pair in "serial-1 serial-2" "batch-1 batch-2" "serial-1 batch-1"; do
  set -- $pair
  echo "-- compare $1 vs $2"
  if [ -f "$OUT/compare/$1-vs-$2/summary.json" ]; then
    echo "skip completed compare $1-vs-$2"
  else
    if [ -e "$OUT/compare/$1-vs-$2" ]; then
      mv "$OUT/compare/$1-vs-$2" "$OUT/compare/preempted-$1-vs-$2-${SLURM_JOB_ID:-requeue}-$(date +%s)"
    fi
    PYTHONPATH="$WS/src" python -m crossmismatchbench.cli compare \
      "$OUT/$1" "$OUT/$2" \
      --out "$OUT/compare/$1-vs-$2" \
      || fail "compare $1 vs $2"
  fi
  cat "$OUT/compare/$1-vs-$2/report.md"
done

(cd "$OUT" && find . -type f ! -name SHA256SUMS ! -path './logs/*' ! -path './preempted-*' -print0 | xargs -0 sha256sum > SHA256SUMS)
du -sh "$OUT"
echo E15_A100_CMB_DONE
