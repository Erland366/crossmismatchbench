#!/usr/bin/env bash
# E9 truncation checks on the MI210 (Q66, Q67; approved 2026-10-12): generate runs with the E5 MI210 stack.
#   scripts/e9/mi210_generate.sh <math|humaneval> <gpu> <run_dir> [prompts max_new_tokens]
# The optional pair overrides the prompts file and token limit (smoke tests; the Q70 2,048-token check).
# Run from the repo root with .venv activated. Refuses to overwrite a run dir (run_workload.py).
set -euo pipefail
task=$1 gpu=$2 run_dir=$3
export HF_HUB_OFFLINE=1 HF_HOME=/vast/users/qirong.ho/erland/deadline_runs/hf-home HIP_VISIBLE_DEVICES=$gpu
REV=4699cc75b550f9c6f3173fb80f4703b62d946aa5
MODEL=$HF_HOME/hub/models--unsloth--Llama-3.1-8B-Instruct/snapshots/$REV
case $task in
  math) prompts=workloads/e9/math32.json; new_tokens=1024 ;;  # Q66
  humaneval) prompts=workloads/e9/humaneval32.json; new_tokens=512 ;;  # Q67
  *) echo "unknown task $task" >&2; exit 2 ;;
esac
if [ $# -eq 5 ]; then prompts=$4 new_tokens=$5; elif [ $# -ne 3 ]; then echo "expected 3 or 5 arguments" >&2; exit 2; fi
python scripts/run_workload.py --run-dir "$run_dir" --role target --model-path "$MODEL" \
  --model-id unsloth/Llama-3.1-8B-Instruct --revision $REV --vendor amd --device-name MI210 --generation a100-mi210 \
  --component model_impl=hf:5.13.0 --component attention=eager:2.7.1 \
  --component gemm=hipBLASLt:torch2.7.1+rocm6.3:cuBLASLt \
  --setting dtype=bf16 --setting batch_size=1 --setting kv_cache=false \
  --workload-name "e9-$task" --track inference --prompts "$prompts" --device cuda:0 \
  --mode generate --max-new-tokens $new_tokens --logit-prompts 0
