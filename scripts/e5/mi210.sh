#!/usr/bin/env bash
# E5 pilot, MI210 side (docs/pilots/E5-llama-a100-mi210.md, approved 2026-10-11).
#   scripts/e5/mi210.sh generate <mmlu|gsm8k> <target|self_repeat> <gpu> <run_dir>
#   scripts/e5/mi210.sh score    <mmlu|gsm8k> <role> <gpu> <run_dir> <continuations_run>
# Run from the repo root with .venv activated. Refuses to overwrite a run dir (run_workload.py).
set -euo pipefail
mode=$1 task=$2 role=$3 gpu=$4 run_dir=$5
export HF_HUB_OFFLINE=1 HF_HOME=/vast/users/qirong.ho/erland/deadline_runs/hf-home HIP_VISIBLE_DEVICES=$gpu
REV=4699cc75b550f9c6f3173fb80f4703b62d946aa5
MODEL=$HF_HOME/hub/models--unsloth--Llama-3.1-8B-Instruct/snapshots/$REV
case $task in
  mmlu) prompts=workloads/e5/mmlu32.json; new_tokens=1 ;;
  gsm8k) prompts=workloads/e5/gsm8k32-answernumber.json; new_tokens=512 ;;  # Q63, Q64
  *) echo "unknown task $task" >&2; exit 2 ;;
esac
common=(--run-dir "$run_dir" --role "$role" --model-path "$MODEL" --model-id unsloth/Llama-3.1-8B-Instruct
  --revision $REV --vendor amd --device-name MI210 --generation a100-mi210
  --component model_impl=hf:5.13.0 --component attention=eager:2.7.1
  --component gemm=hipBLASLt:torch2.7.1+rocm6.3:cuBLASLt
  --setting dtype=bf16 --setting batch_size=1 --setting kv_cache=false
  --workload-name "e5-$task" --track inference --prompts "$prompts" --device cuda:0)
if [ "$mode" = generate ]; then
  python scripts/run_workload.py "${common[@]}" --mode generate --max-new-tokens $new_tokens --logit-prompts 0
elif [ "$mode" = score ]; then
  conts=$6
  probe=0; [ "$task" = gsm8k ] && probe=4
  python scripts/run_workload.py "${common[@]}" --mode score --continuations-from "$conts" --logit-prompts 32 \
    --probe-prompts $probe --capture-steps "$([ $probe -gt 0 ] && echo all || echo none)" \
    --sites sites/llama-3.1-8b.yaml --inventory inventories/llama-3.1-8b/hf-mi210.yaml
else
  echo "unknown mode $mode" >&2; exit 2
fi
