#!/usr/bin/env bash
# E5 pilot, A100 side (docs/pilots/E5-llama-a100-mi210.md, approved 2026-10-11). NOT YET RUN on an A100.
#   scripts/e5/a100.sh generate <mmlu|gsm8k> <reference|self_repeat> <gpu> <run_dir>
#   scripts/e5/a100.sh score    <mmlu|gsm8k> <reference|self_repeat> <gpu> <run_dir> <continuations_run> <eager|sdpa>
# Same as scripts/e5/mi210.sh except vendor, device, GEMM library, roles and the attention argument.
# Needs: torch 2.7.1 (CUDA 12.8 build), transformers 5.13.0, the model at revision $REV under $HF_HOME,
# and inventories/llama-3.1-8b/hf-a100.yaml checked on this machine (pilot step 0).
set -euo pipefail
mode=$1 task=$2 role=$3 gpu=$4 run_dir=$5
: "${HF_HOME:?set HF_HOME to the Hugging Face cache holding the model}"
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$gpu
REV=4699cc75b550f9c6f3173fb80f4703b62d946aa5
MODEL=$HF_HOME/hub/models--unsloth--Llama-3.1-8B-Instruct/snapshots/$REV
case $task in
  mmlu) prompts=workloads/e5/mmlu32.json; new_tokens=1 ;;
  gsm8k) prompts=workloads/e5/gsm8k32-answernumber.json; new_tokens=512 ;;  # Q63, Q64
  *) echo "unknown task $task" >&2; exit 2 ;;
esac
attn=eager
[ "$mode" = score ] && attn=$7
case $attn in eager|sdpa) ;; *) echo "attention must be eager or sdpa" >&2; exit 2 ;; esac
common=(--run-dir "$run_dir" --role "$role" --model-path "$MODEL" --model-id unsloth/Llama-3.1-8B-Instruct
  --revision $REV --vendor nvidia --device-name A100 --generation a100-mi210
  --component model_impl=hf:5.13.0 --component attention=$attn:2.7.1
  --component gemm=cuBLASLt:torch2.7.1+cu128
  --setting dtype=bf16 --setting batch_size=1 --setting kv_cache=false
  --workload-name "e5-$task" --track inference --prompts "$prompts" --device cuda:0)
if [ "$mode" = generate ]; then
  python scripts/run_workload.py "${common[@]}" --mode generate --max-new-tokens $new_tokens --logit-prompts 0
elif [ "$mode" = score ]; then
  conts=$6
  probe=0; [ "$task" = gsm8k ] && probe=4
  python scripts/run_workload.py "${common[@]}" --mode score --continuations-from "$conts" --logit-prompts 32 \
    --probe-prompts $probe --capture-steps "$([ $probe -gt 0 ] && echo all || echo none)" \
    --sites sites/llama-3.1-8b.yaml --inventory inventories/llama-3.1-8b/hf-a100.yaml
else
  echo "unknown mode $mode" >&2; exit 2
fi
