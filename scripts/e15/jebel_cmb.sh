#!/usr/bin/env bash
# E15, A100 side on JEBEL (jebel.mbzuai.ac.ae) via `cmb` (docs/pilots/E15-vllm-mi210.md).
# Self-contained: upload this single file to your JEBEL home folder and submit via Sbatch GUI:
#   Script path:    /home/XiaoSong.Ma/erland.fuadi/jebel_cmb.sh
#   Partition:      a100
#   GPUs per node:  1
#   Wall Time:      02:00:00
#   Output folder:  .
#
# Everything is logged to $HOME/crossmismatchbench/jebel_cmb.log and results are written to
# $HOME/crossmismatchbench/runs/e15/a100-triton-jebel/.
# Set E15_LOGIT_PROMPTS=8 (or 0) before running if you want a smaller bundle than the default 'all'.
set -euo pipefail

WS="${WS:-$HOME/crossmismatchbench}"
REPO="$WS/repo"
HF_HOME="$WS/hf-home"
OUT="$WS/runs/e15/a100-triton-jebel"
ATTN="TRITON_ATTN"
LOGIT_PROMPTS="${E15_LOGIT_PROMPTS:-all}"
KV_NEEDED=24000
MODEL_ID="unsloth/Llama-3.1-8B-Instruct"
MODEL_REV="4699cc75b550f9c6f3173fb80f4703b62d946aa5"

mkdir -p "$WS"
exec > >(tee "$WS/jebel_cmb.log") 2>&1

fail() { echo "E15_JEBEL_FAIL: $*"; exit 1; }

echo "== JEBEL E15 cmb start $(date -Is) host=$(hostname)"
echo "SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-unset} SLURM_MEM_PER_NODE=${SLURM_MEM_PER_NODE:-unset} SLURM_MEM_PER_CPU=${SLURM_MEM_PER_CPU:-unset}"
[ -r /sys/fs/cgroup/memory.max ] && echo "cgroup memory.max=$(cat /sys/fs/cgroup/memory.max)" || true
free -h || true
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || fail "nvidia-smi failed (did you request 1 GPU?)"
command -v git >/dev/null || fail "git not found"
command -v curl >/dev/null || fail "curl not found"
command -v gcc >/dev/null || command -v clang >/dev/null || fail "Triton needs gcc or clang"

# 1. Clone or update the public CrossMismatchBench repo.
if [ ! -d "$REPO/.git" ]; then
  echo "== cloning CrossMismatchBench into $REPO"
  git clone https://github.com/Erland366/crossmismatchbench.git "$REPO"
else
  echo "== updating $REPO"
  git -C "$REPO" pull --ff-only
fi
cd "$REPO"
source scripts/e15/a100_version.sh
VENV="$WS/$E15_VENV"

# 2. Build the pinned vLLM CUDA 12.8 environment (once; reused on reruns).
if [ ! -x "$VENV/bin/python" ]; then
  echo "== building vLLM venv at $VENV"
  unset VIRTUAL_ENV CONDA_PREFIX PYTHONPATH PYTHONHOME LD_LIBRARY_PATH
  for v in $(compgen -v UV_) $(compgen -v PIP_); do unset "$v"; done
  export UV_CACHE_DIR="$WS/.uv-cache" UV_PYTHON_INSTALL_DIR="$WS/tools/python" UV_NO_CONFIG=1 UV_HTTP_TIMEOUT=600
  UV="$WS/tools/uv/uv"
  if [ ! -x "$UV" ]; then
    echo "== installing uv 0.8.22"
    curl -LsSf https://astral.sh/uv/0.8.22/install.sh | env UV_INSTALL_DIR="$WS/tools/uv" UV_NO_MODIFY_PATH=1 sh
  fi
  "$UV" venv --managed-python --python "$E15_PYTHON" "$VENV"
  "$UV" pip install --python "$VENV/bin/python" --default-index https://pypi.org/simple \
    --require-hashes --only-binary :all: -r "$REPO/scripts/e15/a100.lock.txt"
  mkdir -p "$WS/wheels"
  WHEEL="$WS/wheels/$E15_WHEEL"
  if [ ! -f "$WHEEL" ] || [ "$(stat -c %s "$WHEEL")" != "$E15_WHEEL_BYTES" ]; then
    curl -fL --retry 5 -C - -o "$WHEEL" "$E15_WHEEL_URL"
  fi
  [ "$(stat -c %s "$WHEEL")" = "$E15_WHEEL_BYTES" ] || fail "$WHEEL size mismatch"
  "$UV" pip install --python "$VENV/bin/python" --no-deps "$WHEEL"
  sha256sum "$WHEEL" > "$VENV/wheel.sha256"
  "$UV" pip check --python "$VENV/bin/python"
  "$UV" pip freeze --python "$VENV/bin/python" > "$VENV/frozen.txt"
  echo "E15_JEBEL_SETUP_OK $VENV"
fi

# 3. Clean runtime environment for vLLM.
for v in $(compgen -v VLLM_) $(compgen -v TORCH_) $(compgen -v PYTORCH_); do unset "$v"; done
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV LD_LIBRARY_PATH LD_PRELOAD
CACHE="$WS/cache/${SLURM_JOB_ID:-manual}"
mkdir -p "$CACHE" "$HF_HOME"
export HF_HOME TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 PYTHONNOUSERSITE=1
export PATH="$VENV/bin:$PATH" TRITON_CACHE_DIR="$CACHE/triton" VLLM_CACHE_ROOT="$CACHE/vllm"
export VLLM_ATTENTION_BACKEND="$ATTN"
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export CMB_GIT_COMMIT="$(git -C "$REPO" rev-parse HEAD)"
export CMB_GIT_DIRTY="false"

# 4. Download pinned Llama-3.1-8B-Instruct snapshot if needed, then verify SHA-256 of every weight shard.
MODEL="$HF_HOME/hub/models--unsloth--Llama-3.1-8B-Instruct/snapshots/$MODEL_REV"
if [ ! -f "$MODEL/config.json" ] || ! (cd "$MODEL" && sha256sum -c --quiet "$REPO/scripts/e15/a100_weights.sha256" 2>/dev/null); then
  echo "== downloading $MODEL_ID@$MODEL_REV into $HF_HOME (single-threaded, low-RAM)"
  HF_HUB_DISABLE_XET=1 python - <<EOF
from huggingface_hub import snapshot_download
path = snapshot_download(repo_id="$MODEL_ID", revision="$MODEL_REV", max_workers=1)
print("Downloaded to:", path)
EOF
fi
[ -f "$MODEL/config.json" ] || fail "model snapshot missing at $MODEL"
echo "== verifying model weight checksums"
(cd "$MODEL" && sha256sum -c --quiet "$REPO/scripts/e15/a100_weights.sha256") || fail "model weights differ from a100_weights.sha256"
export HF_HUB_OFFLINE=1

# 5. Refuse to overwrite existing outputs.
mkdir -p "$OUT"
for f in serial-1 serial-2 batch-1 batch-2 compare stack.json SHA256SUMS; do
  [ ! -e "$OUT/$f" ] || fail "$OUT/$f exists; move it aside before rerunning"
done

# 6. Live GPU stack & kernel sanity check (accepts any A100 40GB or 80GB).
echo "== checking stack, Triton kernel, vLLM RMSNorm, and $ATTN backend"
python - "$OUT/stack.json" <<'EOF'
import importlib.metadata as md, json, os, platform, subprocess, sys
import torch, transformers, triton, vllm
import vllm._C
import triton.language as tl
from vllm._version import __commit_id__
from vllm.attention.selector import get_attn_backend

@triton.jit
def add_one(x, y, n: tl.constexpr):
    i = tl.arange(0, n)
    tl.store(y + i, tl.load(x + i) + 1)

assert torch.cuda.is_available(), "torch sees no GPU"
dev = torch.cuda.get_device_name(0)
assert "A100" in dev.upper(), f"expected an A100 GPU, got {dev!r}"
x = torch.arange(64, dtype=torch.float32, device="cuda")
y = torch.zeros_like(x)
add_one[(1,)](x, y, 64)
assert torch.equal(y, x + 1), "Triton kernel gave wrong result"
h = torch.randn(4, 4096, device="cuda", generator=torch.Generator("cuda").manual_seed(0))
out = torch.empty_like(h)
torch.ops._C.rms_norm(out, h, torch.ones(4096, device="cuda"), 1e-5)
assert torch.allclose(out, h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-5), rtol=1e-4), "RMSNorm mismatch"

attn = get_attn_backend(128, torch.bfloat16, "auto", 16).get_name()
assert attn == os.environ["VLLM_ATTENTION_BACKEND"], f"resolved {attn!r}, want {os.environ['VLLM_ATTENTION_BACKEND']!r}"

info = {
    "python": platform.python_version(),
    "vllm": vllm.__version__,
    "vllm_commit": __commit_id__,
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "transformers": transformers.__version__,
    "triton": triton.__version__,
    "device": dev,
    "gpus": torch.cuda.device_count(),
    "memory_bytes": torch.cuda.get_device_properties(0).total_memory,
    "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).split()[0],
    "attention": attn,
    "host": platform.node(),
    "cudnn": torch.backends.cudnn.version(),
    "cublas": md.version("nvidia-cublas-cu12"),
    "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
}
print(json.dumps(info, indent=1), flush=True)
json.dump(info, open(sys.argv[1], "w"), indent=1)
EOF
cp "$VENV/frozen.txt" "$VENV/wheel.sha256" "$OUT/"

# 7. Record four runs: serial-1, batch-1, serial-2, batch-2.
for n in 1 2; do
  for b in serial batch; do
    echo "== record $b-$n (attention=$ATTN, logit_prompts=$LOGIT_PROMPTS)"
    EXTRA_ARGS=()
    if [ "$b" = "batch" ]; then
      EXTRA_ARGS=(--continuations-from "$OUT/serial-1")
    fi
    PYTHONPATH="$REPO/src" python -m crossmismatchbench.cli record \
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
      || fail "$b-$n failed; last lines: $(tail -n 25 "$OUT/$b-$n.log")"
    grep -q "\"attention_backend\": \"$ATTN\"" "$OUT/$b-$n/record.json" \
      || fail "$b-$n record.json does not confirm attention_backend=$ATTN"
    kv=$(grep -o "GPU KV cache size: [0-9,]*" "$OUT/$b-$n.log" | tr -cd 0-9)
    [ "${kv:-0}" -ge "$KV_NEEDED" ] || fail "$b-$n: KV cache ${kv:-unknown} < $KV_NEEDED"
    PYTHONPATH="$REPO/src" python -m crossmismatchbench.cli verify "$OUT/$b-$n" || fail "verify $b-$n"
    echo "ok $b-$n"
  done
done

# 8. Self-repeat and batching comparisons (all five ICLR paper metric families).
echo "== repeats and batching comparison"
for pair in "serial-1 serial-2" "batch-1 batch-2" "serial-1 batch-1"; do
  set -- $pair
  echo "-- compare $1 vs $2"
  PYTHONPATH="$REPO/src" python -m crossmismatchbench.cli compare \
    "$OUT/$1" "$OUT/$2" \
    --out "$OUT/compare/$1-vs-$2" \
    || fail "compare $1 vs $2"
  cat "$OUT/compare/$1-vs-$2/report.md"
done

# 9. Checksums + transfer-ready archives (small without full logits; ref with serial-1 + batch-1 for AMD replay).
(cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | xargs -0 sha256sum > SHA256SUMS)
tar --exclude='probe_logits.safetensors' -czf "$WS/a100-triton-jebel-small.tar.gz" -C "$WS/runs/e15" a100-triton-jebel
tar -cf "$WS/a100-triton-jebel-ref.tar" -C "$WS/runs/e15" \
  a100-triton-jebel/serial-1 a100-triton-jebel/batch-1 a100-triton-jebel/compare \
  a100-triton-jebel/stack.json a100-triton-jebel/frozen.txt a100-triton-jebel/wheel.sha256 a100-triton-jebel/SHA256SUMS
ls -lh "$WS/a100-triton-jebel-small.tar.gz" "$WS/a100-triton-jebel-ref.tar"
du -sh "$OUT"
echo E15_JEBEL_CMB_DONE
