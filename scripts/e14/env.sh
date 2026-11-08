# E14 environment. Note: docs/pilots/E14-selective-fp32-ablation.md
export E14_RESTORE=/vast/users/qirong.ho/erland/restored/2026-10-backup/tree
_c=$E14_RESTORE/Python_project/amd_nvidia_mismatch_root/amd_nvidia_mismatch_main/artifacts/execution-checkouts/paper-precision-baselines-20260920-v1
export PYTHONPATH=$_c/src:$_c/experiments/lora-kd/src
export HF_HOME=/vast/users/qirong.ho/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export E14_REF=/vast/users/qirong.ho/erland/Python_project/crossmismatchbench/runs/e14/ref.pt
export PY=/vast/users/qirong.ho/erland/Python_project/crossmismatchbench/.venv/bin/python
