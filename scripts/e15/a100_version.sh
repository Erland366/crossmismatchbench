# E15: the one place that says which vLLM the A100 runs. Sourced by setup_a100.sh and a100.sbatch.
# The MI210 image holds commit 839868462 (0.11.2.dev673), an AMD release branch with no published CUDA wheel. It left
# vLLM's main branch at aaddc9c82, for which vLLM published this one. Their Python files differ in 16 places, all AMD
# kernel (AITER) support, defaults, tokenizers and benchmarks; none changes this run once the job's settings are fixed.
# To change the version: edit this file, remake a100.lock.txt (its header has the command) and a100_inputs.sha256
# (sha256sum of the files that it lists). Each version gets its own environment folder.
export E15_VLLM=0.11.2.dev569+gaaddc9c82
export E15_VLLM_COMMIT=gaaddc9c82
export E15_TORCH=2.9.0+cu128 E15_CUDA=12.8 E15_TRANSFORMERS=4.57.3 E15_TRITON=3.5.0 E15_PYTHON=3.12.11
E15_WHEEL=vllm-0.11.2.dev569+gaaddc9c82-cp38-abi3-manylinux_2_31_x86_64.whl
E15_WHEEL_URL=https://wheels.vllm.ai/aaddc9c82a6df73f0f93912d3aee987859d28a53/vllm-0.11.2.dev569%2Bgaaddc9c82-cp38-abi3-manylinux_2_31_x86_64.whl
E15_WHEEL_BYTES=466542956
E15_VENV=venvs/e15-vllm-aaddc9c82   # inside the workspace
