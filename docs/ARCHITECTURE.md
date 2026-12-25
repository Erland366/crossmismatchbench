# Code architecture (template)

Interfaces for the top-down pipeline (ADR 0008). The package is
`src/crossmismatchbench/`. Only the parts that enforce decisions (matched
stacks, swap sides, write-once records) have logic. Everything that touches a
GPU is a `Protocol` with no implementation yet.

| Pipeline step | Module | Main types |
|---|---|---|
| Model | `model.py` | `ModelSpec` (revision must be pinned), `StructuralVariant` |
| Decompose: site list | `sites.py`, `sites/<model>.yaml` | `SiteList`, `Step`, `OperatorKind`, `load_site_list` |
| Decompose: inventory | `inventory.py`, `inventories/<model>/<impl>-<device>.yaml` | `OperatorInventory`, `InventoryEntry`, `compared_sites`, `CheckReport`, `InventoryChecker` |
| Implementation adapter | `adapter.py` | `ImplementationAdapter` protocol, `check_value_preserving` |
| Tier 1 operator harness (ADR 0005) | `tier1.py`, `override.py` | `Tier1Harness`: recorded inputs into single operators on the device, without running the model; `OverrideLinear` / `apply_linear_override` / `adapt_2d_matmul` drop-in kernel plug-in shared by Tier 1 and Tier 2 |
| HF implementation | `hf.py` | scope tracking, `trace_aten`, `HFInventoryChecker`, `capture_steps` |
| L0 probe | `probe.py`, `probes/legacy_mma.py`, `probes/triton_dot.py` | `L0Features`, `L0Case`, `L0Probe` protocol; `LegacyMMAProbe` wraps the earlier inline-assembly MMA/MFMA kernels |
| Stacks | `stack.py` | `Component`, `Stack`, `MatchedPair` (validates ADR 0006/0007/0009), `CalibrationPair` |
| Run the workload | `workload.py`, `executor.py` | `Workload`, `InputSet`, `Capture`, `Executor` protocol, `Outputs`; `HFExecutor` (score and generate modes, step captures), `PromptInput`, `environment()` |
| Measure | `metrics.py` | the ICLR definitions: `logit_case_stats`, `topk_case_stats`, `router_case_stats`, `rollout_stats`, `task_stats`, `site_value_stats`, `fragility`, `summarize` (paired bootstrap), `family_results` |
| Drill down | `drilldown.py` | `Replayer` protocol, `SiteMismatch` (local vs accumulated) |
| Swap path runner (E12) | `swappath.py` | `run_swap_path` (target-side steps, each re-run in score mode on the reference's token ids), `load_swaps`, `reference_prompts` |
| Swap | `swap.py` | `Swap` (target side: components; both sides: settings), `SwapPath`, `apply` |
| FP8 (ADR 0009) | `fp8.py` | `quantize_per_token`, `EmulatedFP8Linear` (FP32 GEMM on exact FP8 values, scales after), `NativeFP8Linear` (`torch._scaled_mm`), `swap_linears` |
| Reference pack | `pack.py` | `build_pack` (NVIDIA reference runs only), `verify_pack` (re-hashes every file) |
| Record | `record.py` | `RunRecord`, `ComparisonRecord`, `ReferencePack`, `write_record` (refuses to overwrite) |
| vLLM migration front end (`cmb`, Q33) | `cli.py`, `vllm_tool/` (`schema.py`, `runner.py`, `compare.py`, `report.py`) | `cmb record`, `cmb compare`, `cmb verify`; offline deterministic `vllm.LLM` capture, CPU-only comparison/report, and PyTorch drill-down prompt export |

Scripts (each prints its usage in its docstring):

| Script | What it does |
|---|---|
| `scripts/check_inventory.py` | Trace one real forward; exit 1 if an HF inventory is incomplete |
| `scripts/run_workload.py` | Run one workload on one stack and write its `RunRecord` |
| `scripts/compare_runs.py` | Compare two runs (matched, self-repeat or calibration) and write a `ComparisonRecord`. Generate runs: token agreement only. Score runs (same token ids, checked): recorded top-K, logit families on probe prompts, router agreement, site drill-down |
| `scripts/replay_local.py` | Replay a reference run's captured inputs on the target stack rebuilt from the target run's record: local vs accumulated mismatch per site |
| `scripts/tier1_replay.py` | Tier 1: replay recorded reference inputs into every operator of the target stack, without a forward |
| `scripts/run_swap_path.py` | Run a target-side swap path against a reference score run and compare every step |
| `scripts/profile_kernels.py` | List the GPU kernels each inventory entry launches (`inventories/<model>/<impl>-<device>.kernels.json`) |
| `scripts/l0_mfma_shapes.py` | Run the L0 feature cases through `tl.dot` with 32x32 and 16x16 MFMA shapes; the 32x32 path must reproduce the inline-assembly capture |
| `scripts/reproduce_l0_capture.py` | Re-run an earlier inline-assembly L0 capture and check every output hash |

`reproduce_l0_capture.py` runs with the earlier project's environment (torch
2.11 / ROCm 7.0 / triton 3.6), because its kernels do not compile under this
project's triton 3.3: `PYTHONPATH=src <legacy>/.venv/bin/python scripts/reproduce_l0_capture.py ...`.

## vLLM migration front end (`cmb`, Q33)

Since 2026-12-21 (Q33), vLLM is the front end for NVIDIA-to-AMD serving
migration checks, exposed through `cmb` (`src/crossmismatchbench/cli.py`, also
runnable via `python -m crossmismatchbench.cli`). Plain PyTorch (`HFExecutor`)
remains the engine for operator-level drill-down and full-logit training-track
checks.

| Module | Role |
|---|---|
| `cli.py` | Subcommand entry point: `record`, `compare`, `verify`, `report`, `drilldown`, and `eval-kernel` |
| `vllm_tool/schema.py` | Bundle schema, task specs (`name:path:max_new_tokens[:grader]`), artifact I/O, and SHA-256 verification (CPU-only; no `torch` or `vllm` imports) |
| `vllm_tool/runner.py` | Offline deterministic `vllm.LLM` execution with explicit `--attention` backend and `--batching` (`serial` or `batch`) in `generate`, `score`, or `both` mode, recording tokens, top-K log-probabilities, and native full-vocabulary logits (`probe_logits.safetensors`, `--logit-prompts all` by default, captured via the in-process V1 `GPUModelRunner` with zero perturbation); `--from-reference` replays exact reference token IDs, score continuations, logit prompt set, settings, and attention backend (unless overridden) |
| `vllm_tool/compare.py` | CPU-only comparison of two bundles across all five ICLR paper metric families (bitwise equality, raw-logit/prob MSE & forward KL with 95% paired bootstrap CIs, top-K consistency, fixed-input & rollout token agreement, and task accuracy / flips) plus top-K log-prob & fragility diagnostics; writes `comparison.json`, `summary.json`, and `drilldown_prompts.json` |
| `vllm_tool/report.py` | Renders the developer migration report (`report.md`) with a paper-style five-family summary table, 95% CIs, stack diff, changed/flipped prompt snippets, and PyTorch drill-down handoff |
| `vllm_tool/drilldown_bridge.py` | One-command `cmb drilldown` (analyzes `replay.json` or runs filtered PyTorch site replay and ranks offending site types) and `cmb eval-kernel` (Tier-1 single-operator + Tier-2 full-model evaluation of any `linear_override` kernel) |

Typical workflow:

1. Record fresh on the NVIDIA reference (or standalone on a target for self-repeat and batching checks):
   `cmb record --model <snapshot_dir> --model-id <hf_id> --revision <rev> --prompts <name:path:max_new:grader> --dtype bfloat16 --batching serial|batch --attention TRITON_ATTN --mode both --top-k 20 --out <run_dir>`
2. Replay on the AMD target from the NVIDIA reference bundle:
   `cmb record --from-reference <ref_run_dir> --model <snapshot_dir> --attention TRITON_ATTN --out <tgt_run_dir>`
3. Verify bundle checksums and compare on CPU:
   `cmb verify <run_dir>` and `cmb compare <ref_run_dir> <tgt_run_dir> --out <cmp_dir>`
4. Hand off to PyTorch drill-down: `cmb compare` exports prompts that show task
   flips or differing generated tokens into `<cmp_dir>/drilldown_prompts.json`.
   Those prompts feed directly into the `HFExecutor` pipeline
   (`scripts/run_workload.py`, `scripts/compare_runs.py`,
   `scripts/replay_local.py`, `scripts/tier1_replay.py`,
   `scripts/run_swap_path.py`) to capture full logits, separate local from
   accumulated mismatch per compared site, and attribute mismatch down to
   operators and L0/L1 causes.

## Decomposition (ADR 0010)

1. A **site list** (`sites/<model>.yaml`) names the model's math steps at
   operator level. Layer steps are a template repeated `n_layers` times.
2. An **operator inventory** per implementation and device lists what the code
   runs, which steps each operation covers, whether its output can be
   captured, and implementation-specific `match` and `capture` rules.
3. `validate_against` checks every step is covered by exactly one operation.
   The completeness check (`HFInventoryChecker` for HF) traces a real forward;
   every executed op with a floating-point output must match one entry or be
   value-preserving.
4. `compared_sites(sites, reference_inventory, target_inventory)` derives the
   groups of steps a pair can compare. Steps fused on either side are grouped,
   and a group whose outputs are not capturable on both sides merges into its
   consumers.

## Rules the code enforces

- The reference is NVIDIA and the target is not. Both are from the same `generation`.
- Workload-defining `settings` are identical on both sides. A target component
  that differs from the reference must declare `counterpart_of`. An approximate
  counterpart must carry a `note`.
- A target-side swap changes components only. A both-side swap changes shared
  settings only. A role the target gains through a swap, such as an FP32 router,
  is recorded in `MatchedPair.swap_roles`.
- One run gives one `RunRecord`, and records are never overwritten. A
  comparison is a separate record, so one reference run can serve many targets.

## Deliberately open

- Audience (vendor-strict vs industry): `MatchedPair` currently implements the
  strict rule.
