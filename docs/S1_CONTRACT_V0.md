# S1: contract v0 review packet

**For:** Erland and Ryaas. **Prepared:** 2026-10-12. **Status:** ready for review, not signed off.

Signing off means two things (Q38):
1. Ryaas can start R2, the Tenstorrent operator inventory for Llama-3.1-8B.
2. From then on, any change to the five contract items below needs both people to agree.

Everything else (the HF executor, run scripts, swap runner, FP8 emulation) belongs
to Erland's side and can change without a joint decision.

## How to review (about an hour)

1. Read this page.
2. Read `docs/TENSTORRENT_GUIDE.md`, the step-by-step version for R2 to R3.
3. Skim `sites/llama-3.1-8b.yaml` and `inventories/llama-3.1-8b/hf-mi210.yaml`. Together they are the worked example of items 1 and 2.
4. Optionally run the tests: `uv venv .venv && uv pip install -p .venv/bin/python -e '.[dev]'`, then `.venv/bin/python -m pytest`. They run on CPU with tiny models and need no GPU. 85 tests pass on 2026-10-12.
5. Answer the seven points in "To agree at sign-off".

## The five contract items

### 1. Site lists (`sites/<model>.yaml`, ADR 0010, Q50-Q53)

These are the model's math, written down step by step at operator level, independent of any implementation. Every comparison is made at these steps.

- Llama-3.1-8B has **452 steps**: 2 global (`embed`, `rope_table`), 14 per layer × 32 layers, and 2 final (`final_norm`, `lm_head`). Attention is one step (`L{i}.attn.sdpa`, Q51), so an implementation is free to fuse rotary, scaling, softmax and the value product inside it.
- One example step:
  ```yaml
  - id: "L{i}.attn.q"
    op: gemm
    math: "q = a Wq^T"
    inputs: ["L{i}.attn_norm"]
    shape: [B, T, n_heads*d_head]
  ```
- The shapes are HF's layout. Tenstorrent tensors are converted into it (item 2).
- Also written: `qwen2.5-7b.yaml` (R7, stretch) and `olmoe-1b-7b.yaml` (AMD only).

**What sign-off freezes:** the step ids, their order and inputs, and the shapes for Llama-3.1-8B.

### 2. Implementation adapter: operator inventory and layout transform (`inventory.py`, `adapter.py`)

Each implementation on each device has one **operator inventory** (`inventories/<model>/<impl>-<device>.yaml`). It says which of its operations computes which steps.

The rules are enforced by `OperatorInventory.validate_against`:
- **Exactly one owner per step.** A fused operation owns several steps. For example, a fused QKV matmul covers `L{i}.attn.q`, `.k` and `.v`.
- **Exposure.** An operation exposes the steps whose outputs it returns. A fused rotary-plus-attention exposes only the attention output, so the rotary step can't be compared on its own for that pair.
- **Introduced numeric operations.** Some operations change values but exist only in one implementation, such as writing the KV cache in BFP8. Each one is an `introduced` entry attached to the step that *reads* the changed value. For the BFP8 KV cache, that step is `L{i}.attn.sdpa`.
- **Uncapturable operations** (`capturable: false`) are merged into the next step that can be compared.

`compared_sites(sites, reference_inventory, target_inventory)` then gives exactly the step groups that a given pair can compare. For HF on A100 against HF on MI210, all 452 steps are comparable. `tests/test_contract.py` runs a made-up Tenstorrent-shaped inventory (fused QKV, fused gate/up, rotary inside attention, BFP8 KV-cache write) through the same code.

**Completeness check.** A real forward pass is traced. Every executed operation with a floating-point output must match exactly one inventory entry or be listed as value-preserving. For HF this is `hf.py` (`trace_aten`). On the real Llama run on an MI210, all 2,377 ATen operations mapped. Ryaas writes the TT-NN version (R2b) against the `InventoryChecker` protocol.

**Layout transform.** `ImplementationAdapter.to_reference_layout` may only reshape, unpad or permute. `check_value_preserving` refuses any result containing a value the source did not have. It can't detect a wrong permutation, such as heads in the wrong order, so each transform also gets a positional test (guide, R2c).

**What sign-off freezes:** the inventory YAML format and the four rules above, the `InventoryChecker` and `ImplementationAdapter` protocols, and the value-preserving rule.

### 3. L0 probe interface (`probe.py`, Q40)

A probe runs bit-exact test cases through one matrix-engine primitive, such as an MMA, an MFMA or a Tensix matmul. Vendors are compared on numeric features, not instruction names:
- group width;
- alignment bits and how alignment rounds;
- multiplier bits (covers Tenstorrent math fidelity);
- accumulator bits;
- final rounding;
- subnormal handling.

A feature a probe couldn't determine stays `None`. Evidence that the interface works: the earlier MI210 MFMA probe, wrapped in it, reproduces its August capture bit for bit (20/20 cases).

**What sign-off freezes:** `L0Features`, `L0Case`, `L0Result`, `PrimitiveSpec` and the `L0Probe` protocol.

### 4. Record schema and reference pack (`record.py`, `pack.py`, `executor.py` docstring)

- **One run produces one `RunRecord`** (`record.json`, `schema_version: 1`), written once and never overwritten. It holds:
  - the model with its pinned revision;
  - the stack (vendor, device, generation, components, settings);
  - the workload with its pinned dataset revision;
  - what was captured, and any swaps;
  - an environment block that is captured automatically, never typed by hand.
- **A run directory also holds:**
  - `top_k.safetensors`;
  - `probe_logits.safetensors` (full logits on the first N prompts);
  - `tokens.json` (generate mode);
  - `captures/<prompt>.safetensors`, keyed by step id, in HF layout, with token ids in `<prompt>.ids.json`.
- **A comparison is its own record** (`ComparisonRecord`). One reference run can therefore serve any number of targets.
- **A reference pack** is a copy of one NVIDIA reference run, plus the site list and inventory it was captured with, plus `pack.json` holding the sha256 of every file. `build_pack` refuses non-NVIDIA runs. `verify_pack` re-hashes every file before a comparison. Ryaas needs no NVIDIA access (S4 default).

**What sign-off freezes:** the record fields, the run-directory file names and keys, and the pack layout. Any change to these increments `schema_version`.

### 5. Metric families (`metrics.py`, the ICLR definitions)

Five families, computed on the outputs:

| Family | What it measures | Where |
|---|---|---|
| bitwise | share of values with identical bits | every level, including each step |
| values | absolute and relative differences | every level |
| top-K | agreement of the top-5 token sets and ranks | logits |
| tokens | same greedy token (score mode); rollout agreement (generate mode) | logits / generation |
| task | accuracy and flips per prompt (correct on NVIDIA, wrong on target, and the reverse) | workload |

Alongside the families: router agreement (MoE only), fragility (the reference's top-1 margin), and the **self-repeat noise floor**. Every target is shown next to a repeat of itself. On the MI210 that repeat is bit-identical everywhere so far. The drill-down separates **local mismatch** (the step fed the reference's own inputs) from **accumulated mismatch** (the step fed the target's own upstream values). A planted one-ULP fault in one weight of layer 5 was localized to exactly that step by the comparison, the replay and the operator-alone harness.

Task rules per dataset are in `docs/WORKLOADS.md` (Q59, Q63-Q71). They are workload choices, not part of the contract.

**What sign-off freezes:** the five families and their definitions, and the meanings of local mismatch, accumulated mismatch and the noise floor.

## Stack rules a Tenstorrent run must satisfy (`stack.py`, ADR 0006/0007/0009, Q43/Q44)

A Tenstorrent run is compared as a `MatchedPair` (A100 reference, p150b target). The code enforces:
- The reference is NVIDIA and the target is not.
- The workload settings (`dtype`, `batch_size`, `kv_cache`) are identical on both sides.
- Every target component that differs from the reference declares its `counterpart_of`. An approximate counterpart carries a `note` that is reported with every result.
- The pairing is always **cross-generation** (Q44). `--cross-generation` is required and printed with every result.

Q43 fixes the first Tenstorrent configuration as the most faithful one: BF16, HiFi4, FP32 destination accumulation, no approximations. tt_transformers has no such built-in mode, so it needs explicit overrides (guide, facts checked 2026-10-11).

## Changed while preparing this packet

- `Vendor.TENSTORRENT` added. Until now a Tenstorrent stack couldn't be expressed at all. A test checks that a p150b target pairs with A100 only when labelled cross-generation.
- `TENSTORRENT_GUIDE.md` named the MI210 inventory as the reference side. It now names `hf-a100.yaml`, which is still a draft until it's checked on an A100 (E5 step 0).
- The site list header no longer says the checkpoint choice is open (Q54 decided Instruct). It was a comment-only change, so no step changed.

## To agree at sign-off

Each point has a recommendation; nothing is changed until both agree.

**P1. One pack or two for eager and SDPA (Q56b).** Q56b says the A100 pack "holds eager and SDPA runs", but a pack is built from one run. Example: `llama-gsm8k32-a100-eager` and `llama-gsm8k32-a100-sdpa` would be two packs. Ryaas compares against the SDPA one first and also reports the eager one.

➡️ Two packs per workload, with the attention in the pack id. No code change needed.

**P2. Pin the site list and inventory in every run record.** Today a run record names the git commit but not the hashes of the site list and inventory it captured with. Only the pack copies and hashes them. A Tenstorrent run made months later on another machine should be able to prove it used the same 452 steps.

➡️ Add `sites_sha256` and `inventory_sha256` to the run record's environment, and have `compare_runs.py` refuse a pair whose site-list hashes differ. This is a small change on Erland's side, made before R3.

**P3. How a Tenstorrent run writes its record.** `executor.environment()` captures torch, ROCm/CUDA and HF details. A Tenstorrent run needs the tt-metal commit, the firmware and KMD versions, and the configuration overrides instead.

➡️ Ryaas writes the record with this package's `RunRecord` and `write_record`, using their own environment function. The contract requires only `git_commit`, `hostname`, `device_name`, `prompts_sha256` and, after P2, the two hashes.

**P4. How the faithful configuration appears in the stack.** Example:
- `gemm = ttnn.matmul:HiFi4-fp32dest`, `counterpart_of: cuBLASLt`;
- `attention = ttnn.sdpa:<commit>`, `counterpart_of: sdpa`.

Both use BF16 inputs like the reference, so they aren't approximate. Any use of BFP8 (weights, KV cache) is marked approximate with a note, and an `introduced` inventory entry is added where it changes values.

➡️ Agree on this as the convention.

**P5. Workload for R3.** R3 can only compare against what the A100 pack captured:
- score mode on the pilot's 32 MMLU and 32 GSM8K prompts;
- full logits on all of them;
- step captures on the first 4 GSM8K prompts.

➡️ Enough for a first comparison. Wider captures come with the full benchmark (Q55).

**P6. The generation label.** The A100 and MI210 runs use `a100-mi210`. For the p150b, use `blackhole`. It differs from `a100-mi210`, so the cross-generation flag is always required, as Q44 intends.

➡️ `blackhole`.

**P7. How the contract changes after sign-off.** A proposed change goes into `docs/OPEN_QUESTIONS.md`. It is decided by both. If it's hard to reverse, it gets an ADR. A change to the record format increments `schema_version`.

➡️ Agree.

## Not part of contract v0

- **Not decided here:** the paper story and name (S3: Q37, Q39, Q13); BFP8 as a format on both sides (S2); the second shared model (R7); TT-XLA (R8).
- **Known limits at sign-off:**
  - No A100 run exists yet. The A100 inventory is a draft, and the code has run only on CPU and ROCm.
  - The first reference pack (E7) comes after the E5 A100 runs.
  - `check_value_preserving` can't catch a wrong permutation (hence the positional tests).
