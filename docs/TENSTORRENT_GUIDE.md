# Tenstorrent backend guide (for R2, R2b, R2c, R3)

This page explains how the Tenstorrent side plugs into the shared contract
(Q38, ADR 0010). The HF side for NVIDIA and AMD is already built, and its
files are worked examples for everything below. Terms follow `docs/CONTEXT.md`.

## Facts checked on 2026-10-11 (tt-metal main, via a summarizing fetcher; re-verify in R1)

- **Releases:** latest stable is `v0.79.0` (2026-09-18). `v0.80.0` is at rc4, and the newest dev tag is `v0.81.0-dev20261010`.
- **Models:** `models/README.md` lists Llama 3.1 8B on p150, with the row tagged `v0.64.0-dev20251030`, and notes that "Blackhole software optimization is under active development". Qwen 2.5 7B is listed only for n300 (Wormhole, TP=2), not for p150 (Q62). No MoE model is listed for a single Blackhole card.
- **Dtypes:** `tensor.rst` lists uint16, uint32, float32, bfloat16 and bfloat8_b. There is no FP8.
- **Precision modes:** in `tt_transformers` even the "accuracy" mode keeps WQKV, WO and the KV cache in BFP8. Its MLP linears use HiFi2 with `fp32_dest_acc_en=False`. The faithful configuration of Q43 (BF16 everywhere, HiFi4, FP32 accumulation, no approximations) is therefore **not a built-in mode** and needs explicit model-config overrides.
- **Op capture for R2b:** `ttnn.graph.begin_graph_capture()` / `end_graph_capture()` (`ttnn/ttnn/graph.py`), plus `full_graph_capture(report_path)` as a context manager. The node schema has not been read yet.
- **TT-XLA (R8):** no evidence yet of HF Llama-3.1-8B running end to end on Blackhole. The only demos found are small Llama models.

## What you receive

| File | What it is |
|---|---|
| `sites/llama-3.1-8b.yaml` | The **site list**: 452 named math steps (2 global, 14 per layer × 32, 2 final). You never edit it; changes go through the contract (Q38). |
| `sites/qwen2.5-7b.yaml` | The same for Qwen2.5-7B (R7) |
| `inventories/llama-3.1-8b/hf-a100.yaml` | The HF **operator inventory** of the A100 reference side (a draft until checked on an A100, E5 step 0). `hf-mi210.yaml` is the checked MI210 version with the same rules |
| A reference pack (E7, from A100) | NVIDIA tokens, top-K, probe logits and the output of every step on the probe prompts (`captures/<prompt>.safetensors`, keyed by step id, with the token ids in `<prompt>.ids.json`). Check it with `crossmismatchbench.pack.verify_pack`. |

## R2: the Tenstorrent operator inventory

Write `inventories/llama-3.1-8b/tt_transformers-p150b.yaml`. It uses the same
format as the HF file:

```yaml
model: llama-3.1-8b
implementation: tt_transformers@<tt-metal commit> faithful   # BF16, HiFi4, fp32 dest, no approx (Q43)
stack_device: p150b
value_preserving: [<TT-NN ops that only move data: reshape, to_layout, ...>]
layer_entries:
  - impl_op: "layers.{i}.attention.wqkv"            # the TT-NN op, your naming
    covers: ["L{i}.attn.q", "L{i}.attn.k", "L{i}.attn.v"]
    capturable: true
    kernel: <from the tt-metal profiler>
    shapes: [[1, 32, 4096]]                         # concrete, padded as run
    format: "bf16 weights, HiFi4, fp32_dest_acc_en"
    match: {...}                                    # your rule for recognising this op in a trace
    capture: {...}                                  # your rule for reading its output
```

The rules the code enforces (`OperatorInventory.validate_against`):
- **Exactly one owner per step.** Every step is covered by exactly one compute entry. A fused op covers several steps.
- **Exposure.** `exposes` lists the covered steps whose outputs the op returns. By default these are the covered steps not consumed inside the op. A fused QKV exposes q, k and v. A fused rotary and attention exposes only the attention output.
- **Introduced numeric ops.** An op only Tenstorrent runs that changes values, such as writing the KV cache in BFP8, is an entry with `kind: introduced` that covers exactly one step: the step that *consumes* the altered value. A BFP8 KV-cache write attaches to `L{i}.attn.sdpa`, because attention reads the rounded k and v. It does not attach to the step that produced them.
- **Uncapturable ops.** An op whose output cannot be read gets `capturable: false`. The comparison then merges that step into the next comparable one automatically.

`match` and `capture` are free-form for Tenstorrent. Only your checker and
your executor read them.

When the file loads, `compared_sites(sites, hf_inventory, tt_inventory)` lists
exactly where A100 and the p150b can be compared. `tests/test_contract.py`
shows this with a made-up Tenstorrent-shaped inventory: fused QKV, fused
gate/up, rotary fused into attention, and a BFP8 KV-cache write.

## R2b: the completeness check

Implement the `InventoryChecker` protocol (`inventory.py`) for TT-NN:
1. Trace one score-mode forward and record every executed TT-NN op.
2. Each op must match exactly one entry, or be in `value_preserving`, or produce no floating-point output.
3. Every entry must match at least one op.
4. Return a `CheckReport`. `raise_if_incomplete()` fails loudly.

`hf.py` (`trace_aten`, `check_inventory`) is the HF version. The equivalent
TT-NN tracing facility (graph capture or op logging) is part of R1.

## R2c: the layout transform

Captured Tenstorrent tensors must be converted into the HF tensor layout of
each step (shapes in the site list). That means untiling, unpadding, and
undoing any Q/K permutation. Run every converted tensor through
`adapter.check_value_preserving(source, result, what)`. It raises if the
transform changed, rounded or invented any value, so a transform can only
reshape, unpad or permute. It compares values as a multiset, so it cannot catch a
wrong permutation, such as heads in the wrong order. Add one positional test per
transform: feed a tensor whose values encode their own coordinates and check that
every value lands where the HF layout expects it.

## R3: the first comparison

Write the Tenstorrent outputs in the same format as `executor.py` (see
its docstring):
- `top_k.safetensors`;
- `probe_logits.safetensors`;
- `captures/<prompt>.safetensors`, keyed by step id, in HF layout;
- `record.json` (a `RunRecord`).

`scripts/compare_runs.py --kind matched --cross-generation` then compares the
run against the A100 pack. The pack holds an eager and an SDPA A100 run. Your
primary pairing is A100 SDPA, fused attention against fused attention, and A100
eager is also reported (Q56b). The pairing is cross-generation by definition
(Q44b), so the flag is required. A100 is the primary reference and H200 the
second check.

## Checking your work without Tenstorrent hardware

A tiny-model test pins an inventory, its trace and its capture down exactly.
`tests/test_hf.py` does this for HF: an incomplete inventory is caught, a
same-device replay reproduces every step bit for bit, and a perturbed weight
shows up as local mismatch at that step only. The same three tests are the
target for the Tenstorrent backend.
