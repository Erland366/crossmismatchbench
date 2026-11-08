# To-do: split between Erland and Ryaas

Status as of 2026-10-11 (after the first overnight work session; see the status table below). Decisions behind each item are in `docs/OPEN_QUESTIONS.md` (Q numbers) and `docs/adr/` (ADR numbers). Terms follow `docs/CONTEXT.md`.

**Ownership (Q38).** Erland owns the shared contract and the NVIDIA/AMD side. Ryaas owns the Tenstorrent side. The contract has five parts:
1. site lists;
2. the implementation adapter interface;
3. the L0 probe interface;
4. the record schema and reference pack format;
5. the metric-family code.

Changing any part of the contract needs both people to agree.

**Gates.**
- Items marked 🔒 need explicit approval before they run (pilots, canonical experiments, anything expensive).
- A failed experiment is kept, and we discuss it before starting a new branch.

## Status after the overnight session (2026-10-11)

| Item | Status | Where |
|---|---|---|
| E1 contract v0 code | Done | `src/crossmismatchbench/`, `docs/ARCHITECTURE.md` |
| E2 Llama-3.1-8B site list | Done (452 steps) | `sites/llama-3.1-8b.yaml` |
| E2b HF inventory + completeness check | Done on MI210 with real weights (2,377 ATen ops, all mapped); kernel names attributed. A100 inventory check pending (needs A100) | `inventories/llama-3.1-8b/`, `scripts/check_inventory.py`, `scripts/profile_kernels.py` |
| E3 metric families | Done, following the ICLR formulas and code. A parity check against ICLR numbers is blocked: the AMD-side OLMoE logits are no longer in `deadline_runs` | `metrics.py` |
| E4 executor | Done: score and generate modes, step capture; MI210 self-repeat bit-identical on real Llama | `executor.py`, `scripts/run_workload.py` |
| E5 pilot | **Approved 2026-10-11.** Prompt files built, A100 inventory drafted, MI210 generate runs done (self-repeats bit-identical), rehearsal passed; next is the A100 side; Q63 open | `docs/pilots/E5-llama-a100-mi210.md` |
| E6 replay and drill-down | Code done; same-device replay reproduces every step bit for bit on real Llama (452 sites) and OLMoE (260 sites, router agreement included). Needs the pilot's A100 captures for a real cross-vendor run | `hf.replay_local`, `scripts/replay_local.py`, `scripts/compare_runs.py` |
| Tier 1 harness (ADR 0005) | Done: real Llama (450 steps, 8 s) and OLMoE (258 steps) replayed from recorded inputs without a forward, bit-identical to tier 2 on the same device | `tier1.py`, `scripts/tier1_replay.py` |
| E7 reference packs | Builder and verifier done; packs wait for A100 runs | `pack.py` |
| E8 more models | OLMoE site list and inventory done (checked with real weights under `eager` and `grouped_mm` experts). Qwen2.5-7B done but checked on a tiny config only (weights not local) | `sites/`, `inventories/` |
| E9 workloads | Revisions pinned; prompt format decided (Q59). 32-prompt files built and scorers written for MMLU, GSM8K (E5), ARC, MATH-500, HumanEval (Q65-Q69, 2026-10-12). XSTest: rule decided (Q68), file not built (gated, access not granted). Next: MI210 truncation checks for MATH and HumanEval (need a go); training-track corpus open | `docs/WORKLOADS.md`, `workloads/` |
| E10 FP8 | Emulated and native W8A8 linears written and unit-tested (scales after the GEMM; native raises on MI210). No FP8 run made; checkpoint `RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8-dynamic@442e7f5` (Q61) | `fp8.py` |
| E11 L0 probes | Earlier MFMA probe wrapped as an L0 probe; it reproduces the August MI210 capture bit for bit (20/20). New `tl.dot` probe selects the MFMA shape; its 32x32 path reproduces the capture (20/20). On the 21 feature cases, `v_mfma_f32_16x16x16bf16_1k` gives the same bits as two chained `32x32x8bf16_1k`. Paper figures not verified (arXiv blocked by the cluster proxy) | `probes/legacy_mma.py`, `probes/triton_dot.py`, `scripts/l0_mfma_shapes.py` |
| E12 AMD swaps | Swap-path runner written and tested on a tiny model. The executor realizes `gemm` (hipBLASLt or rocBLAS), `attention`, `experts` and `fp8_linear` components and rejects unknown ones. No real swap path run yet (each one is an experiment and needs approval) | `swappath.py`, `scripts/run_swap_path.py` |
| E13 citation | Blocked: arXiv blocked by the proxy; only snippet-level candidates (Mind the Gap uses NVIDIA as the reference) | |
| E14 selective FP32 ablation | Pilot done: Jais and OLMoE, all sites both ways, factorials, held-out checks (E14, E14V, E14C, E14L, E14O, E14OC, E14V3). Llama and Qwen wait for NVIDIA logits. Follows the ICLR paper, not contract v0 | `docs/pilots/E14-selective-fp32-ablation.md`, `scripts/e14/` |
| R2 for Ryaas | Unblocked once S1 signs off; guide written | `docs/TENSTORRENT_GUIDE.md` |

Open questions raised while working (Q54-Q62) were all decided on 2026-10-11.

## Shared (both)

- [ ] **S1** Review and sign off contract v0 after E1–E3. Review packet: `docs/S1_CONTRACT_V0.md` (2026-10-12, P1-P7 to agree). Sign-off is the start signal for R2. The E2 site list format can be agreed early so R2 can start as soon as E2 exists.
- [ ] **S2** BFP8 as a format on both sides (Q43). Ryaas writes the BFP8 weight quantizer (one shared exponent per 16 values). Erland runs it as emulated BFP8 on A100/H200.
- [ ] **S3** Decide the paper story: one tool and two papers (Q39, leaning (b) AMD-only paper 1), the framing (Q37), and the name (Q13).
- [ ] **S4** Agree how Ryaas gets NVIDIA references. Default: Erland produces reference packs (E7). Ryaas needs no NVIDIA access.

## Erland: contract, NVIDIA and AMD

Contract v0 (do first; it unblocks Ryaas):
- [x] **E1** Update the code template to the decisions:
  - generation pairing as a labelled flag, with cross-generation and emulated labels (ADR 0009);
  - a `model_impl` component role (Q42);
  - site lists, operator inventories and compared sites derived per pair (ADR 0010);
  - an implementation adapter interface: op→site map, layout transform that may only reshape/unpad/permute, capture/replay at a site;
  - an L0 probe interface built on numeric features (Q40);
  - score-mode capture;
  - the reference pack format (Q47).
- [x] **E2** Write the **site list** for Llama-3.1-8B (`sites/llama-3.1-8b.yaml`): the operator-level math steps, with attention as one step (Q50, Q51, ADR 0010). This is what Ryaas builds against.
- [x] **E2b** Write the **operator inventory** for HF on A100 and MI210. Build the PyTorch-side completeness check: trace the executed ATen ops, every one maps to a step or is value-preserving, and anything else fails (Q52). Add the code that derives compared sites for a pair from two inventories.
- [x] **E3** Implement the metric families: bitwise, values, top-K, tokens, task. Also router agreement, fragility and the self-repeat noise floor.

AMD/NVIDIA pipeline:
- [x] **E4** Build an HF/PyTorch executor with site capture, in score and generate modes, on A100 and MI210 (Q33).
- [ ] **E5** Pilot (approved 2026-10-11): Llama-3.1-8B BF16, A100↔MI210, on a small subset. Includes self-repeats on both, one run record and one comparison record end to end.
- [ ] **E6** Replay of reference inputs at the compared sites (local vs accumulated mismatch), plus a drill-down report.
- [ ] **E7** Generate reference packs from A100: Llama-3.1-8B first, then Qwen2.5-7B (needed by R3 and R7).
- [ ] **E8** Write the site lists and HF inventories for Qwen2.5-7B (shared with Tenstorrent) and OLMoE (AMD only) (Q45).
- [ ] **E9** Define the workloads with pinned dataset revisions:
  - MMLU/ARC, GSM8K/MATH and HumanEval;
  - a safety set with refusal flips (Q46);
  - distillation log-probs and math rollouts for the training track.
- [ ] **E10** FP8 per ADR 0009:
  - W8A8 dynamic per-token emulation with scales applied after the GEMM;
  - A100-emulated↔MI210-emulated;
  - H200-native↔MI210-emulated;
  - H200 native vs emulated as a calibration;
  - H200↔MI300X if MI300X credits arrive.
- [ ] **E11** Port the L0 probes in `~/erland/Python_project/amd_nvidia_mismatch_root/amd_nvidia_mismatch_mma_ptx` to the L0 probe interface (A100, MI210; later H200, MI300X). Check the conflicting figures (Hopper FP8 13 vs 14 bits, AMD 31 vs 32 alignment bits) against the papers.
- [ ] **E12** AMD swaps: kernel, library, deterministic, precision of one part, and the same-source Triton bridge as an AMD-only accumulation-path swap (Q49).
- [ ] **E13** Find a citation for NVIDIA as the industry reference (ADR 0007).

## Ryaas: Tenstorrent (Blackhole p150b)

- [ ] **R0** Read `docs/CONTEXT.md`, ADRs 0006–0010, `docs/TENSTORRENT_GUIDE.md` and this file. Join S1.
- [ ] **R1** Install tt-metal on the p150b and pin the version. Re-check facts that came from cached pages (about April 2026):
  - the dtype list (no FP8; BFLOAT8_B, BFLOAT4_B);
  - the math-fidelity and `fp32_dest_acc_en` defaults;
  - Llama-3.1-8B and Qwen2.5-7B support on p150;
  - whether tensors between ops can be read back.
- [ ] **R2** Write the **operator inventory** for `tt_transformers` Llama-3.1-8B on the p150b, against the E2 site list. For each TT-NN op it records:
  - which steps it covers;
  - whether its output can be captured;
  - the kernel (from the tt-metal profiler);
  - shapes;
  - the format and configuration.

  List implementation-introduced numeric ops (e.g. the BFP8 KV cache). Needs E1, E2 and S1.
- [ ] **R2b** Build the Tenstorrent-side completeness check: trace the executed TT-NN ops (find the op-capture or logging facility in R1); every one maps to a step or is value-preserving. Report which steps Tenstorrent cannot expose.
- [ ] **R2c** Write the Tenstorrent layout transform to the HF layout (untile, unpad, unpermute Q/K). It may only reshape, unpad or permute, and fails loudly otherwise.
- [ ] **R3** 🔒 Milestone: score-mode capture at the A100↔p150b compared sites and per-layer hidden states in the faithful configuration (BF16, HiFi4, FP32 dest, no approximations; Q43), compared with the A100 reference pack. Needs E7.
- [ ] **R4** Replay of reference inputs into one Tenstorrent op at a site (local mismatch).
- [ ] **R5** Tenstorrent target-side swaps, starting from the faithful configuration: math fidelity (LoFi/HiFi2/HiFi3), `fp32_dest_acc_en`, approximate exp/SFPU modes, `packer_l1_acc`. Each one is recorded as a component.
- [ ] **R6** Tenstorrent L0 probe through the shared interface: `matmul_tiles` under each fidelity and accumulator setting, measuring the numeric features (Q40). First find out whether raw accumulator bits can be read past the packer.
- [ ] **R7** A second shared model on Tenstorrent, repeating R2–R4 against its site list. Qwen2.5-7B is not listed for a single p150, so it is a stretch goal tried in R1; if it does not run, Llama-3.1-8B is the only shared model (Q62). Needs E8 and an E7 pack.
- [ ] **R8** Later: TT-XLA (`torch.compile` from HF code) as a `model_impl` swap (Q42).

## Order and dependencies

```
E1, E2, E3 ──> S1 ──> R2, R2b, R2c ──> R3 ──> R4 ──> R5
E4 ──> E5 ──> E7 (reference packs) ──> R3
R1 (start now) ──> R6 (any time after R1)
```

Ryaas can start R0, R1 and R6 now, before the contract exists.
