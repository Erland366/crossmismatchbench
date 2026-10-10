---
status: proposed
---
# Operator sites come from the model's math; where we compare is derived per pair

Tenstorrent runs its own rewrite of each model, which fuses differently from HF (one QKV matmul, fused gate and up projections). Module paths therefore cannot name the places we compare. Decomposing a model produces two kinds of list:
- **Site list**, one per model. It contains the model's math steps at operator level (attention is one step), with names and inputs, written once from the pinned HF code.
- **Operator inventory**, one per model implementation on one stack. It lists every operation that code really runs and which site-list steps each one covers, whether its output can be captured, the kernel, the shape and the format.

For a given pair, the **compared sites** are computed from the two inventories, never chosen by hand. They are the steps, or groups of consecutive steps, at whose end both sides have a capturable output. A fused operation groups steps only when it hides an intermediate result. A fused QKV still returns q, k and v, so they are compared separately on every pair. A fused rotary and attention hides the rotary output, so the pair compares the two as one region.

*Amended 2026-10-11:* an earlier version grouped every step a fused operation covers. That grouping would also have hidden values that a fused operation does return, such as a router's logits next to its expert choices.

All comparisons happen in the reference (HF) tensor layout, through transforms that only reshape, unpad or permute.

## Considered Options
- Per-implementation module paths with a mapping between them: rejected, because the mapping would itself become the undocumented contract.
- Hand-declared canonical, child and region sites: replaced (2026-10-10, Q50), because deriving them from the inventories gives the same result without anyone choosing them.
- Layer boundaries only: rejected, because it gives up operator-level drill-down on Tenstorrent.

## Consequences
- An inventory is checked by tracing what the code really executes. Every executed operation must map to a step or be declared value-preserving (view, reshape, copy), and anything left over fails the check. Operations that exist in only one implementation and change values, such as writing a BFP8 KV cache, are listed as implementation-introduced numeric operations attached to the step they affect.
- Drill-down captures and replays run in score mode (teacher-forced, prefill shape) on every vendor, because Tenstorrent's traced decode cannot capture mid-run. Decode-shaped kernels are reached later through tier-1 replay.
- Both lists are YAML files in the repo, versioned with the model revision, and part of the shared contract (Q38).
