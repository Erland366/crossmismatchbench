# The study runs top-down, from a model to its operators

Each experiment starts from a model: decompose it into its operator inventory, run an inference or training workload on the NVIDIA reference and the AMD target, measure the five metric families on the outputs, then drill down with accumulated and local mismatch to the operators that caused the change, and swap those as a follow-up. This keeps every result tied to the metric families, which a kernel-first design could not, and makes "which results transfer across models" a tested hypothesis rather than an assumption.

## Consequences
- L5 is redefined as the workload whose outputs are measured, not downstream training only.
- Swap paths (ADR 0002) become the follow-up drill-down step, and remain the kernel developer's entry point.
- Generalization hypothesis: operator-level local mismatch transfers across models; propagation and output effects do not.
- Confirmed 2026-10-11: the study stays top-down. "Benchmark an operator, then see its end-to-end impact" is a tested result inside it, not the entry point: the tier-1 harness measures a flagged operator's local mismatch alone, a target-side swap of that operator measures its effect on the metric families, and the paper reports whether the first predicts the second ("Is a quick check enough?"). The per-operator local-mismatch measurements are released as their own table, so a kernel developer can check a new kernel without a model run.
