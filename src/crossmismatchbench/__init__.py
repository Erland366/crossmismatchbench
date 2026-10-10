"""CrossMismatchBench: trace cross-vendor mismatch from model outputs down to operators.

Pipeline (ADR 0008): model -> operator inventory -> run workload on reference and
target -> metric families -> drill-down -> swap and re-run. Terms follow
docs/CONTEXT.md.
"""
