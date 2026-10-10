# Code architecture (template)

Interfaces for the top-down pipeline (ADR 0008). The package is
`src/crossmismatchbench/`. Only the parts that enforce decisions (matched
stacks, swap sides, write-once records) have logic. Everything that touches a
GPU is a `Protocol` with no implementation yet.

| Pipeline step | Module | Main types |
|---|---|---|
| Model | `model.py` | `ModelSpec` (revision must be pinned), `StructuralVariant` |
| Decompose | `inventory.py` | `Decomposer` protocol, `OperatorInventory`, `OperatorCall` (keyed by `site`) |
| Stacks | `stack.py` | `Component`, `Stack`, `MatchedPair` (validates ADR 0006/0007 on construction) |
| Run the workload | `workload.py` | `Workload`, `InputSet`, `Capture`, `Executor` protocol, `Outputs` |
| Measure | `metrics.py` | `MetricFamily`, `FamilyMetric` protocol, `FamilyResult`, `NoiseFloor` |
| Drill down | `drilldown.py` | `Replayer` protocol, `SiteMismatch` (local vs accumulated) |
| Swap | `swap.py` | `Swap` (target side: components; both sides: settings), `SwapPath`, `apply` |
| Record | `record.py` | `RunRecord`, `ComparisonRecord`, `write_record` (refuses to overwrite) |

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

- Decomposition: `InventorySource` is `manual` or `traced`. Both satisfy
  `Decomposer`, so the abstraction question is not settled in code.
- Audience (vendor-strict vs industry): `MatchedPair` currently implements the
  strict rule.
