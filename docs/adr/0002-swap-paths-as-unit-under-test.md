---
status: amended by ADR 0008
---
# Swap paths are the unit under test

The benchmark measures mismatch along swap paths: from the reference to a target, one component is changed at a time, with every level measured after each step. This serves both a kernel developer (a path of length one) and a team migrating a whole stack (a longer path), and it attributes mismatch to the component that introduced it, which whole-stack pairs (DriftBench's design) cannot.

## Consequences
- Attribution can depend on the order of swaps; case studies report at least two orders.
- The tool must let a user register a component, such as a kernel, as a drop-in replacement for one operator.
