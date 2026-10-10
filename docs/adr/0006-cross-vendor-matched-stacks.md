# Every comparison is cross-vendor, between matched stacks

The benchmark is about cross-vendor mismatch, not stack changes in general. Reference and target differ only in the vendor and each vendor's counterpart of a component; any other setting (batch size, framework, format) is changed on both sides together. A kernel may differ between sides when one is a port of the other, since measuring how faithful a port is is part of the kernel-developer use case. Same-vendor changes, such as vLLM to SGLang on one GPU or A100 versus H200, are out of scope.

## Considered Options
- Any stack change equally in scope (DriftBench-like): rejected, it dilutes the cross-vendor identity carried over from the ICLR paper and overlaps DriftBench.

## Consequences
- Where no declared port exists or formats differ (e.g. MI300X FP8 FNUZ vs H200 OCP FP8), the comparison is still run as an approximate counterpart and the difference is explained, not excluded.
