# NVIDIA is the standard by definition

The benchmark treats the NVIDIA execution as correct by definition and measures every other vendor's deviation from it, because that is how industry works in practice: models, reference outputs, published scores and distillation teachers are produced on NVIDIA, and other vendors are expected to reproduce them. A target that scores higher than NVIDIA on a task is still counted as mismatched. The benchmark does not test whether NVIDIA is the right standard, so the A100 versus H200 calibration is dropped.

## Consequences
- The paper needs a citation or evidence for the industry practice (currently informal; to be found later).
- Reviewers will ask "why NVIDIA?"; the answer is normative (it is the reference practitioners must match), not a claim that NVIDIA is more accurate.
