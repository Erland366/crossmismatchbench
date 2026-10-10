---
status: proposed
---
# The paper is a benchmark and tool with a propagation analysis, not a predictor paper

We build a benchmark and a reusable tool that traces mismatch from low-level arithmetic up through the five metric families, and we report how it propagates between levels. We do not make a configuration-level risk predictor the headline, as DriftBench does with PRI, because PRI is a fitted summary of its own results table that cannot say anything about an unseen GPU, framework or model. The tool must also serve people outside the paper, such as a kernel developer checking a new kernel. Whether any per-prompt prediction appears as a secondary output is still open (Q8).
