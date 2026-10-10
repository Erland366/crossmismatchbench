# Next Benchmark: Low-Level-to-Output Mismatch

A benchmark that follows one execution-stack change from low-level arithmetic up through the model's outputs, to explain and predict when a change in hardware or software alters what a language model produces. It continues the ICLR submission "Same Model, Different Numbers" and positions itself against DriftBench (MLSys 2026).

## Language

### Executions

**Reference**:
The NVIDIA execution whose outputs define correct behavior for the benchmark. It is the standard by definition, as in industry practice: any deviation from it is mismatch, even when the target scores higher on a task. Each AMD target is compared with the NVIDIA reference of its own hardware generation.
_Avoid_: oracle, baseline, ground truth

**Target**:
The execution being compared against the reference.
_Avoid_: test configuration

**Mismatch**:
Any difference between reference and target outputs produced from the same weights and inputs.
_Avoid_: drift (used only when quoting DriftBench), divergence, error

**Cross-vendor mismatch**:
Mismatch where the reference and target run on GPUs from different vendors.

**Matched stack**:
A reference and target that are identical in everything except the vendor and each vendor's counterpart of a component: same model, weights, inputs, format, batch size, framework version and settings. Every comparison in the benchmark is between matched stacks.

**Counterpart**:
The component on the other vendor that claims to implement the same thing as a reference component, such as cuBLAS and hipBLASLt, or FlashAttention and its AMD port. Counterparts are allowed to differ internally; that difference is part of what is measured.

**Approximate counterpart**:
A component used on one side when no declared port exists or the format differs between vendors (for example FP8 FNUZ on MI300X against OCP FP8 on H200). Such comparisons are still run and reported, with the difference stated alongside the result.
_Avoid_: excluding them, or calling them matched

**Stack change**:
Any difference in execution between reference and target that can be traced to a low-level cause: vendor, GPU generation, vendor library or driver version, kernel backend, batch size or split-K, tensor-parallel degree, or serving framework. Weights and inputs stay fixed.
_Avoid_: infrastructure change, configuration change

**Swap step**:
Changing exactly one component of the stack (device, vendor library, kernel, framework, batch/TP setting) while holding everything else fixed.

**Swap path**:
An ordered sequence of swap steps that walks from the reference to a target, with mismatch measured at every level after each step, so each component's contribution can be attributed. A new kernel tested alone is a swap path of length one.
_Avoid_: ablation, configuration pair

### Levels

**Level**:
One rung of the ladder along which mismatch is measured, from arithmetic up to downstream training. Every level is in scope.

- **L0 Instruction**: accumulation behavior of a single matrix instruction (MMA/MFMA) within a tile.
- **L1 Kernel**: tiling, split-K, reduction order and atomics inside one kernel.
- **L2 Operator**: GEMM, attention, normalization, softmax, router top-k.
- **L3 Layer**: hidden states after each transformer block.
- **L4 Logits**: the model's next-token logits.
- **Metric families**: the five output-level families computed from L4 and generation.
- **L5 Workload**: the inference or training run whose outputs the metric families are computed on, such as serving answers or distillation.

**Local mismatch**:
Mismatch a component produces when it is given exactly the reference's inputs; measured by replaying reference inputs into the target component.

**Accumulated mismatch**:
Mismatch observed at a level when the target runs end to end, so it includes everything inherited from lower levels.

**Replay**:
Feeding the reference's recorded inputs into one target operator or layer to measure its local mismatch; run on a probe subset of prompts because it costs extra forward passes.

**Operator inventory**:
The list of every low-level operation (GEMM, attention, normalization, router call) a model actually runs in one step, with shapes and formats; the result of decomposing a model in the top-down pipeline.

**Drill-down**:
Attributing a change in the metric families to the operators and layers that created it, using accumulated and local mismatch.

**Propagation**:
How a mismatch introduced at one level grows, shrinks, or vanishes at the levels above it.
_Avoid_: amplification (only one direction), compounding

### Tool

**Tier 1 (operator harness)**:
A fast test of a single kernel on shapes and inputs recorded from real models, measuring levels L0 to L2 without running a model.

**Tier 2 (model run)**:
A full-model run with the kernel registered as a drop-in operator override, measuring L3 through the metric families and fragility.

### Tracks

**Track**:
One of the two workflows the benchmark is organized around; each has its own reference stack, formats and primary metric families.

**Inference track**:
Models served to produce answers. Reference: an NVIDIA serving stack in BF16 and FP8. Primary families: token agreement, task accuracy, fragility.

**Training track**:
Model outputs consumed as probabilities by training, such as distillation teachers or RL log-probs. Reference: an NVIDIA plain PyTorch forward in BF16. Primary families: logit differences and top-K consistency. Downstream (L5) studies live here.

### Model coverage

**Model family**:
A set of trained checkpoints that differ in one controlled way, such as size (Pythia 70M to 12B, same data and order) or training progress (OLMo intermediate checkpoints).

**Structural variant**:
A trained model changed in one structural factor while keeping its real weights, such as truncated depth with logits read from an intermediate layer, or a different router top-k.
_Avoid_: synthesized model (random or mutated weights), which the benchmark does not use

### Measuring agreement

**Metric family**:
One of five groups of agreement measures: bitwise equality, value differences, top-K consistency, token agreement, task accuracy. The first two apply at every level; the last three exist only at the model's output. Value differences at L4 are the ICLR paper's logit differences.
_Avoid_: "the 5 metrics", metric, "logit differences" for the family as a whole

**Router agreement**:
For MoE models, agreement of router values and selected experts; an internal measure alongside the five metric families, not a sixth family.

**Fragility**:
For one prompt, the reference's gap between its top-1 and top-2 logits, expressed in units of the target's measured logit noise; a reported measurement of how close the prompt is to changing, not a prediction model.
_Avoid_: risk score, PRI

**Self-repeat control**:
Running the same stack twice (varying batch composition where relevant) to measure its own run-to-run mismatch.

**Noise floor**:
The mismatch a stack shows against itself in the self-repeat control; a swap step's mismatch counts only when it exceeds the noise floors of the stacks on either side.
_Avoid_: baseline variance

**High-precision check**:
An FP64 (or FP32) run of a single operator, used only inside tier 1 (levels L0 to L2) to explain where a difference comes from, such as a different accumulation order. It never judges which vendor is right.
_Avoid_: oracle, accuracy oracle, ground truth (reserved for task labels)

**Format failure**:
An execution that cannot represent the model's values in the chosen format (overflow to non-finite values or underflow), such as Jais in FP16 where a block-20 MLP activation reaches about 1.2e5, above FP16's maximum of 65,504. It is a property of the format and the model, not a difference between vendors, so it is reported separately from mismatch.
_Avoid_: calling it mismatch or divergence

**Flip**:
A prompt whose task-level correctness differs between reference and target (DriftBench's unit).
_Avoid_: using "flip" for token-level changes
