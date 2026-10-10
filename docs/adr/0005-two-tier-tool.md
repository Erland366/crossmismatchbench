# The tool has a fast operator tier and a full-model tier

A kernel developer needs a check that runs in seconds while iterating and a thorough one before release. Tier 1 tests one kernel on recorded real-model shapes and inputs (levels L0 to L2); tier 2 runs the whole model with the kernel registered as a PyTorch operator override (L3 through the metric families and fragility). Serving-framework integration stays inside the paper's own experiments rather than the public plug-in interface at first.

## Consequences
- The paper must show that tier-1 rankings agree with tier-2 rankings (or report honestly that they do not), otherwise tier 1 has no justification.
