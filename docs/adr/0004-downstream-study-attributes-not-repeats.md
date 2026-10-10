# The downstream study attributes student changes to swap steps; it does not repeat the ICLR distillation experiment

The ICLR paper already shows that a teacher on another vendor changes a distilled student. Re-running that experiment with a better student would mostly answer that paper's reviewers and risks an overlapping-submission concern while it is under double-blind review. Here the downstream (L5) study asks which swap step caused the student change, and whether local mismatch or the teacher's fragility profile predicts its size.

## Consequences
- The above-chance student and seed-variance baseline belong in the ICLR rebuttal or camera-ready, not in this paper.
- RL with rollouts on one vendor and the trainer on another stays a stretch goal.
