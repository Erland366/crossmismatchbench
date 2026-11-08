# Contract (away mode) · revision 3, agreed 2026-11-07 by Erland

Erland's words: next 12-hour session, as many ablations as possible, in parallel on all GPUs, including the other models because of their time limit; do not ask questions that stop the process, just run ablations.

- Objective while away: E14 and its follow-ups: FP32 ablations of layers and operators on Jais and the paper's other models, and the ablation table.
- Level: 3 within that objective, since Erland asked for as many ablations as possible. New ablation notes may be registered and run after an independent review of the design. Nothing outside FP32-style ablation of the paper's models.
- Budget: all GPUs of allocation 354563 and of Slurm jobs 367164-367166 when they start.
- Node: auh7-1b-gpu-296 (1 CPU) plus runners from those jobs. Other people's jobs and files stay untouched.
- Allowed models: Jais-2-8B, OLMoE-1B-7B, Llama-3.1-8B-Instruct, Qwen1.5-MoE-A2.7B-Chat, as already used by the paper. Their references come from the backup or the NVIDIA cluster paths in the project notes; running new NVIDIA jobs is not covered.
- Never: change the contract parts shared with Ryaas without both; delete runs; touch other people's jobs or files; push anything; submit or cancel Slurm jobs; touch the ICLR rebuttal text.
- Stop when: 2026-11-08 08:30 UTC, the same unexplained failure twice in one line of work (that line stops, others go on), or allocations end.
- Must ask first: nothing stops the run; anything needing Erland goes in the hand-back instead.
- At stop: runners stop. Hand-back: top of `STATE.md`.

## Amendments

- 2026-11-06 Revision 1 replaces the unfilled revision 0 template (Erland).
- 2026-11-07 Revision 2 for the second 12-hour session (Erland).
- 2026-11-07 Revision 3: Erland gave another 12 hours; read as added to the running session, so the end moves from 20:30 to 08:30 UTC on 2026-11-08.
