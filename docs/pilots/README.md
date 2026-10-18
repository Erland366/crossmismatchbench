# Experiment notes (pilots and canonical runs)

One file per experiment, `<E#>-<slug>.md`, named by its item in `docs/TODO.md`. Write the Registration before
any GPU time; Erland's approval is recorded in its Status line. Do not edit the Registration after launch;
deviations go in the Log. `E5-llama-a100-mi210.md` predates this template and stays as written.

```markdown
# <E#>: <question as a short title>

Status: registered <YYYY-MM-DD> · approved <YYYY-MM-DD by Erland | not yet> · Mode: attended|away (level N)
· Jobs: <e#>_* · Pool: main

## Registration (before any data; unchanged after launch)

**Question.** <what is measured, on which models, stacks and workloads>
**Why it matters.** <the decision, contract item or paper claim that changes with the answer>
**Prior check.** <earlier runs, Q numbers, ADRs, papers; what could not be checked>
**Setup.** Exact bundle (every variable, with its status: Decided / Proposal, and the Q or ADR behind it):

| Variable | Value | Status |
|---|---|---|

Runs <names, run dirs>; measured <metric families>; controls <self-repeats, noise floor>; outputs <runs/...>.
**Prediction.** <numbers> · Strongest alternative: <and what it predicts>
**Decision rule.** Stops the idea if <…>. Continues if <…>. Unclear if <…>, then <named follow-up>.
**Cost.** <GPU-h, wall time, storage>.

## Log
- <YYYY-MM-DD HH:MM> <launch, failures, requeues, deviations>

## Results (<YYYY-MM-DD>)
**Observed.** <table: metric family, value, runs, script>
**Interpretation.** <what it means; anything not in the registration labelled exploratory>
**Decision.** <verdict against the rule as written; prediction right or wrong; next step>
```

Numbers used outside the note go to `../../LEDGER.md`.
