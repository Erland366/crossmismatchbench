# Contract (away mode) · revision 0, NOT YET AGREED

Away mode with GPU work is unavailable until Erland fills in and agrees to this file (revision 1). Until then an
unattended session may only do safe work, as in the first overnight session (2026-10-10/11): code, tests, docs,
CPU checks; no gated (🔒) runs, no cluster jobs, no scientific choices.

- Objective while away: <what away periods should advance>
- Level: [1] — safe work and keeping already-approved queued runs going. Level 2 (named follow-ups of a
  registered note) only for notes listed below.
- Budget: <GPU-h per period> on allocation <job id>, node <node>, GPUs <list>.
- Allowed experiments: <approved pilot notes in `docs/pilots/`, by E item>.
- Never: change the contract parts shared with Ryaas (site lists, adapter interface, L0 probe interface, record
  schema and pack format, metric code) without both; make scientific choices (they go to OPEN_QUESTIONS);
  delete runs; touch other people's jobs or files; push anything.
- Stop when: <end time>, budget reached, the same failure twice, or any must-ask item.
- Must ask first: any 🔒 item not listed above, new datasets or models, gated downloads.
- At stop: runners [keep running already-approved queued jobs].
- Hand-back: top of `STATE.md`.

## Amendments

- <YYYY-MM-DD> <change> (agreed by Erland)
