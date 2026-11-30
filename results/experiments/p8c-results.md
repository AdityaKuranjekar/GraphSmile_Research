# p8c: what drives the C gain? (Prasanna; finished and pushed by Aditya, 1 Dec 2026)

Question: is the C gain (relational KD on H) teacher knowledge, or only a regularising effect?
Setup: IEMOCAP-6, paper config L=7, teacher = same-seed clean baseline (`GS_p6/teachers`).
Baseline = `p6_base_clean` / `p6_base_paper` (identical to `p9_base_*`). Paired = same seed, run minus baseline.

New flags (off by default, so earlier runs are unchanged):
- `--rel_kd_center`: subtract each dialogue's mean of H (student and teacher) before the cosine.
- `--rel_kd_target ones`: all-ones target matrix. This is the control: no teacher information, it only
  pushes the utterance features of a dialogue to point the same way.

Jobs: `scripts/p8c.jobs` (seeds 1, 2, 2024), `scripts/p8c_confirm.jobs` (seeds 3, 4),
`scripts/p8c_paper.jobs` (paper protocol). The first two were rebuilt from the run logs, because
the queue removes each line as it starts it. Queue: `scripts/p8c_queue.sh` (copy of `p6_queue.sh`).

## Clean protocol (valid-selected)

| Config | n | Test WF1 | Valid WF1 | Happy F1 | Paired ΔWF1 (seeds up) | Paired Δvalid |
|---|---|---|---|---|---|---|
| Baseline | 5 | 68.26 ± 0.94 | 73.64 | 45.6 | | |
| Centred rel 10 | 5 | 68.90 ± 0.87 | 73.14 | 54.7 | +0.63 (4/5) | -0.50 |
| Centred rel 30 | 3 | 69.33 ± 0.83 | 73.29 | 55.5 | +1.62 (3/3) | -0.08 |
| Centred rel 100 | 3 | 69.18 ± 0.71 | 73.47 | 51.5 | +1.47 (3/3) | +0.10 |
| **All-ones control 1000** | 5 | 69.10 ± 0.54 | 73.12 | 53.1 | +0.83 (4/5) | -0.52 |
| Uncentred rel 1000 (Aditya, p9) | 5 | 69.44 ± 0.44 | 72.63 | 53.6 | +1.17 (4/5) | -1.01 |
| Soft shift targets p7_sft* (3 seeds each) | 3 | 68.16 to 68.94 | 73.4 to 73.7 | 45.4 to 50.7 | +0.45 to +1.23 (1/3 to 2/3) | ~0 |

The 3-seed rows look larger than the 5-seed rows partly because the baseline mean on seeds 1, 2, 2024
is 67.71, below its 5-seed mean of 68.26. Compare paired deltas, and prefer the 5-seed rows.

## Paper protocol (best test epoch), 5 seeds

| Config | Test WF1 | Acc | Happy F1 | Paired ΔWF1 |
|---|---|---|---|---|
| Baseline | 71.61 ± 0.36 | 71.62 | 59.5 | |
| Centred rel 10 | 70.97 ± 0.22 | 71.00 | 57.4 | -0.64 (0/5 up) |
| Uncentred rel 1000 (p9) | 70.95 ± 0.49 | 70.92 | 58.1 | -0.65 (0/5 up) |

## Conclusion

1. Every relational-KD arm raises clean test WF1 (+0.6 to +1.6) and Happy F1 (+6 to +10).
2. The all-ones control, which has no teacher information, gives +0.83 on 5 seeds. That is most of the
   +1.17 from the real teacher, so the gain is mainly regularisation, not knowledge from the teacher.
3. Valid WF1 does not go up in any arm, so validation does not confirm the gain.
4. On the paper protocol, centred rel 10 is lower on all 5 seeds (-0.64), the same as uncentred rel 1000.
5. No p8c arm passes the keep rule (clean up and paper not down). Soft shift targets (p7_sft*) are flat.
