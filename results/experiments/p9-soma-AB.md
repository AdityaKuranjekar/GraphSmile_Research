# p9: A (branch SD) and B (depth SD), Soma's rows (IEMOCAP-6)

Clean = valid-selected epoch. Paper = best test epoch. Paper config L=7, seeds 1, 2, 2024, 3, 4 unless stated.
Keep rule (p9-eval-plan.md): clean 5-seed mean up and paper mean not down. All numbers come from
`results/experiments/*.json`; re-create with
`python scripts/p6_summary.py 'results/experiments/p9_A*.json' 'results/experiments/p9_base_*_seed[1-4].json' 'results/experiments/p9_base_*_seed2024.json'`.

## B: depth self-distillation (`--depth_sd 0.3 --depth_ce 0.3`)

| Setting | n | Clean WF1 | Paper WF1 | Baseline (same setting) | Verdict |
|---|---|---|---|---|---|
| Aditya, L=7 | 5 | 68.19 ± 0.64 | 71.26 ± 0.43 | 68.26 / 71.61 | no gain, fails keep rule |
| Soma, L=3 from scratch (p8b), final output | 3 | 67.12 ± 0.81 | - | L=3 baseline 68.14 ± 0.60 | 1.01 ± 1.20 below (paired) |

Early exits (clean, test WF1, valid-selected epoch):

| Exit layer | L=7, 5 seeds | L=3, 3 seeds (p8b) |
|---|---|---|
| 1 | 65.03 ± 2.20 | 63.89 ± 1.96 |
| 2 | 66.49 ± 1.87 | 65.22 ± 1.23 (L=2 baseline 68.34 ± 1.01, paired delta -3.11 ± 1.16) |
| 3 | 67.12 ± 2.17 | 67.12 ± 0.81 (final output) |
| 4 / 5 / 6 | 67.55 / 67.75 / 67.74 | - |
| Final output H | 68.19 ± 0.64 | - |

Layer-1 comparison across L=7 arms (clean, `test_exit_f1[0]`): depth_sd 0.3 only 59.08 (n=3),
depth_ce 0.3 only 61.40 (n=3), depth_sd 1 64.41 (n=3), depth_sd 0.3 + depth_ce 0.3 65.03 (n=5).
So "layer 1: 59 to 65" is the KD-only arm against the KD + CE arm. There is no L=7 run without exit heads to
compare against, so it does not mean "before and after B". Exit scores were only saved for the clean runs.

## A: branch self-distillation (`--branch_sd 1 --sd_tau 2`, paper config, run by Aditya)

| Config | n | Clean WF1 | Paper WF1 | Happy F1 (clean) | Verdict |
|---|---|---|---|---|---|
| Baseline | 5 | 68.26 ± 0.94 | 71.61 ± 0.36 | 45.62 | reference |
| A | 5 | 67.13 ± 1.09 | 69.88 ± 0.69 | 33.56 | worse, dropped |
| A + C (`--rel_kd 1000`) | 3 | 68.11 ± 1.10 | - | 45.08 | A cancels C (C alone on the same 3 seeds: 69.69 ± 0.36, Happy 55.31) |

Paired by seed, A minus baseline (WF1):

| Seed | 1 | 2 | 3 | 4 | 2024 | Mean ± std | Seeds up |
|---|---|---|---|---|---|---|---|
| Clean | -1.43 | -0.51 | -0.19 | -3.65 | +0.10 | -1.14 ± 1.52 | 1/5 |
| Paper | -1.97 | -2.23 | -3.03 | -0.62 | -0.79 | -1.73 ± 1.01 | 0/5 |

A is below the baseline on both protocols, so it fails the keep rule.

Why A hurts (one line): the loss is almost all in Happy. Clean Happy F1 falls 45.6 to 33.6, and the other five
classes move by 1.5 or less. In the clean test confusion matrices (summed over 5 seeds, 720 Happy utterances),
correct Happy drops from 280 to 172 and Happy predicted as Excited rises from 308 to 395, so with A the model
calls the small Happy class Excited more often. This is read from the confusion matrices, not tested as a cause.
The paper-protocol JSONs have no confusion matrix; there Happy F1 is 57.1 vs 59.5.

A and B do not raise accuracy on IEMOCAP-6; B makes early exits usable.
