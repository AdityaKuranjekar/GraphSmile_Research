# p9 results (IEMOCAP-6, paper config L=7; status 1 Dec 2026, 02:30 IST)

Clean = valid-selected epoch (honest). Paper = best test epoch (paper's method). Seeds 1, 2, 2024, 3, 4
unless stated. Keep rule (p9-eval-plan.md): clean mean up and paper mean not down.
Files: `results/experiments/p9_*.json`, `results/logs/p9_*.log`, `results/logits/p9_*.npz`.
Re-create: `python scripts/p6_summary.py 'results/experiments/p9_*.json'` and `python scripts/p9_ensemble.py <configs>`.

## Per idea

| Idea | Owner | Clean WF1 | Paper WF1 | Happy F1 (clean) | Verdict |
|---|---|---|---|---|---|
| Baseline | Aditya | 68.26 ± 0.94 | 71.61 ± 0.36 | 45.6 | reference |
| A: branch SD (`--branch_sd 1 --sd_tau 2`) | Soma (run by Aditya) | 67.13 ± 1.09 | 69.88 ± 0.69 | 33.6 | worse, dropped |
| B: depth SD 0.3 + CE 0.3 (p6) | Aditya + Soma | 68.19 ± 0.64 | 71.26 ± 0.43 | - | no accuracy gain; early exits better (layer 1: 59 to 65) |
| C: rel_kd 1000 | Aditya | **69.44 ± 0.44** | 70.95 ± 0.49 | **53.6** | clean +1.17 (4/5 seeds up), paper -0.65 (5/5 down): fails keep rule |
| C: rel_kd 300 / 3000 (3 seeds) | Aditya | 69.27 / 68.31 | - | 55.6 / 52.3 | trend: 300 ≈ 1000, 3000 worse |
| C variants, centred rel 10/30/100 + all-ones control (p8c; rel 10 and control on 5 seeds) | Prasanna | 68.9 to 69.3 | 70.97 (rel 10) | 51.5 to 55.5 | control +0.83 of C's +1.17: mostly regularisation; paper -0.64 (see p8c-results.md) |
| A + C (3 seeds) | Soma (run by Aditya) | 68.11 ± 1.10 | - | 45.1 | A cancels C, dropped |
| F: logit adjustment τ 0.5 (picked on clean valid WF1 74.39) | Prasanna | 67.68 ± 0.84 | 71.66 ± 0.30 | 44.8 | flat, dropped |
| F: τ 1.0 | Prasanna | 68.20 ± 1.59 | 71.59 ± 0.35 | 47.1 | flat |

## Ensembles (softmax average over seeds)

| Ensemble | Clean Acc / WF1 | Paper Acc / WF1 |
|---|---|---|
| Baseline, 5 models (seeds 1, 2, 2024, 3, 4) | 70.36 / 69.89 | 72.21 / **72.23** |
| Baseline, 10 models (+ seeds 5 to 9, fixed before running) | 69.69 / 69.21 | 71.53 / 71.55 |
| C 1000, 5 models | 69.81 / 69.78 | 70.79 / 70.83 |
| Baseline + C 1000, 10 models | 70.12 / 69.92 | 71.41 / 71.40 |
| Paper reported | | 72.77 / 72.81 |

## Summary

No idea passes the keep rule. C is the only one that helps, on the clean score only (+1.2 WF1, Happy +8),
and an all-ones control gets most of that gain. Single-model reproduction is 71.6 against the paper's 72.8;
a 5-model ensemble reaches 72.2, but 10 models give 71.5, so part of that is seed luck. D, E and G were
left out on purpose (speed ideas, or too risky for one night).

## Who did what

| Person | Done | Where | Remaining |
|---|---|---|---|
| Aditya | Step 0 + parity, baseline, C confirm + trend, ensembles; ran F, A, A+C, seeds 5 to 9 | GitHub | final table and slides |
| Prasanna | F code (ported with credit), F round 1 (identical to Aditya's runs), p8c C study; p8c paper runs, code and write-up finished by Aditya | GitHub (`p8c-results.md`) | nothing |
| Soma | B (L=3 study, `soma/B-depth`); A and B write-up with confusion-matrix reading (`p9-soma-AB.md`) | GitHub | nothing |
