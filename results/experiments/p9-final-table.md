# Final results table: IEMOCAP-6 (evaluation, 1 Dec 2026)

Team: Aditya, Soma, Prasanna. Model: GraphSmile, full model (text, video, audio), paper config
(L=7, shift_win 19, lambd 1 1 0.7). All numbers are computed from `results/experiments/*.json`.

- **Clean** = epoch chosen on a held-out validation split (honest number).
- **Paper** = best test epoch, the way the original paper reports.
- Seeds 1, 2, 2024, 3, 4 (n=5) unless n says otherwise. Mean ± std over seeds.
- **Paired Δ** = same-seed run minus baseline, in WF1, with the number of seeds that went up.
- **Keep rule** (fixed before running): clean mean up **and** paper mean not down.

## 1. Single models

| # | Method | Owner | n | Clean Acc | Clean WF1 | Paired Δ clean | Paper Acc | Paper WF1 | Paired Δ paper | Happy F1 (clean) | Keep? |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | **Baseline (our reproduction)** | Aditya | 5 | 68.65 | 68.26 ± 0.94 | | 71.62 | 71.61 ± 0.36 | | 45.6 | reference |
| A | Branch self-distillation (`--branch_sd 1 --sd_tau 2`) | Soma (run by Aditya) | 5 | 68.23 | 67.13 ± 1.09 | -1.14 (1/5) | 70.33 | 69.88 ± 0.69 | -1.73 (0/5) | 33.6 | No |
| B | Depth self-distillation (depth_sd 0.3 + depth_ce 0.3), L=7 | Aditya | 5 | 68.54 | 68.19 ± 0.64 | -0.08 (2/5) | 71.35 | 71.26 ± 0.43 | -0.35 (0/5) | 45.7 | No |
| B | Depth self-distillation, L=3 from scratch (p8b) | Soma | 3 | - | 67.12 ± 0.81 | -1.01 vs L=3 base 68.14 | - | - | - | - | No |
| C | Relational KD, rel_kd 1000 | Aditya | 5 | **69.45** | **69.44 ± 0.44** | **+1.17 (4/5)** | 70.92 | 70.95 ± 0.49 | -0.65 (0/5) | **53.6** | No (paper down) |
| C | rel_kd 300 (trend) | Aditya | 3 | 69.38 | 69.27 ± 0.44 | +1.56 (3/3) | - | - | - | 55.6 | trend |
| C | rel_kd 3000 (trend) | Aditya | 3 | 68.10 | 68.31 ± 0.79 | +0.60 (2/3) | - | - | - | 52.3 | trend |
| C | Centred rel_kd 10 (p8c) | Prasanna | 5 | 68.97 | 68.90 ± 0.87 | +0.63 (4/5) | 71.00 | 70.97 ± 0.22 | -0.64 (0/5) | 54.7 | No (paper down) |
| C | Centred rel_kd 30 (p8c) | Prasanna | 3 | 69.38 | 69.33 ± 0.83 | +1.62 (3/3) | - | - | - | 55.5 | not confirmed |
| C | Centred rel_kd 100 (p8c) | Prasanna | 3 | 69.23 | 69.18 ± 0.71 | +1.47 (3/3) | - | - | - | 51.5 | not confirmed |
| C | **All-ones control, no teacher information (p8c)** | Prasanna | 5 | 69.16 | 69.10 ± 0.54 | +0.83 (4/5) | - | - | - | 53.1 | control |
| C | Soft shift target (p7_sft05t1, best soft arm) | Aditya | 3 | 69.17 | 68.94 ± 1.06 | +1.23 (2/3) | - | - | - | 50.7 | not confirmed |
| A+C | Branch SD + rel_kd 1000 | Soma (run by Aditya) | 3 | 68.58 | 68.11 ± 1.10 | +0.40 (1/3); C alone 69.69 | - | - | - | 45.1 | No |
| F | Logit adjustment τ 0.5 (picked on clean valid WF1) | Prasanna | 5 | 67.98 | 67.68 ± 0.84 | -0.58 (2/5) | 71.63 | 71.66 ± 0.30 | +0.05 (4/5) | 44.8 | No (clean down) |
| F | Logit adjustment τ 1.0 | Prasanna | 5 | 68.26 | 68.20 ± 1.59 | -0.06 (2/5) | 71.56 | 71.59 ± 0.35 | -0.02 (4/5) | 47.1 | No |
| - | Paper reported (GraphSmile) | - | - | - | - | | 72.77 | 72.81 | | - | target |

## 2. Ensembles (average of softmax over seeds)

| Ensemble | Models | Clean Acc | Clean WF1 | Paper Acc | Paper WF1 | Happy F1 (clean) |
|---|---|---|---|---|---|---|
| Baseline | 5 (seeds 1, 2, 2024, 3, 4) | 70.36 | 69.89 | 72.21 | **72.23** | 47.2 |
| Baseline | 10 (+ seeds 5 to 9, fixed before running) | 69.69 | 69.21 | 71.53 | 71.55 | 46.1 |
| C, rel_kd 1000 | 5 | 69.81 | 69.78 | 70.79 | 70.83 | 52.6 |
| Baseline + C 1000 | 10 | 70.12 | 69.92 | 71.41 | 71.40 | 50.4 |
| F τ 1.0 | 5 | 70.36 | 70.13 | 71.47 | 71.55 | 49.8 |

## 3. Early exits for B (clean, test WF1)

Soma's check (`p9-soma-AB.md`): the layer-1 exit reaches 65.03 WF1 with depth_sd + depth_ce, against
59.08 with depth_sd only. This compares two B variants, not "before and after B", because there is no L=7
run without exit heads. B is a speed result (usable early exits), not an accuracy result.

## 4. What this means

1. **No method passes the keep rule.** Nothing beats the baseline on both protocols.
2. **C (relational KD) is the only method that helps**, and only on the clean protocol: +1.17 WF1
   (4/5 seeds) and Happy F1 +8. It lowers the paper-protocol number on all 5 seeds (-0.65).
3. **The C gain is mostly regularisation.** The all-ones control has no teacher information and still gives
   +0.83 of C's +1.17. Validation WF1 does not go up for any C arm, so validation does not confirm the gain.
4. **A hurts** (Happy 45.6 to 33.6; Happy is predicted as Excited more often, 308 to 395 of 720 per
   Soma's reading of the confusion matrices). **A + C** loses C's gain.
5. **B and F are flat** for accuracy. B makes early exits usable.
6. **Ensembles:** 5 baseline models reach 72.23 paper WF1, 0.6 below the paper's 72.81. With 10 models it is
   71.55, so part of the 5-model number is seed luck. The honest ensemble range is 71.5 to 72.2.
7. **Reproduction:** single model 71.61 ± 0.36 paper protocol, 68.26 ± 0.94 clean, against 72.81 reported.

Not run on purpose: D (causal student) and E (graph-free student) are speed ideas that lower accuracy by
design; G (LLM teacher) was too slow and risky for one night.

## 5. Sources

| Part | File |
|---|---|
| Plan, hypotheses, keep rule | `p9-eval-plan.md`, `p9-tasks.md` |
| All p9 numbers, who did what | `p9-results.md` |
| C variants and control (Prasanna) | `p8c-results.md` |
| A and B write-up (Soma) | `p9-soma-AB.md` |
| B at L=7 | `p6-p7-results.md` |
| Saved predictions for ensembles | `results/logits/p9_*.npz`, `scripts/p9_ensemble.py` |
