# p10 final results table: IEMOCAP-6 (evaluation, 1 Dec 2026)

Team: Aditya, Soma, Prasanna. Full GraphSmile model (text, video, audio), paper config (L=7, shift_win 19,
lambd 1 1 0.7, window 17/17). Every number below is computed from `results/experiments/*.json` and
`results/logits/*.npz` by `scripts/p10_final_table.py` and `scripts/p9_ensemble.py`.

- **Clean** = epoch chosen on a held-out validation split (honest number).
- **Paper** = best test epoch, the way the original paper reports (optimistic: it selects on the test set).
- **Paired Δ** = same-seed run minus baseline, in WF1; "(k/n)" = seeds that went up.
- **Screen** = 3 seeds (1, 2, 2024), clean. **Promotion rule:** screen paired Δ ≥ +1.0 WF1 and, for combos, above the
  best single part on the same seeds (C alone = 69.69). **Confirm** = 5 seeds × {clean, paper}.
- **Keep rule:** 5-seed clean mean up **and** paper mean not down.

## 1. Five-seed configs (seeds 1, 2, 2024, 3, 4)

| Id | Method | n | Clean Acc | Clean WF1 | Paired Δ clean (up) | Paper Acc | Paper WF1 | Paired Δ paper (up) | Happy F1 clean | Keep? | Why not |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | Baseline (reproduction) | 5 | 68.65 | 68.26 ± 0.94 |  | 71.62 | 71.61 ± 0.36 |  | 45.6 | reference | reference |
| A | Branch self-distillation | 5 | 68.23 | 67.13 ± 1.09 | -1.14 (1/5) | 70.33 | 69.88 ± 0.69 | -1.73 (0/5) | 33.6 | No | Happy F1 collapses (45.6 to 33.6): Happy is predicted as Excited more often. |
| B | Depth SD + depth CE (L=7) | 5 | 68.54 | 68.19 ± 0.64 | -0.08 (2/5) | 71.35 | 71.26 ± 0.43 | -0.35 (0/5) | 45.7 | No | Flat for accuracy; its value is usable early exits (speed), not accuracy. |
| C | Relational KD, rel_kd 1000 | 5 | 69.45 | 69.44 ± 0.44 | +1.17 (4/5) | 70.92 | 70.95 ± 0.49 | -0.65 (0/5) | 53.6 | No | Clean gain, but paper protocol is lower on every seed; mostly regularisation (all-ones control keeps most of it). |
| C ctrl | All-ones rel-KD control (no teacher info) | 5 | 69.16 | 69.10 ± 0.54 | +0.83 (4/5) | - | - |  | 53.1 | control | control: shows most of C is regularisation |
| C var | Centred rel_kd 10 | 5 | 68.97 | 68.90 ± 0.87 | +0.63 (4/5) | 71.00 | 70.97 ± 0.22 | -0.64 (0/5) | 54.7 | No | Smaller clean gain, paper still lower. |
| F | Logit adjustment tau 0.5 | 5 | 67.98 | 67.68 ± 0.84 | -0.58 (2/5) | 71.63 | 71.66 ± 0.30 | +0.05 (4/5) | 44.8 | No | Clean mean goes down. |
| F | Logit adjustment tau 1.0 | 5 | 68.26 | 68.20 ± 1.59 | -0.06 (2/5) | 71.56 | 71.59 ± 0.35 | -0.02 (4/5) | 47.1 | No | Flat on both protocols. |
| KD | Plain emotion KD (kd10), normal teacher | 5 | 69.02 | 68.67 ± 0.96 | +0.41 (4/5) | 70.94 | 70.59 ± 0.40 | -1.01 (0/5) | 47.5 | No | Paper lower on every seed (0/5 up); clean +0.41 is inside seed noise. |
| D | Full-context teacher, KD to window student | 5 | 68.91 | 68.33 ± 0.68 | +0.07 (3/5) | 70.73 | 70.38 ± 0.39 | -1.23 (0/5) | 43.4 | No | D minus plain KD is -0.34 clean and -0.22 paper; the full-context teacher is no more accurate than the baseline. |
| D teacher | Full-context model itself (offline reference) | 5 | 68.59 | 68.12 ± 1.79 | -0.14 (2/5) | 70.81 | 70.65 ± 0.21 | -0.96 (0/5) | 45.5 | No | reference: not better than the windowed model |
| F-KD | Class-weighted KD (fkd10) | 5 | 68.85 | 68.33 ± 0.77 | +0.07 (3/5) | 70.80 | 70.43 ± 0.49 | -1.17 (0/5) | 46.4 | No | Class weights add nothing over plain KD; paper lower on every seed. |
| E | Graph-free student | 5 | 59.74 | 59.59 ± 0.18 | -8.68 (0/5) | 61.17 | 61.03 ± 0.44 | -10.57 (0/5) | 32.5 | No | Cost result: about 7x fewer parameters, 8.7 to 10.6 WF1 lost. |
| E+KD | Graph-free student + KD | 5 | 61.42 | 61.06 ± 2.05 | -7.20 (0/5) | 62.84 | 62.44 ± 0.99 | -9.17 (0/5) | 34.8 | No | KD recovers only about 1.5 of the loss. |

## 2. Combinations (screen: seeds 1, 2, 2024, clean)

Baseline on these seeds 67.71; C alone 69.69. Promote only if paired Δ ≥ +1.0 **and** above C alone.

| Id | Combination | n | Clean WF1 | Paired Δ vs base (up) | vs C alone | Happy F1 | Valid WF1 | Promoted? | Why |
|---|---|---|---|---|---|---|---|---|---|
| A+C | Branch SD + rel_kd | 3 | 68.11 ± 1.10 | +0.40 (1/3) | -1.58 | 45.1 | 73.21 | No | A drags it down; loses C's gain. |
| B+C | Depth SD + rel_kd | 3 | 69.06 ± 0.71 | +1.35 (3/3) | -0.63 | 52.4 | 73.08 | No | Below C alone; B was flat alone, so it adds nothing to C. |
| A+B | Branch SD + depth SD | 3 | 67.21 ± 1.91 | -0.50 (1/3) | -2.48 | 40.2 | 74.36 | No | A hurts Happy; B cannot repair it. |
| A+B+C | Branch + depth SD + rel_kd | 3 | 66.76 ± 1.56 | -0.95 (1/3) | -2.93 | 38.3 | 73.58 | No | Worst arm: A hurts and C cannot rescue it. |
| C+F | rel_kd + logit adjustment 1.0 | 3 | 68.71 ± 1.38 | +1.00 (2/3) | -0.99 | 54.2 | 73.32 | No | Happy F1 is high (54.2) but WF1 is below C alone; the two do not add up (cause not tested). |
| C+D | rel_kd + D-teacher KD | 3 | 69.05 ± 0.36 | +1.34 (3/3) | -0.65 | 48.4 | 74.58 | No | Closest (3/3 seeds up) but 0.65 below C alone, so not promoted. |
| C+F-KD | rel_kd + class-weighted KD | 3 | 68.31 ± 0.93 | +0.60 (2/3) | -1.38 | 47.6 | 73.37 | No | Below C alone, 2/3 seeds up; adding emotion KD to rel_kd did not help (cause not tested). |
| D+F-KD | D teacher + class-weighted KD | 3 | 68.04 ± 0.53 | +0.33 (3/3) | -1.65 | 42.5 | 74.66 | No | Small gain, far below C alone. |

Paper-protocol numbers for combinations were not run: no combination passed the promotion rule, so none was
confirmed. Round 1 = A+B, B+C, A+B+C, C+logit adjustment; round 2 = C+D, C+F-KD, D+F-KD (the D and F-KD parts
came from Soma's and Prasanna's branches). D and F-KD alone failed the keep rule, so round 2 was run as the plan
required, not because it was expected to win.

## 3. Ensembles (average of softmax over the 5 seeds, same seeds as the single models)

Not run for combinations (3 seeds only). Paper reported (GraphSmile): 72.77 Acc / 72.81 WF1.

| config | n | seeds | single Acc | single WF1 | single Happy | ens Acc | ens WF1 | ens Happy |
|---|---|---|---|---|---|---|---|---|
| p9_base_clean | 5 | 1,2,2024,3,4 | 68.65 ± 1.21 | 68.26 ± 0.94 | 45.62 ± 4.17 | 70.36 | 69.89 | 47.21 |
| p9_base_paper | 5 | 1,2,2024,3,4 | 71.62 ± 0.31 | 71.61 ± 0.36 | 59.49 ± 3.15 | 72.21 | 72.23 | 61.11 |
| p9_A_clean | 5 | 1,2,2024,3,4 | 68.23 ± 1.38 | 67.13 ± 1.09 | 33.56 ± 2.76 | 69.99 | 68.73 | 34.20 |
| p9_A_paper | 5 | 1,2,2024,3,4 | 69.92 ± 0.67 | 69.88 ± 0.69 | 57.06 ± 2.11 | 70.36 | 70.39 | 56.85 |
| p9_rel1000_clean | 5 | 1,2,2024,3,4 | 69.45 ± 0.47 | 69.44 ± 0.44 | 53.62 ± 4.29 | 69.81 | 69.78 | 52.59 |
| p9_rel1000_paper | 5 | 1,2,2024,3,4 | 70.92 ± 0.52 | 70.95 ± 0.49 | 58.13 ± 1.74 | 70.79 | 70.83 | 59.07 |
| p9_la05_clean | 5 | 1,2,2024,3,4 | 67.99 ± 0.95 | 67.68 ± 0.84 | 44.84 ± 4.62 | 68.95 | 68.54 | 43.62 |
| p9_la05_paper | 5 | 1,2,2024,3,4 | 71.62 ± 0.32 | 71.66 ± 0.30 | 61.19 ± 1.45 | 71.41 | 71.46 | 60.06 |
| p9_la10_clean | 5 | 1,2,2024,3,4 | 68.26 ± 1.85 | 68.20 ± 1.59 | 47.05 ± 3.55 | 70.36 | 70.13 | 49.81 |
| p9_la10_paper | 5 | 1,2,2024,3,4 | 71.51 ± 0.32 | 71.59 ± 0.36 | 58.76 ± 0.26 | 71.47 | 71.55 | 59.01 |
| p10_kd10_clean | 5 | 1,2,2024,3,4 | 69.02 ± 1.03 | 68.67 ± 0.96 | 47.54 ± 4.36 | 69.25 | 68.78 | 44.35 |
| p10_kd10_paper | 5 | 1,2,2024,3,4 | 70.94 ± 0.56 | 70.60 ± 0.40 | 50.63 ± 1.11 | 71.16 | 70.78 | 50.82 |
| p10_Dkd_clean | 5 | 1,2,2024,3,4 | 68.91 ± 0.60 | 68.33 ± 0.68 | 43.41 ± 4.05 | 69.13 | 68.56 | 42.42 |
| p10_Dkd_paper | 5 | 1,2,2024,3,4 | 70.71 ± 0.23 | 70.37 ± 0.38 | 50.15 ± 4.05 | 71.47 | 71.07 | 49.38 |
| p10_Dteach_clean | 5 | 1,2,2024,3,4 | 68.59 ± 1.14 | 68.12 ± 1.79 | 45.49 ± 9.22 | 70.12 | 69.73 | 46.53 |
| p10_Dteach_paper | 5 | 1,2,2024,3,4 | 70.71 ± 0.30 | 70.65 ± 0.21 | 54.84 ± 1.56 | 70.55 | 70.46 | 54.74 |
| p10_fkd10_clean | 5 | 1,2,2024,3,4 | 68.85 ± 0.65 | 68.33 ± 0.77 | 46.40 ± 1.41 | 68.88 | 68.36 | 43.70 |
| p10_fkd10_paper | 5 | 1,2,2024,3,4 | 70.52 ± 0.58 | 70.44 ± 0.49 | 53.30 ± 4.09 | 70.55 | 70.47 | 53.68 |
| p10_E_clean | 5 | 1,2,2024,3,4 | 59.74 ± 0.18 | 59.58 ± 0.17 | 32.49 ± 0.99 | 59.46 | 59.30 | 31.97 |
| p10_E_paper | 5 | 1,2,2024,3,4 | 61.17 ± 0.40 | 61.03 ± 0.44 | 36.01 ± 1.00 | 61.18 | 61.05 | 35.74 |
| p10_Ekd_clean | 5 | 1,2,2024,3,4 | 61.42 ± 2.00 | 61.06 ± 2.05 | 34.84 ± 4.02 | 62.29 | 62.00 | 35.48 |
| p10_Ekd_paper | 5 | 1,2,2024,3,4 | 62.83 ± 0.90 | 62.44 ± 0.99 | 36.13 ± 2.94 | 63.40 | 62.95 | 35.34 |

Earlier p9 ensembles: 10 baseline models 69.21 clean / 71.55 paper; baseline + C (10 models) 69.92 / 71.40
(`p9-final-table.md`). The 5-model baseline ensemble (72.23 paper) is partly seed luck: with 10 models it is 71.55.
**No ensemble beats the baseline ensemble** on paper WF1; on clean, la10 (70.13) and Dteach (69.73) come near the
baseline's 69.89, and la10 is the only one above it.

## 4. Cost result (E, from `p10-FE.md`)

| Model | Trainable params | s/epoch (same server load) | Clean WF1 | Paper WF1 |
|---|---|---|---|---|
| Full model | 12,813,835 | ~1.1 | 68.26 | 71.61 |
| E graph-free | 1,782,283 | 0.56 | 59.59 | 61.03 |
| E + KD | 1,782,283 | 0.56 | 61.06 | 62.44 |

About 7x fewer parameters and about 2x faster, for 8.7 to 10.6 WF1 lost. KD from the full model gives back about 1.5.

## 5. What this means

1. **Nothing passes the keep rule.** No single idea and none of the eight combinations raises the clean mean without
   lowering the paper mean.
2. **C (relational KD) remains the only idea that raises clean accuracy** (+1.17, 4/5 seeds, Happy +8), and it lowers
   paper WF1 on all 5 seeds (-0.65). Most of its gain is regularisation: the all-ones control (no teacher
   information) gets +0.83 of it. Validation WF1 does not rise for C.
3. **Stacking does not beat C.** The best combinations (B+C +1.35, C+D +1.34 on the screen seeds) are 0.6 below C alone
   (69.69), so none was promoted. Anything with A is worse: A hurts Happy.
4. **KD on emotion logits (plain, class-weighted, or from a full-context teacher) is flat on clean** (+0.07 to +0.41)
   **and lower on paper on all 5 seeds** (-1.0 to -1.2). Validation WF1 goes up (73.6 to 74.4 to 74.6) but test does not
   follow. The full-context teacher is no more accurate than the baseline (68.12 vs 68.26 clean), and D minus plain KD
   is -0.34 clean, so D has nothing extra to teach.
5. **Class weights in KD add nothing** (F-KD minus plain KD: -0.34 clean, -0.16 paper); they move Happy F1 in
   opposite directions on the two protocols, within seed spread.
6. **E is a speed/size result, not an accuracy one.**
7. **Reproduction:** 71.61 ± 0.36 (paper protocol) and 68.26 ± 0.94 (clean) against 72.81 reported. Clean is lower
   than paper by about 3.4 because paper picks the best epoch on the test set.

## 6. Not run: G

G (an MLLM teacher) was skipped: it is too slow and too risky to finish for the evaluation. It is untested, so
nothing is claimed about whether it would help.

## 7. Sources

| Part | File |
|---|---|
| Plan and rules | `p10-plan.md`, `p10-tasks.md` |
| D (Soma) | `p10-D.md`, `p10_soma_*-summary.md` |
| F-KD and E (Prasanna) | `p10-FE.md`, `p10_prasanna_*-summary.md` |
| Combinations (Aditya) | `p10_aditya_combo1-summary.md`, `p10_aditya_combo2-summary.md` |
| p9 numbers | `p9-final-table.md`, `p9-results.md` |
| Table generator | `scripts/p10_final_table.py`, `scripts/p9_ensemble.py` |
