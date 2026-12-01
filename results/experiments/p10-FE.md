# p10 F-KD and E (Prasanna, 1 Dec 2026)

IEMOCAP-6, full model, paper config. Seeds 1, 2, 2024, 3, 4. Clean = epoch picked on held-out valid; paper = best test
epoch. Baseline = `p9_base_*` (68.26 clean, 71.61 paper). Paired Δ = same-seed run minus baseline, WF1; "(k/5)" = seeds up.
All numbers are computed from `results/experiments/*.json`. Happy = class 0.
Teacher for every KD run = the same-seed clean baseline (`GS_p6/teachers/p6_base_clean_seed<S>.pk`), also for paper runs.

## Flags
- `--emo_kd W --emo_kd_tau 2`: KL(student || teacher) on the emotion logits at temperature 2, times T², weight W.
- `--emo_kd_cw`: each utterance's KD term is multiplied by the inverse-frequency weight of its true class (mean 1). F-KD = plain KD + this flag.
- `--graph_free` (new, off by default): sets `--heter_n_layers 0 0 0`; the graph module returns its input at 0 layers, so no
  graph is built. Each run prints `trainable parameters: N`. Parity with the flag off: epochs 1 to 3 of seed 1 clean are
  byte-identical to `p9_base_clean_seed1.log`.

## Results (n = 5 seeds each)

| Config | Protocol | n | Test Acc | Test WF1 | Valid WF1 | Happy F1 | Paired Δ vs baseline (seeds up) | Per-seed Δ |
|---|---|---|---|---|---|---|---|---|
| Baseline | clean | 5 | 68.65 ± 1.21 | 68.26 ± 0.94 | 73.64 ± 0.45 | 45.62 ± 4.17 |  |  |
| Baseline | paper | 5 | 71.62 ± 0.31 | 71.61 ± 0.36 | - | 59.49 ± 3.15 |  |  |
| Plain KD (kd10) | clean | 5 | 69.02 ± 1.03 | 68.67 ± 0.96 | 74.37 ± 0.45 | 47.54 ± 4.36 | +0.41 (4/5) | +1.11, +0.11, +0.95, +0.86, -0.99 |
| Plain KD (kd10) | paper | 5 | 70.94 ± 0.56 | 70.59 ± 0.40 | - | 50.63 ± 1.11 | -1.01 (0/5) | -1.88, -1.18, -0.66, -0.82, -0.52 |
| F-KD (fkd10) | clean | 5 | 68.85 ± 0.65 | 68.33 ± 0.77 | 74.62 ± 0.15 | 46.40 ± 1.41 | +0.07 (3/5) | +0.19, +1.16, +1.34, -1.45, -0.90 |
| F-KD (fkd10) | paper | 5 | 70.80 ± 0.56 | 70.43 ± 0.49 | - | 53.30 ± 4.09 | -1.17 (0/5) | -2.14, -1.53, -0.81, -1.01, -0.37 |
| E graph-free | clean | 5 | 59.74 ± 0.18 | 59.59 ± 0.18 | 69.15 ± 0.32 | 32.49 ± 0.99 | -8.68 (0/5) | -8.80, -7.31, -8.18, -9.23, -9.86 |
| E graph-free | paper | 5 | 61.17 ± 0.41 | 61.03 ± 0.44 | - | 36.01 ± 1.00 | -10.57 (0/5) | -10.96, -10.70, -9.44, -11.01, -10.75 |
| E + KD | clean | 5 | 61.42 ± 2.00 | 61.06 ± 2.05 | 69.46 ± 0.73 | 34.84 ± 4.02 | -7.20 (0/5) | -5.99, -9.45, -5.33, -7.52, -7.72 |
| E + KD | paper | 5 | 62.84 ± 0.90 | 62.44 ± 0.99 | - | 36.13 ± 2.94 | -9.17 (0/5) | -8.42, -10.45, -7.71, -10.26, -9.00 |

## F-KD (class-weighted KD) vs plain KD

Setting choice (screen, 3 seeds, clean **valid** WF1, not test): fkd10 74.61, fkd05 74.25, kd10 74.25 -> fkd10 chosen.
Confirm = seeds 3 and 4 clean added to the screen's seeds 1, 2, 2024, plus 5 paper seeds, for fkd10 and kd10.

| Comparison | Clean WF1 | Paper WF1 | Happy F1 (clean / paper) |
|---|---|---|---|
| F-KD minus plain KD (paired) | -0.34 (3/5 up) | -0.16 (1/5 up) | -1.14 / +2.67 |
| F-KD minus baseline (paired) | +0.07 (3/5) | -1.17 (0/5) | +0.8 / -6.2 |
| Plain KD minus baseline (paired) | +0.41 (4/5) | -1.01 (0/5) | +1.9 / -8.9 |

- **Keep rule** (clean mean up and paper mean not down): F-KD **No** (paper -1.17). Plain KD **No** (paper -1.01).
- **Value of the class weights** = F-KD minus plain KD = -0.34 clean, -0.16 paper. Not positive; the weights add nothing measurable.
- **Happy F1:** weights lift paper-protocol Happy (+2.67 over plain KD) but not clean (-1.14); the differences are within the seed spread.
- **Validation WF1 goes up** with KD (baseline 73.64, plain KD 74.37, F-KD 74.62) but test does not follow, as in p9 for C.
- The screen's 3-seed clean paired gain for fkd10 was +0.90 (seeds 1, 2, 2024), below the +1.0 promotion bar. It was confirmed anyway as the task sheet asked; the confirm does not support it.
- Reason: the teacher is the same model that is being trained (same seed, same architecture), so its soft labels add little; up-weighting rare classes in KD does not fix the Happy/Excited confusion.

## E (graph-free) and E + KD

| Model | Trainable params | s/epoch (mean, shared server) | Clean WF1 | Lost vs baseline (clean) | Paper WF1 | Lost vs baseline (paper) |
|---|---|---|---|---|---|---|
| Full model (baseline) | 12,813,835 | ~1.1 (kd10/fkd10 runs, seeds 1, 2, 2024, run alongside E) | 68.26 | | 71.61 | |
| E graph-free | 1,782,283 | 0.56 | 59.59 | -8.68 (0/5) | 61.03 | -10.57 (0/5) |
| E + KD (plain, tau 2, W 1) | 1,782,283 | 0.56 | 61.06 | -7.20 (0/5) | 62.44 | -9.17 (0/5) |

- E has about 7x fewer parameters and runs about 2x faster per epoch than the full model measured under the same server load. The p9 baseline logs
  show 3.6 s per epoch but were run under heavier load, so they are not used for the speed ratio. Parameter counts are at the start of training (the lazily created graph edge weights of the full model are not included).
- E loses 8.7 (clean) to 10.6 (paper) WF1 on every seed; Happy F1 drops from 45.6 to 32.5. E is a cost result, not an accuracy result.
- KD from the full model wins back +1.47 clean (4/5 seeds) and +1.40 paper (5/5 seeds) over E alone: about 1.5 of the 8.7 to 10.6 lost.
- Reason: the graph is what lets an utterance use its neighbours in the dialogue; without it the model sees each utterance alone, and a teacher's soft labels cannot supply that missing context.

## Verdict
- F-KD: does not pass the keep rule and does not beat plain KD. Plain KD does not pass either. Neither improves on the baseline.
- E: 7x smaller and about 2x faster, at -8.7 to -10.6 WF1. KD recovers about 1.5 points of that.

Jobs: `scripts/p10_prasanna_E1.jobs`, `_FKD.jobs`, `_E2.jobs`, `_FKD2.jobs`. Summaries: `p10_prasanna_*-summary.md`.
