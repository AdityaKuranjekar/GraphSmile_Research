# p9: one-night plan to raise IEMOCAP-6 accuracy (for the 1 Dec 2026 evaluation)

Team: Aditya, Soma, Prasanna, running in parallel on the shared server.
Method: labrat `experiment-design` (state the hypothesis, change one thing per run, fixed seeds,
decide the analysis before running).

## 1. Where we start (IEMOCAP-6, full model tva, paper config L=7, shift_win 19, lambd 1 1 0.7)

| | Clean (valid-selected), 5 seeds | Paper method (best test epoch), 5 seeds |
|---|---|---|
| Baseline | WF1 68.26 ± 0.94, Acc 68.65 | WF1 71.61 ± 0.36, Acc 71.62 |
| A branch SD (code-default config, not paper config) | 68.51 vs its own base 67.94 | 70.09 vs 71.49 (worse) |
| B depth SD 0.3 + CE 0.3 | 68.19 (flat) | 71.26 (worse) |
| C `--rel_kd 1000` (3 seeds only) | **69.69 ± 0.36** (+1.4), Happy 55.3 | not run |
| Paper reports | | 72.81 / 72.77 |

## 2. Hypotheses (one per track)

- **H1 (C):** relational KD from a clean teacher (`--rel_kd 1000`) raises clean WF1 by about 1 point and
  does not lower the paper-method number. Also check that 300 and 3000 move in the same direction.
- **H2 (ensemble):** averaging the softmax of the 5 seed models raises WF1 by 0.5 to 1.5 for both
  baseline and C. It is reported as an extra row ("+ 5-seed ensemble"), never as a single model.
- **H3 (F, imbalance-aware loss):** logit adjustment (add τ·log class prior to the logits in the
  emotion loss, training only; Menon et al. 2021 logit-adjusted loss) lifts Happy and WF1. Class weighting was flat before; this is a different
  and usually stronger fix.
- **H4 (A at paper config):** A was never run with the paper config. Retest the best A setting
  (`--branch_sd 1 --sd_tau 2`) so the evaluator cannot say A was tested wrongly.
- **H5 (combine):** stack whatever passes (C + F, C + A) and then ensemble.

- **B (depth SD): done, no new runs.** Tested and reported as a negative result:
  - Aditya, paper config L=7, 5 seeds (depth_sd 0.3 + depth_ce 0.3): clean 68.19 ± 0.64 vs 68.26, paper
    method 71.26 ± 0.43 vs 71.61. Shallow exits did improve (layer 1: 59 to 65 WF1), but the final output did not.
  - Soma (`soma/B-depth`, p8b), L=3 from scratch, 3 seeds: final output 1.01 ± 1.20 WF1 below an L=3 baseline.
  - What we say: B does not raise accuracy on IEMOCAP-6. It makes the early layers usable for early exit,
    which is a speed result, not an accuracy result. Files: `p6-p7-results.md`, `scripts/p8b_compare.py`.

Out for tonight: D causal student and E graph-free student
(built for speed, they lower accuracy by design), G LLM teacher (too slow and risky for one night).

## 3. Who runs what

Everyone uses the same branch `experiments/p6-depth-soft-sdp` (Aditya pushes the new flags first),
the paper config from `scripts/p6_queue.sh`, and **seeds 1, 2, 2024, 3, 4**. Each person runs in their
own worktree and caps their own workers so the shared GPUs do not run out of memory.

| Owner | Track | Runs | Workers |
|---|---|---|---|
| Aditya | C confirm: rel_kd 1000, seeds 1/2/2024/3/4 × {clean, paper}, with `--save_logits` | 10 | 4 |
| Aditya | Baseline with `--save_logits`, 5 seeds × {clean, paper} (needed for a fair ensemble) | 10 | (same 4) |
| Aditya | C trend: rel_kd 300 and 3000, seeds 1/2/2024, clean | 6 | (same 4) |
| Prasanna | F: `--logit_adj 0.5` and `1.0`, seeds 1/2/2024, clean | 6 | 2 |
| Prasanna | F winner: 5 seeds × {clean, paper}, with `--save_logits` | 7 more | 2 |
| Soma | A retest at paper config: `--branch_sd 1 --sd_tau 2`, 5 seeds × {clean, paper} | 10 | 2 |
| Soma | A + C: `--branch_sd 1 --sd_tau 2 --rel_kd 1000`, seeds 1/2/2024, clean | 3 | 2 |
| Soma | B: done (see section 2). Only job is to add the B rows to the final table | 0 | - |
| Morning | C + F combo (5 seeds × {clean, paper}) if both pass, then ensembles | 10 | all |

Total about 62 runs. At about 25 min per run on shared GPUs and 8 workers, the night runs take about
3.5 h of wall time. The morning combo is about 1.5 h more.

## 4. New code (Aditya, before launch; all flags off by default)

- `--save_logits PATH`: at the selected epoch, save test softmax, labels and vids (`.npz`, under 1 MB).
- `--logit_adj τ`: training-only logit adjustment on the emotion loss, using train-split class counts.
- `scripts/p9_ensemble.py`: averages the softmax of the saved files per config and prints Acc, WF1 and
  Happy F1 next to the single-model mean.
- Parity check: flags off must reproduce `p6_base_clean_seed1` for 3 epochs, byte for byte.

## 5. Analysis plan (fixed now, before any result)

- Report both numbers for every config: clean (mean ± std, 5 seeds) and paper method (mean ± std).
- Hyperparameters (rel_kd value, τ) are picked on clean valid WF1 where it separates them, otherwise on
  the clean 3-seed test mean. If we use the test mean to pick, we say so in the slide.
- Keep rule: clean 5-seed mean up and paper-method mean not down. Also show the paired per-seed
  difference, because the seeds are shared.
- Ensemble rows are labelled as ensembles and shown next to the ensembled baseline.
- Crashed runs are retried by the queue. A config with fewer than 5 finished seeds is shown with its n.
- No test-split selection of seeds, no dropping seeds, no new splits.

## 6. Timeline

| When | What |
|---|---|
| T0 | Aditya pushes flags, parity check, writes job files; all three launch |
| T0 + 2 h | First 3-seed results for C trend, F and A. Prasanna and Soma queue their 5-seed runs |
| T0 + 4 h | All night runs done; run the summary and ensemble script |
| Morning | Combo run if C and F both pass; final table and slides |

## 7. Night 2 addendum (fixed before launch, 2026-11-30 ~20:15 IST)

Aditya runs the remaining tracks from `GS_p9_aditya` (`scripts/p9_night2.jobs`, 43 runs, 6 workers),
since F and A had not started. F code is Prasanna's (`--logit_adj`), ported unchanged.
- F: τ 0.5 and 1.0, all 5 seeds × {clean, paper}. τ is picked by the **clean valid WF1 mean over 5 seeds**,
  then the keep rule is applied to that τ only. The other τ is reported, not used.
- A (`--branch_sd 1 --sd_tau 2`) 5 seeds × {clean, paper}; A + C clean, seeds 1/2/2024 (exploratory, n=3).
- Baseline seeds 5, 6, 7, 8, 9 × {clean, paper}, only for a 10-model ensemble. Reported as an extra row
  next to the 5-model ensemble; all 10 seeds are used, none dropped. Single-model means stay on seeds 1/2/2024/3/4.
