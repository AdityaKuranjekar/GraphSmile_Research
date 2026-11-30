# p6 / p7 results: KD ideas B (depth self-distillation) and C (soft / relational SDP), IEMOCAP-6

Paper config (L=7, shift_win 19, lambd 1 1 0.7, win 17 17), full model (tva). Regenerate with
`python scripts/p6_summary.py`. Seeds 1, 2, 2024 for the sweep; plus 3, 4 for 5-seed rows.

| config | n | valid WF1 | test WF1 | test Acc | Happy F1 |
|---|---|---|---|---|---|
| p6_base_clean | 5 | 73.64 ± 0.45 | 68.26 ± 0.94 | 68.65 ± 1.21 | 45.62 ± 4.17 |
| p6_base_paper | 5 | - | 71.61 ± 0.36 | 71.62 ± 0.31 | 59.49 ± 3.15 |
| p6_dsd03ce03_clean (B winner) | 5 | 73.66 ± 0.20 | 68.19 ± 0.64 | 68.54 ± 0.90 | 45.73 ± 5.54 |
| p6_dsd03ce03_paper (B winner) | 5 | - | 71.26 ± 0.43 | 71.35 ± 0.40 | 58.65 ± 1.85 |
| p7_rel1000_clean | 3 | 72.57 ± 0.37 | 69.69 ± 0.36 | 69.67 ± 0.48 | 55.31 ± 1.89 |
| p7_sft05t1_clean | 3 | 73.65 ± 0.37 | 68.94 ± 1.06 | 69.17 ± 0.84 | 50.66 ± 2.08 |
| other B/C arms | 3 | see summary script | 67.2 to 68.5 | | |

## Decisions

- **B (depth SD): DROP.** 5-seed confirmation of the best arm (depth_sd 0.3 + depth_ce 0.3) is flat on
  clean (68.19 vs 68.26) and lower on paper protocol (71.26 vs 71.61). Rule needs clean up and paper not down.
  Independent check on `soma/B-depth` (p8b, L=3 from scratch) agrees: H is 1.01 ± 1.20 WF1 below an L=3 baseline.
- **C (soft / relational SDP): one open lead, not kept yet.** `--rel_kd 1000` gives +1.4 clean test WF1 and
  +9.7 Happy F1 over the clean baseline on 3 seeds, with low std. But its clean valid WF1 is the lowest of
  all arms, so it would not be picked by the valid-selection rule; the gain is a test-side observation.
  Next step: 5 seeds × {paper, clean} for rel_kd 1000 (and 300 / 3000 to see if it is a trend), then apply the
  keep rule. sft tau=1 (+0.7) is within noise.
