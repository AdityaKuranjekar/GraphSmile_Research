# p10: finish D, E, F-KD and the combinations (IEMOCAP-6 only)

Goal: raise IEMOCAP-6 accuracy, or show with evidence why each idea does not. G (MLLM teacher) is skipped
(too slow for the evaluation; say so in the slides). Done so far: A, B, C, F (logit adjustment), A+C,
ensembles. See `p9-final-table.md`.

## Fixed setup (same as p9)

- Paper config from `scripts/p6_queue.sh`. Seeds 1, 2, 2024, 3, 4. Clean = `--clean_valid --select_on valid`.
- Baseline: `p9_base_clean` / `p9_base_paper` (68.26 / 71.61). Every run saves predictions (`--save_logits`).
- One variable per run. Each new idea has a control run that isolates what it adds.
- **Screen** = 3 seeds (1, 2, 2024), clean only. **Confirm** = 5 seeds × {clean, paper}.
- **Promotion rule (screen → confirm):** clean paired Δ vs baseline on the 3 seeds ≥ +1.0 WF1. For combos,
  the arm must also beat the best single part on the same seeds (C alone on seeds 1, 2, 2024 = 69.69).
- **Keep rule (unchanged):** 5-seed clean mean up and paper mean not down. Report paired Δ and seeds up.
- Hyperparameters are picked on clean valid WF1, never on test. Nothing is dropped; crashed runs are retried.

## Ideas and hypotheses

| Id | Idea | Exact definition | Control (one variable) | Hypothesis |
|---|---|---|---|---|
| D | Privileged-context student | Teacher sees the whole dialogue (`--win -1 -1`, offline only, it cannot run live). It is trained clean and dumps its outputs. The normal student (window 17/17) learns its emotion logits with KD (`--emo_kd 1 --emo_kd_tau 2`) | Same KD from a normal teacher (`p10_kd10`, Prasanna) | Full-context soft labels carry information the windowed model misses, so D > plain KD |
| F-KD | Imbalance-aware KD | KD on teacher emotion logits, each utterance's KD term weighted by inverse class frequency of its true label (`--emo_kd_cw`, weights normalised to mean 1) | Plain KD (`p10_kd10`) | Up-weighting rare classes (Happy) in KD lifts Happy and WF1 |
| E | Graph-free compact student | `--graph_free`: skip the heterogeneous graph layers, keep encoders and classifier. Alone and with KD from the full model | E alone vs E + KD | E is a cost result: it loses accuracy; KD should recover part of it. Report params and time per epoch |
| Combos | Stack parts | Round 1 (no new code): B+C, A+B, A+B+C, C + logit adjustment. Round 2 (after D, F-KD): C+D, C+F-KD, D+F-KD | Each part alone (already measured) | Only stacks of parts that help (C, maybe D, F-KD) can help; A is expected to hurt |

The D teacher is also reported as its own row ("full-context, offline"): an upper-bound reference.

## Who does what

| Person | Work | New code | Runs |
|---|---|---|---|
| **Aditya** | Step 0: `--emo_kd`, `--emo_kd_tau`, `--emo_kd_cw` (shared by D, F-KD, E). Round 1 combos now. Round 2 combos after D and F-KD. Merge and final table | ~40 lines | 12 + ~12 + confirms |
| **Soma** | D: teachers now (no code), students after Step 0. Confirm if promoted | none | 10 teachers + 10 students |
| **Prasanna** | F-KD screen after Step 0, then confirm the best. E: write `--graph_free`, run E and E+KD | ~20 lines | 9 + ~13, 20 |

Dependencies: Step 0 blocks D students, F-KD and E+KD. D teachers, round 1 combos and E (no KD) do not wait.

## Time estimate (shared server, ~1.5 to 2 min per run when 6 to 8 run in parallel)

| Hour | Aditya | Soma | Prasanna |
|---|---|---|---|
| 0:00 | launch combo1; write Step 0 | worktree, smoke test, launch D teachers | worktree, write `--graph_free` |
| 0:45 | push Step 0, tell others | queue D students (they wait for teachers) | launch F-KD screen and E |
| 1:30 | read combo1, promote winners | D results; confirm if promoted | pick F-KD winner on valid, confirm 5 × 2 |
| 2:30 | round 2 combos | help Aditya / write D rows | write F-KD and E rows |
| 3:30 | merge all, final table and slides | | |

## Running in the background and getting results back

- Start jobs with `scripts/p10_launch.sh` over ssh. The jobs keep running after ssh closes or the laptop sleeps.
- Each person runs `scripts/p10_collect.sh` on their laptop in the background. It waits for the done marker,
  copies results, writes `<jobs>-summary.md` (mean ± std, ensembles), commits and pushes to their branch.
  The server cannot push (no GitHub login), so this step runs on the laptop.
- Branches: `aditya/p10`, `soma/p10-D`, `prasanna/p10-FE`, all from `experiments/p6-depth-soft-sdp`.
  Aditya merges them for the final table. Commands are in `p10-tasks.md`.
