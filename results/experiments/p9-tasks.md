# p9 task sheet: who implements and runs what (1 Dec 2026 evaluation)

Read with `p9-eval-plan.md` (hypotheses, analysis rules). Branch: `experiments/p6-depth-soft-sdp`.
Server: `ssh rashmi_2521cs34@172.30.1.73`, conda env `graphsmile`. All three share this account and the
GPUs, so everyone works in their **own worktree** and never starts more workers than listed.

Common facts:
- Paper config is baked into `scripts/p6_queue.sh` (BASE line). Job file lines are `name|flags`.
- Clean protocol = add `--clean_valid --select_on valid`. Paper method = no extra flags.
- Seeds: 1, 2, 2024, 3, 4. Teachers for C: `/DATA/rashmi_2521cs34/GS_p6/teachers/p6_base_clean_seed<N>.pk`.
- Every result is written to `results/experiments/<name>.json` and `results/logs/<name>.log`.
- Do not edit tracked code over SSH. Edit locally, commit, push, then `git pull` in the worktree.
- `run.py` on the server needs the local IEMOCAP_path patch (copy it from `GS_p6/run.py`, do not commit it).
- Never `pkill -f` a pattern that also matches your own ssh command.
- In a new worktree run `mkdir -p results/logs results/experiments results/logits` before launching.

---

## Step 0 (Aditya, first, about 45 min): shared code, then everyone pulls

1. `scripts/p6_queue.sh`: replace the hard-coded `cd /DATA/rashmi_2521cs34/GS_p6` with
   `cd "${WT:-/DATA/rashmi_2521cs34/GS_p6}"` so each person can point it at their own worktree.
2. `run.py --save_logits PATH` (default off): at the selected epoch (valid-selected for clean,
   best-test for paper method) save `np.savez(PATH, prob=test_softmax_emo, label=test_labels, vid=test_vids)`.
3. `scripts/p9_ensemble.py CONFIG_PREFIX...`: for each config, average `prob` over its seed files,
   align by vid, print Acc, WF1, Happy F1 of the ensemble next to the single-model mean ± std.
4. Parity check: flags off, 3 epochs, seed 1, clean must match `p6_base_clean_seed1.log` line for line.
5. Commit, push, message Soma and Prasanna: "flags are in, pull now".

## Aditya: C confirm + ensemble (4 workers)

Worktree: `/DATA/rashmi_2521cs34/GS_p9_aditya` (branch `aditya/p9`; `GS_p6` keeps its old untracked results). Job file `scripts/p9_aditya.jobs` (teacher paths are absolute):

```
p9_base_clean_seed{S}|--seed {S} --clean_valid --select_on valid --save_logits results/logits/p9_base_clean_seed{S}.npz
p9_base_paper_seed{S}|--seed {S} --save_logits results/logits/p9_base_paper_seed{S}.npz
p9_rel1000_clean_seed{S}|--rel_kd 1000 --teacher_path teachers/p6_base_clean_seed{S}.pk --seed {S} --clean_valid --select_on valid --save_logits results/logits/p9_rel1000_clean_seed{S}.npz
p9_rel1000_paper_seed{S}|--rel_kd 1000 --teacher_path teachers/p6_base_clean_seed{S}.pk --seed {S} --save_logits results/logits/p9_rel1000_paper_seed{S}.npz
p9_rel300_clean_seed{S}|--rel_kd 300 ...   (seeds 1, 2, 2024 only)
p9_rel3000_clean_seed{S}|--rel_kd 3000 ... (seeds 1, 2, 2024 only)
```
26 runs. Launch: `WT=/DATA/rashmi_2521cs34/GS_p9_aditya setsid nohup bash scripts/p6_queue.sh scripts/p9_aditya.jobs 4 > p9_aditya.out 2>&1 < /dev/null & disown`

Done when: `python scripts/p6_summary.py` shows rel1000 with n=5 on clean and paper, and
`python scripts/p9_ensemble.py p9_base_clean p9_base_paper p9_rel1000_clean p9_rel1000_paper` prints.

## Prasanna: part F, imbalance-aware loss (2 workers)

Implement (own branch `prasanna/F-logit-adj` off the shared branch after Step 0, about 30 min):
- `run.py --logit_adj TAU` (default 0 = off). Count emotion labels on the training split once, then
  in training only: `logits_emo = logits_emo + TAU * log(prior)` before the emotion NLL loss
  (the model outputs log-softmax, so add to the pre-softmax logits or re-normalise with log_softmax).
  Evaluation uses the unadjusted logits. This is Menon et al. 2021, "Long-tail learning via logit adjustment".
- Parity check: `--logit_adj 0` reproduces the baseline for 3 epochs.
- Push the branch, then open a PR into `experiments/p6-depth-soft-sdp` (or ask Aditya to merge).

Worktree: `git worktree add /DATA/rashmi_2521cs34/GS_p9_prasanna prasanna/F-logit-adj`.
Job file `scripts/p9_prasanna.jobs`, round 1 (6 runs, clean, seeds 1/2/2024):
```
p9_la05_clean_seed{S}|--logit_adj 0.5 --seed {S} --clean_valid --select_on valid --save_logits results/logits/p9_la05_clean_seed{S}.npz
p9_la10_clean_seed{S}|--logit_adj 1.0 --seed {S} --clean_valid --select_on valid --save_logits results/logits/p9_la10_clean_seed{S}.npz
```
Round 2 (after round 1, about 7 runs): the better τ on clean valid WF1, seeds 3/4 clean and all 5 seeds paper.
Launch with `WT=/DATA/rashmi_2521cs34/GS_p9_prasanna ... p9_prasanna.jobs 2`.

## Soma: A retest at paper config, A + C, B rows (2 workers)

No new code (A flags `--branch_sd`, `--sd_tau` already exist). Worktree: reuse
`/DATA/rashmi_2521cs34/GS_p8b` on a new branch `soma/p9-A` from `origin/experiments/p6-depth-soft-sdp`
(the shared branch itself is checked out in `GS_p6`, so git will not check it out twice).
Job file `scripts/p9_soma.jobs` (13 runs):
```
p9_A_clean_seed{S}|--branch_sd 1 --sd_tau 2 --seed {S} --clean_valid --select_on valid --save_logits results/logits/p9_A_clean_seed{S}.npz
p9_A_paper_seed{S}|--branch_sd 1 --sd_tau 2 --seed {S} --save_logits results/logits/p9_A_paper_seed{S}.npz
p9_AC_clean_seed{S}|--branch_sd 1 --sd_tau 2 --rel_kd 1000 --teacher_path /DATA/rashmi_2521cs34/GS_p6/teachers/p6_base_clean_seed{S}.pk --seed {S} --clean_valid --select_on valid   (seeds 1, 2, 2024)
```
Launch with `WT=/DATA/rashmi_2521cs34/GS_p8b ... p9_soma.jobs 2`.
B: no runs. Copy the B rows (Aditya L=7 and Soma L=3) into the final table, with one line:
"B does not raise accuracy; it makes early exits usable (layer 1: 59 to 65 WF1)".

---

## Morning (all, about 2 h before the evaluation)

1. Each person pushes their JSONs, logs and `.npz` files (all under 1 MB) to their branch.
2. Aditya merges, runs `p6_summary.py` and `p9_ensemble.py`, applies the keep rule from `p9-eval-plan.md`.
3. If C and F both pass: queue C + F (`--rel_kd 1000 --logit_adj τ`), 5 seeds × {clean, paper}, all workers.
4. Final table: baseline, A, B, C, F, best combo, and each of those as a 5-seed ensemble. Two numbers per row.

## Prompt to paste after restarting Claude Code (labrat loaded)

```
/labrat:experiment-design Read results/experiments/p9-eval-plan.md and p9-tasks.md on branch
experiments/p6-depth-soft-sdp. Check the plan against the labrat method (one variable per run, baseline
under the same setup, resource estimate, analysis plan fixed before running) and fix any gap.
Then do Step 0 for Aditya, run the parity check, push, and launch p9_aditya.jobs on the server.
```
