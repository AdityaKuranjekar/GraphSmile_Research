# p9 prompts for Soma and Prasanna (paste into Claude Code CLI)

Each person opens Claude Code in their local clone of the GraphSmile repo and pastes their prompt.
Wait for Aditya's "flags are in, pull now" message before pasting (Step 0 must be pushed first).

---

## Prompt for Prasanna (part F: logit adjustment)

```
You are helping me (Prasanna) with my part of the p9 experiments for our GraphSmile project
(emotion recognition on IEMOCAP-6). Our evaluation is on 1 Dec 2026, so tonight's runs matter.

FIRST, read these files on branch experiments/p6-depth-soft-sdp (git fetch, then read them):
- results/experiments/p9-eval-plan.md  (hypotheses and analysis rules)
- results/experiments/p9-tasks.md      (my section is "Prasanna: part F")
Check that Aditya's Step 0 is pushed: run.py must have --save_logits and scripts/p6_queue.sh must use
${WT:-...}. If it is not there yet, stop and tell me.

TEACH ME AS WE GO. Before each step, explain in simple spoken English (like talking to a friend,
short sentences, no heavy jargon) what we are doing and why. After each step, tell me in 2-3 lines
what happened and what it means. At the end, give me a 5-line summary I can say out loud in the
evaluation. Topics I must understand by the end:
- What class imbalance is in IEMOCAP and why "Happy" is the weak class.
- What logit adjustment (Menon et al. 2021) does, and why it is only used in training, not at test.
- What tau controls, and why we try 0.5 and 1.0.
- What "clean" (valid-selected) vs "paper method" (best test epoch) means, and why we report both.
- Why we use the same 5 seeds as everyone else, and what the keep rule is.

THE WORK:
1. Create branch prasanna/F-logit-adj from origin/experiments/p6-depth-soft-sdp.
2. Add `run.py --logit_adj TAU` (default 0 = off). Count emotion labels on the TRAIN split once to
   get the class prior. In training only, ADD tau*log(prior) to the emotion logits before the loss
   (the model outputs log-softmax, so add to the pre-softmax logits, or add then re-apply log_softmax).
   Evaluation and saved logits use the unadjusted logits. Note: the sign is PLUS in training
   (the eval-plan text says "subtract"; that is the post-hoc test-time variant, not what we do).
3. Parity check: with --logit_adj 0, seed 1, clean protocol, 3 epochs, the log must match the
   baseline line for line. Show me the diff.
4. Commit and push my branch, then open a PR into experiments/p6-depth-soft-sdp.
   No Co-Authored-By or any Claude/Anthropic attribution in commits or PR text.
5. Server (ssh rashmi_2521cs34@172.30.1.73, conda env graphsmile; shared account, be careful):
   - git worktree add /DATA/rashmi_2521cs34/GS_p9_prasanna prasanna/F-logit-adj
   - copy the IEMOCAP_path patch from /DATA/rashmi_2521cs34/GS_p6/run.py into my worktree's run.py
     (do not commit it), and run: mkdir -p results/logits
   - Write scripts/p9_prasanna.jobs round 1 (6 runs) exactly as in p9-tasks.md, launch with
     2 workers only: WT=/DATA/rashmi_2521cs34/GS_p9_prasanna setsid nohup bash scripts/p6_queue.sh
     scripts/p9_prasanna.jobs 2 > p9_prasanna.out 2>&1 < /dev/null & disown
   - Never edit tracked code over SSH (edit locally, push, git pull there).
   - Never use pkill -f with a pattern that could match the ssh command itself.
6. When round 1 finishes (~1.5 h): pick tau by clean VALID WF1 (not test). Then round 2:
   that tau on seeds 3/4 clean and all 5 seeds paper method (7 runs, 2 workers).
7. Report: a table with clean mean +- std and paper mean +- std, Happy F1, and the per-seed
   difference vs Aditya's p9_base runs. Then push JSONs, logs and .npz files to my branch.
```

---

## Prompt for Soma (part A retest, A + C, B rows)

```
You are helping me (Soma) with my part of the p9 experiments for our GraphSmile project
(emotion recognition on IEMOCAP-6). Our evaluation is on 1 Dec 2026, so tonight's runs matter.

FIRST, read these files on branch experiments/p6-depth-soft-sdp (git fetch, then read them):
- results/experiments/p9-eval-plan.md  (hypotheses and analysis rules)
- results/experiments/p9-tasks.md      (my section is "Soma: A retest at paper config, A + C, B rows")
- results/experiments/p6-p7-results.md (the B results I need for the final table)
Check that Aditya's Step 0 is pushed: run.py must have --save_logits and scripts/p6_queue.sh must use
${WT:-...}. If it is not there yet, stop and tell me.

TEACH ME AS WE GO. Before each step, explain in simple spoken English (like talking to a friend,
short sentences, no heavy jargon) what we are doing and why. After each step, tell me in 2-3 lines
what happened and what it means. At the end, give me a 5-line summary I can say out loud in the
evaluation. Topics I must understand by the end:
- What branch self-distillation (A: --branch_sd, --sd_tau) is and why we retest it at paper config.
- What relational KD (C: --rel_kd 1000) is, what the teacher is, and why A + C might stack.
- Why B (depth self-distillation) is a negative result for accuracy but a positive one for early exit.
- What "clean" (valid-selected) vs "paper method" (best test epoch) means, and why we report both.
- Why we use the same 5 seeds as everyone else, and what the keep rule is.

THE WORK (no new code; the A and C flags already exist):
1. Server (ssh rashmi_2521cs34@172.30.1.73, conda env graphsmile; shared account, be careful).
   My worktree is /DATA/rashmi_2521cs34/GS_p8b. Do NOT check out experiments/p6-depth-soft-sdp
   there (it is already checked out in GS_p6, git will refuse). Instead:
   git fetch && git checkout -b soma/p9-A origin/experiments/p6-depth-soft-sdp
   (commit or stash anything uncommitted on soma/B-depth first; show me git status before).
2. Copy the IEMOCAP_path patch from /DATA/rashmi_2521cs34/GS_p6/run.py into this run.py
   (do not commit it), and run: mkdir -p results/logits
3. Write scripts/p9_soma.jobs (13 runs) exactly as in p9-tasks.md. Launch with 2 workers only:
   WT=/DATA/rashmi_2521cs34/GS_p8b setsid nohup bash scripts/p6_queue.sh scripts/p9_soma.jobs 2
   > p9_soma.out 2>&1 < /dev/null & disown
   - Never edit tracked code over SSH. Never pkill -f a pattern that could match the ssh command.
4. While it runs (~3 h): prepare the B rows for the final table from p6-p7-results.md and
   scripts/p8b_compare.py (Aditya L=7: clean 68.19 +- 0.64 vs 68.26, paper 71.26 +- 0.43 vs 71.61;
   Soma L=3: -1.01 +- 1.20 WF1 vs L=3 baseline), with the line
   "B does not raise accuracy; it makes early exits usable (layer 1: 59 to 65 WF1)".
5. When done, report: A clean and paper mean +- std vs Aditya's p9_base runs, with per-seed
   differences; A + C (n=3, clean only, label it exploratory) vs Aditya's rel1000 seeds 1/2/2024.
6. Push JSONs, logs and .npz files to branch soma/p9-A.
   No Co-Authored-By or any Claude/Anthropic attribution in commits.
```
