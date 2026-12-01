# p10 prompts (paste into Claude Code in your local GraphSmile_Research clone)

## Soma (idea D)

```
You are helping me (Soma) with p10 of our GraphSmile project (emotion recognition, IEMOCAP-6 only).
git fetch origin, then read on origin/experiments/p6-depth-soft-sdp:
results/experiments/p10-plan.md, results/experiments/p10-tasks.md (my section: "Soma"),
results/experiments/p9-final-table.md. My idea is D, the privileged-context student.

TEACH ME AS WE GO in simple spoken English (short sentences): what D is, why the teacher sees the whole
dialogue but the student does not, what KD on emotion logits means, why plain KD (Prasanna's p10_kd10)
is the right control, and how to read clean vs paper numbers and the keep rule.

DO, in order, exactly as p10-tasks.md says:
1. Common setup: server worktree /DATA/rashmi_2521cs34/GS_p10_soma on new branch soma/p10-D, local
   IEMOCAP_path patch (never commit it), laptop branch soma/p10-D.
2. Smoke test --win -1 -1 for 2 epochs. If it runs out of GPU memory, tell me before changing anything.
3. Launch scripts/p10_soma_Dteach.jobs with scripts/p10_launch.sh (3 workers), then start
   scripts/p10_collect.sh GS_p10_soma p10_soma_Dteach in the background on my laptop.
4. Wait for Aditya's "Step 0 is in" (check that run.py has --emo_kd on origin/experiments/p6-depth-soft-sdp).
   Pull it on the server (keep the IEMOCAP patch), launch scripts/p10_soma_Dkd.jobs and its collect script.
5. When both are pushed: write results/experiments/p10-D.md (D student vs baseline and vs p10_kd10,
   paired per seed; D teacher rows; one-line reason if D fails the keep rule). Commit and push.
Rules: one shared server account; at most 3 workers; never pkill -f a pattern matching the ssh command;
never edit tracked code over ssh; use only numbers from the result files. No Co-Authored-By or any
Claude/Anthropic attribution in commits.
```

## Prasanna (ideas F-KD and E)

```
You are helping me (Prasanna) with p10 of our GraphSmile project (emotion recognition, IEMOCAP-6 only).
git fetch origin, then read on origin/experiments/p6-depth-soft-sdp:
results/experiments/p10-plan.md, results/experiments/p10-tasks.md (my section: "Prasanna"),
results/experiments/p9-final-table.md. My ideas are F-KD (imbalance-aware KD) and E (graph-free student).

TEACH ME AS WE GO in simple spoken English (short sentences): what KD on emotion logits is, how
class-weighted KD differs from my earlier logit adjustment, why plain KD is the control, what the
graph-free student removes and why it is a cost result, and how to read clean vs paper and the keep rule.

DO, in order, exactly as p10-tasks.md says:
1. Common setup: server worktree /DATA/rashmi_2521cs34/GS_p10_prasanna on new branch prasanna/p10-FE,
   local IEMOCAP_path patch (never commit it), laptop branch prasanna/p10-FE.
2. Implement --graph_free (default off): first check if --heter_n_layers 0 0 0 already skips the graph.
   Parity with the flag off (3 epochs, seed 1, clean, must match results/logs/p9_base_clean_seed1.log),
   print the parameter count, commit, push, pull on the server.
3. Launch scripts/p10_prasanna_E1.jobs with scripts/p10_launch.sh (3 workers) and its collect script.
4. Wait for Aditya's "Step 0 is in" (run.py has --emo_kd on origin/experiments/p6-depth-soft-sdp), merge it
   into my branch, pull on the server, launch scripts/p10_prasanna_FKD.jobs and scripts/p10_prasanna_E2.jobs
   with their collect scripts.
5. Pick the class-weighted setting with the higher clean VALID WF1 (not test). Write
   scripts/p10_prasanna_FKD2.jobs: that setting and plain KD (p10_kd10) on seeds 3, 4 clean and all 5 seeds
   paper. Launch and collect.
6. Write results/experiments/p10-FE.md (F-KD vs plain KD vs baseline, paired per seed; E and E+KD with
   parameter count, seconds per epoch and accuracy lost; one-line reason for each result). Commit and push.
Rules: one shared server account; at most 3 workers; never pkill -f a pattern matching the ssh command;
never edit tracked code over ssh; use only numbers from the result files. No Co-Authored-By or any
Claude/Anthropic attribution in commits.
```
