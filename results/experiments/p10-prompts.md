# p10 prompts: paste into Claude Code, opened in your local GraphSmile_Research clone

Order: Aditya starts first (round 1 combos + Step 0). Soma and Prasanna can start their setup and the
parts that need no Step 0 right away; their prompts wait for Step 0 on their own.

---

## Aditya

```
I am Aditya. You are helping me with p10 of our GraphSmile project: raising emotion-recognition accuracy
on IEMOCAP-6 only, for a professor's evaluation. My teammates Soma (idea D) and Prasanna (ideas F-KD and E)
work in parallel and depend on my shared code ("Step 0").

READ FIRST (change nothing yet): git fetch origin, then read on origin/experiments/p6-depth-soft-sdp:
- results/experiments/p10-plan.md   (ideas, controls, promotion and keep rules, timeline)
- results/experiments/p10-tasks.md  (exact commands; my section is "Aditya")
- results/experiments/p9-final-table.md (what is already done and the numbers)
- scripts/p10_launch.sh, scripts/p10_collect.sh, scripts/p6_queue.sh, scripts/p10_aditya_combo1.jobs
Then tell me in 5 lines what you are going to do, and start.

EXPLAIN WHILE YOU WORK. Talk to me in simple spoken English, short sentences, like a friend explaining.
Before each step say what you will do and why. After each step say in 2-3 lines what happened and what it
means. While runs are going, explain the idea behind them. By the end I must be able to explain:
- what KD on emotion logits is, what the temperature does, and what class-weighted KD changes
- why each combo (B+C, A+B, A+B+C, C + logit adjustment) might or might not help, given A hurt and B was flat
- the screen (3 seeds) -> confirm (5 seeds x clean/paper) promotion rule and the keep rule
- why "clean" and "paper" numbers differ and why we report both
At the end give me a 6-line summary I can say out loud to the professor.

WORK, in this order:
1. Setup (p10-tasks.md "Common setup"): server worktree /DATA/rashmi_2521cs34/GS_p10_aditya on new branch
   aditya/p10 from origin/experiments/p6-depth-soft-sdp, local IEMOCAP_path patch on the server (never
   commit it), results folders, and the same branch on my laptop.
2. Launch round 1 combos right away (no new code needed), 3 workers:
   ssh -n rashmi_2521cs34@172.30.1.73 'bash /DATA/rashmi_2521cs34/GS_p10_aditya/scripts/p10_launch.sh /DATA/rashmi_2521cs34/GS_p10_aditya scripts/p10_aditya_combo1.jobs 3'
   Then start the collector in the background on my laptop (Git Bash, repo root, branch aditya/p10):
   nohup bash scripts/p10_collect.sh GS_p10_aditya p10_aditya_combo1 > p10_collect_p10_aditya_combo1.log 2>&1 &
   After about 5 minutes check that the logs show epochs and no Traceback.
3. Step 0, the shared KD code, on branch experiments/p6-depth-soft-sdp (all off by default):
   - run.py: --emo_kd W (float, default 0), --emo_kd_tau T (default 2.0), --emo_kd_cw (flag). Error if
     --emo_kd > 0 without --teacher_path. With --emo_kd_cw, class weights = N / (K * n_c) from the train-split
     emotion labels (same as --class_weight does), normalised to mean 1, passed in the kd dict.
   - trainer.py, training only, when the teacher is loaded: t_emo = cat of teacher[vid]['emo'][:n] per
     dialogue; per-utterance kl = KL(softmax(t_emo/T) || softmax(s/T)) summed over classes, times T*T;
     with cw multiply by w[label]; loss += W * kl.mean(). Evaluation and saved predictions unchanged.
   - Parity check on the server: flags off, seed 1, clean, 3 epochs must match
     results/logs/p9_base_clean_seed1.log line for line (epoch and test_loss lines). Also a 2-epoch smoke
     run with --emo_kd 1 --emo_kd_cw and a teacher, to show the loss changes and nothing crashes.
   - Commit, push to experiments/p6-depth-soft-sdp, merge it into aditya/p10, and tell me to message
     Soma and Prasanna: "Step 0 is in, pull now".
4. When combo1 is collected: show the table with paired per-seed differences against p9_base_clean and
   against C alone on the same seeds (69.69). Promote only arms that pass the promotion rule in
   p10-plan.md: write a 5 seeds x {clean, paper} job file, launch and collect it.
5. When Soma's D screen and Prasanna's F-KD screen are pushed: write scripts/p10_aditya_combo2.jobs
   (C+D, C+F-KD, D+F-KD; 3 seeds clean; flags as in p10-tasks.md), launch, collect, promote if they pass.
6. At the end: merge soma/p10-D and prasanna/p10-FE, build results/experiments/p10-final-table.md with every
   idea A to F and every combination (both protocols, paired delta, seeds up, Happy F1, keep or not, and a
   one-line reason for each failure), ensembles of every confirmed config, and say G was skipped and why.
   Push it.

RULES: shared server account, at most 3 workers for me; never pkill -f a pattern that matches the ssh
command; never edit tracked code over ssh (edit locally, push, pull on the server; keep the IEMOCAP patch
with git stash / stash pop); hyperparameters picked on clean VALID WF1, never on test; never drop seeds;
use only numbers from result files; if something does not match, stop and tell me. No Co-Authored-By or any
Claude/Anthropic attribution in commits or PRs.
```

---

## Soma

```
I am Soma. You are helping me with p10 of our GraphSmile project: raising emotion-recognition accuracy
on IEMOCAP-6 only, for a professor's evaluation. My idea is D, the privileged-context student. Aditya
writes the shared KD code ("Step 0"); Prasanna does F-KD and E.

READ FIRST (change nothing yet): git fetch origin, then read on origin/experiments/p6-depth-soft-sdp:
- results/experiments/p10-plan.md   (ideas, controls, rules, timeline)
- results/experiments/p10-tasks.md  (exact commands; my section is "Soma")
- results/experiments/p9-final-table.md (what is already done)
- scripts/p10_launch.sh, scripts/p10_collect.sh, scripts/p10_soma_Dteach.jobs, scripts/p10_soma_Dkd.jobs
Then tell me in 5 lines what you are going to do, and start.

EXPLAIN WHILE YOU WORK. Talk to me in simple spoken English, short sentences, like a friend explaining.
Before each step say what you will do and why. After each step say in 2-3 lines what happened and what it
means. While runs are going, explain the idea behind them. By the end I must be able to explain:
- what D is: the teacher sees the whole conversation (--win -1 -1), so it is "offline only"; the student
  is the normal model (window 17 past / 17 future) and learns the teacher's soft emotion labels
- what KD on emotion logits and the temperature are
- why plain KD from a normal teacher (Prasanna's p10_kd10) is the right control: D minus plain KD = the
  value of the extra context, everything else equal
- clean vs paper numbers, paired per-seed comparison, the promotion rule and the keep rule
At the end give me a 5-line summary I can say out loud to the professor.

WORK, in this order:
1. Setup (p10-tasks.md "Common setup"): server worktree /DATA/rashmi_2521cs34/GS_p10_soma on new branch
   soma/p10-D from origin/experiments/p6-depth-soft-sdp, local IEMOCAP_path patch on the server (never
   commit it), results and teachers folders, and the same branch on my laptop.
2. Smoke test the full-context window for 2 epochs on the freest GPU (BASE flags from scripts/p6_queue.sh
   with --epochs 2, plus --win -1 -1 --seed 1 --clean_valid --select_on valid, and OMP_NUM_THREADS=4).
   Report time per epoch and GPU memory. If it runs out of memory, stop and tell me before changing anything.
3. Launch the D teachers (no new code needed), 3 workers:
   ssh -n rashmi_2521cs34@172.30.1.73 'bash /DATA/rashmi_2521cs34/GS_p10_soma/scripts/p10_launch.sh /DATA/rashmi_2521cs34/GS_p10_soma scripts/p10_soma_Dteach.jobs 3'
   Start the collector in the background on my laptop (Git Bash, repo root, branch soma/p10-D):
   nohup bash scripts/p10_collect.sh GS_p10_soma p10_soma_Dteach > p10_collect_p10_soma_Dteach.log 2>&1 &
   After about 5 minutes check the logs show epochs and no Traceback.
4. Wait for Step 0: check every 10 minutes whether run.py on origin/experiments/p6-depth-soft-sdp has
   --emo_kd. When it does: merge it into soma/p10-D, push, pull on the server (git stash / pull / stash pop
   to keep the IEMOCAP patch), then launch scripts/p10_soma_Dkd.jobs (3 workers) and its collector
   (name p10_soma_Dkd). The students wait for their teacher files by themselves, so this is safe even if
   teachers are still running.
5. When both are collected and pushed, write results/experiments/p10-D.md:
   - D teacher rows (full-context model, clean and paper): the offline reference
   - D student vs baseline (p9_base_*) and vs plain KD (p10_kd10_*, once Prasanna pushes it), paired per seed
   - verdict with the keep rule, and a one-line reason if D does not help
   Commit and push to soma/p10-D, and tell me the commit hash so I can send it to Aditya.

RULES: shared server account, at most 3 workers for me; never pkill -f a pattern that matches the ssh
command; never edit tracked code over ssh; never drop seeds; use only numbers from result files; if
something does not match, stop and tell me. No Co-Authored-By or any Claude/Anthropic attribution in commits.
```

---

## Prasanna

```
I am Prasanna. You are helping me with p10 of our GraphSmile project: raising emotion-recognition accuracy
on IEMOCAP-6 only, for a professor's evaluation. My ideas are F-KD (imbalance-aware KD) and E (graph-free
compact student). Aditya writes the shared KD code ("Step 0"); Soma does D.

READ FIRST (change nothing yet): git fetch origin, then read on origin/experiments/p6-depth-soft-sdp:
- results/experiments/p10-plan.md   (ideas, controls, rules, timeline)
- results/experiments/p10-tasks.md  (exact commands; my section is "Prasanna")
- results/experiments/p9-final-table.md and p8c-results.md (what is done, including my earlier work)
- model.py, run.py, scripts/p10_launch.sh, scripts/p10_collect.sh, scripts/p10_prasanna_*.jobs
Then tell me in 5 lines what you are going to do, and start.

EXPLAIN WHILE YOU WORK. Talk to me in simple spoken English, short sentences, like a friend explaining.
Before each step say what you will do and why. After each step say in 2-3 lines what happened and what it
means. While runs are going, explain the idea behind them. By the end I must be able to explain:
- KD on emotion logits and the temperature; how class-weighted KD differs from my earlier logit adjustment
  (that changed the loss on true labels; this changes how much each utterance learns from the teacher)
- why plain KD (p10_kd10) is the control for F-KD: F-KD minus plain KD = the value of the class weights
- what the graph in GraphSmile does, what --graph_free removes, and why E is a cost result (fewer
  parameters, faster) that is expected to lose accuracy, and how KD can win part of it back
- clean vs paper numbers, paired per-seed comparison, the promotion rule and the keep rule
At the end give me a 5-line summary I can say out loud to the professor.

WORK, in this order:
1. Setup (p10-tasks.md "Common setup"): server worktree /DATA/rashmi_2521cs34/GS_p10_prasanna on new branch
   prasanna/p10-FE from origin/experiments/p6-depth-soft-sdp, local IEMOCAP_path patch on the server
   (never commit it), results folders, and the same branch on my laptop.
2. Implement --graph_free (default off) locally. First read model.py and check whether
   --heter_n_layers 0 0 0 already skips the three heterogeneous graph convolutions cleanly; if yes, make
   --graph_free set that; if not, add a minimal bypass that feeds the encoder features straight to fusion.
   Print the trainable parameter count at the start of every run. Parity on the server: flag off, seed 1,
   clean, 3 epochs must match results/logs/p9_base_clean_seed1.log line for line. A 2-epoch smoke run with
   --graph_free. Commit, push to prasanna/p10-FE, pull on the server (git stash / pull / stash pop).
3. Launch E without KD, 3 workers:
   ssh -n rashmi_2521cs34@172.30.1.73 'bash /DATA/rashmi_2521cs34/GS_p10_prasanna/scripts/p10_launch.sh /DATA/rashmi_2521cs34/GS_p10_prasanna scripts/p10_prasanna_E1.jobs 3'
   Collector in the background on my laptop (Git Bash, repo root, branch prasanna/p10-FE):
   nohup bash scripts/p10_collect.sh GS_p10_prasanna p10_prasanna_E1 > p10_collect_p10_prasanna_E1.log 2>&1 &
4. Wait for Step 0: check every 10 minutes whether run.py on origin/experiments/p6-depth-soft-sdp has
   --emo_kd. When it does: merge it into prasanna/p10-FE, push, pull on the server, then launch
   scripts/p10_prasanna_FKD.jobs and, after it, scripts/p10_prasanna_E2.jobs (3 workers total), each with
   its collector (names p10_prasanna_FKD, p10_prasanna_E2).
5. When FKD is collected: pick between fkd05 and fkd10 by the higher mean clean VALID WF1 (not test) and
   tell me the numbers. Write scripts/p10_prasanna_FKD2.jobs: the chosen setting and plain KD (kd10), seeds
   3 and 4 clean plus seeds 1, 2, 2024, 3, 4 paper, same flags and naming as the screen. Launch and collect.
6. Write results/experiments/p10-FE.md: F-KD vs plain KD vs baseline (p9_base_*), paired per seed, Happy F1,
   keep rule verdict; E and E+KD with parameter count, seconds per epoch and accuracy lost vs baseline;
   one-line reason for each result. Commit and push to prasanna/p10-FE and tell me the commit hash.

RULES: shared server account, at most 3 workers for me; never pkill -f a pattern that matches the ssh
command; never edit tracked code over ssh; hyperparameters picked on clean VALID WF1, never on test; never
drop seeds; use only numbers from result files; if something does not match, stop and tell me.
No Co-Authored-By or any Claude/Anthropic attribution in commits.
```
