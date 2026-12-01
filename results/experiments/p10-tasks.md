# p10 task sheet (read with p10-plan.md)

Server: `ssh rashmi_2521cs34@172.30.1.73` (shared account), conda env `graphsmile`. Everyone has their own
worktree and branch. Code is edited on the laptop, committed and pushed, then pulled on the server.
Never `pkill -f` a pattern that matches your own ssh command. Never edit tracked code over ssh.

## Common setup (each person once; replace <you> and <branch>)

On the server:
```
cd /DATA/rashmi_2521cs34/GS_p6 && git fetch origin
git worktree add -b <branch> /DATA/rashmi_2521cs34/GS_p10_<you> origin/experiments/p6-depth-soft-sdp
cd /DATA/rashmi_2521cs34/GS_p10_<you>
sed -i 's#^IEMOCAP_path = .*#IEMOCAP_path = "/DATA/rashmi_2521cs34/data/IEMOCAP.pkl"#' run.py   # local patch, never commit
mkdir -p results/logs results/experiments results/logits teachers
```
On the laptop: `git fetch && git checkout -b <branch> origin/experiments/p6-depth-soft-sdp` (or `git checkout <branch>` after the first push).

Later code updates on the server (the IEMOCAP patch must survive):
```
cd /DATA/rashmi_2521cs34/GS_p10_<you> && git stash && git pull --ff-only origin <branch-with-the-code> && git stash pop
```

Launch (from the laptop; runs in the background on the server):
```
ssh -n rashmi_2521cs34@172.30.1.73 'bash /DATA/rashmi_2521cs34/GS_p10_<you>/scripts/p10_launch.sh /DATA/rashmi_2521cs34/GS_p10_<you> scripts/<name>.jobs <workers>'
```
Collect and push when finished (laptop, Git Bash, repo root, on your branch):
```
nohup bash scripts/p10_collect.sh GS_p10_<you> <name> > p10_collect_<name>.log 2>&1 &
```
Check progress any time: `ssh -n rashmi_2521cs34@172.30.1.73 'ls /DATA/rashmi_2521cs34/GS_p10_<you>/results/experiments | grep -c p10_; ls /DATA/rashmi_2521cs34/GS_p10_<you>/*.done'`

Workers: Aditya 3, Soma 3, Prasanna 3 (9 runs at once at most; drop to 2 if GPUs are full).

---

## Aditya (branch `aditya/p10`, worktree `GS_p10_aditya`)

1. Setup, then launch round 1 combos right away (no new code): `scripts/p10_aditya_combo1.jobs` (12 runs:
   B+C, A+B, A+B+C, C + logit adjustment 1.0; seeds 1, 2, 2024, clean). Start its collect script.
2. **Step 0 (shared code, push to `experiments/p6-depth-soft-sdp`):**
   - `run.py`: `--emo_kd W` (default 0 = off), `--emo_kd_tau T` (default 2), `--emo_kd_cw` (flag).
     Error if `--emo_kd > 0` without `--teacher_path`. With `--emo_kd_cw`, compute class weights from the
     train-split label counts the same way `--class_weight` does (N / (K · n_c)), normalised to mean 1.
   - `trainer.py`, training only, when the teacher is loaded: `t_emo = cat(teacher[v]['emo'][:n])`,
     `kl = KL(log_softmax(s/T) || softmax(t_emo/T)).sum(-1) * T²` per utterance; with cw, multiply by
     `w[label]`; `loss += W * kl.mean()`. Evaluation is unchanged.
   - Parity: flags off, seed 1, clean, 3 epochs must match `p9_base_clean_seed1.log` line for line.
   - Push, then tell Soma and Prasanna "Step 0 is in, pull now".
3. Promote any combo1 arm that passes the promotion rule (5 seeds × {clean, paper}).
4. Round 2 after D and F-KD screens (`scripts/p10_aditya_combo2.jobs`, write it then):
   C+D (`--rel_kd 1000 --emo_kd 1` with the D teacher as `--teacher_path`), C+F-KD (`--rel_kd 1000` + best
   F-KD flags, normal teacher), D+F-KD (best F-KD flags with the D teacher). 3-seed screen, then promote.
5. Merge `soma/p10-D` and `prasanna/p10-FE`, update `p9-final-table.md` (or a new `p10-final-table.md`)
   with every row, ensembles of every confirmed config, and a one-line reason for each idea that fails.

## Soma (branch `soma/p10-D`, worktree `GS_p10_soma`)

1. Setup. Smoke test the full-context window first (2 epochs; it uses more memory):
   `python -u run.py --gpu <free> --port 18555 <BASE from p6_queue.sh with --epochs 2> --win -1 -1 --seed 1 --clean_valid --select_on valid`
2. Launch D teachers now: `scripts/p10_soma_Dteach.jobs` (10 runs; the clean ones dump
   `teachers/p10_Dteach_seed<S>.pk`). Start its collect script.
3. After Step 0 is pushed: pull, launch `scripts/p10_soma_Dkd.jobs` (10 runs). Each student waits for its
   teacher file by itself, so it is safe to launch before the teachers finish. Start its collect script.
4. Compare: D student vs baseline (paired) and vs plain KD `p10_kd10` (Prasanna) on the same seeds. Also
   report the D teacher rows (full-context model). Write `results/experiments/p10-D.md` and push.

## Prasanna (branch `prasanna/p10-FE`, worktree `GS_p10_prasanna`)

1. Setup. Write `--graph_free` (default off) in `model.py` / `run.py`: skip the three heterogeneous graph
   convolutions (use their input features directly), keep encoders, fusion and classifiers. First check
   whether `--heter_n_layers 0 0 0` already gives this; if yes, make `--graph_free` set that. Parity with
   the flag off (3 epochs). Print the parameter count at start. Push to `prasanna/p10-FE`.
2. Launch E as soon as `--graph_free` is pushed and pulled: `scripts/p10_prasanna_E1.jobs` (10 runs, no KD).
   After Step 0: `scripts/p10_prasanna_E2.jobs` (10 runs, E + KD from the normal teacher).
3. After Step 0: pull it into your branch (`git merge origin/experiments/p6-depth-soft-sdp`), launch
   `scripts/p10_prasanna_FKD.jobs` (9 runs: plain KD, class-weighted KD 0.5 and 1.0). Pick the class-weighted
   setting with the higher clean valid WF1; confirm it and plain KD on 5 seeds × {clean, paper}
   (write `scripts/p10_prasanna_FKD2.jobs`).
4. Write `results/experiments/p10-FE.md` (F-KD vs plain KD vs baseline, paired; E and E+KD with params,
   seconds per epoch, accuracy lost) and push.

## Collect names (second argument of p10_collect.sh)

| Person | Job names |
|---|---|
| Aditya | `p10_aditya_combo1`, later `p10_aditya_combo2` and promote files |
| Soma | `p10_soma_Dteach`, `p10_soma_Dkd` |
| Prasanna | `p10_prasanna_E1`, `p10_prasanna_E2`, `p10_prasanna_FKD`, `p10_prasanna_FKD2` |

No Co-Authored-By or any Claude/Anthropic attribution in commits or PRs.
