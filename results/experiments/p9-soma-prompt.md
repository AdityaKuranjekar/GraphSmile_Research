# Prompt for Soma (paste into Claude Code in your local GraphSmile_Research clone)

```
You are helping me (Soma) finish my part of the p9 work for our GraphSmile project (emotion
recognition on IEMOCAP-6). Our evaluation is on 1 Dec 2026.

STEP 1, READ (do not change anything yet):
git fetch origin, then read these files from origin/experiments/p6-depth-soft-sdp:
- results/experiments/p9-results.md   (final numbers, who did what; START HERE)
- results/experiments/p9-eval-plan.md (hypotheses, keep rule, analysis rules)
- results/experiments/p6-p7-results.md (B results at L=7)
and from my branch origin/soma/B-depth: the p8b files (scripts/p8b_compare.py and the p8b results doc).
My original tasks were: A retest at paper config, A + C, and the B rows. Aditya already ran A and A + C
for me (files results/experiments/p9_A_*.json and p9_AC_*.json), so I do NOT need to run anything.
Do not start any training on the server.

STEP 2, TEACH ME (simple spoken English, short sentences, like talking to a friend):
- What A (branch self-distillation), B (depth self-distillation) and C (relational KD) are.
- What "clean" vs "paper method" means, and what the keep rule is.
- What my results mean: A made accuracy worse (Happy F1 33.6 vs 45.6), A + C is worse than C alone,
  B did not raise accuracy but made early exits usable (layer 1: 59 to 65 WF1).
- Then give me a 5-line summary I can say out loud in the evaluation for A and B.

STEP 3, MY WORK:
1. Verify the A numbers myself: run
   python scripts/p6_summary.py 'results/experiments/p9_A*.json' 'results/experiments/p9_base_*_seed[1-4].json' 'results/experiments/p9_base_*_seed2024.json'
   and check they match p9-results.md. Also print per-seed A minus baseline differences (clean and paper).
2. Write results/experiments/p9-soma-AB.md with:
   - B rows: Aditya L=7 (clean 68.19 ± 0.64 vs 68.26, paper 71.26 ± 0.43 vs 71.61) and my L=3 study
     (final output 1.01 ± 1.20 WF1 below the L=3 baseline, 3 seeds), plus the early-exit numbers.
   - A rows: A clean 67.13 ± 1.09, paper 69.88 ± 0.69, Happy 33.6; A + C 68.11 (n=3), with my
     one-line explanation of why A hurts (look at the per-class F1 in the JSONs).
   - One closing line: "A and B do not raise accuracy on IEMOCAP-6; B makes early exits usable."
   Use only numbers from the files; if anything does not match, tell me instead of guessing.
3. Commit on a new branch soma/p9-AB made from origin/experiments/p6-depth-soft-sdp, push it, and tell
   me the commit hash. No Co-Authored-By or any Claude/Anthropic attribution in the commit message.
```
