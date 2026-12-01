# Prompt for a teammate's Claude (copy everything inside the box)

```
I am a member of a 3-person student team (Aditya, Soma, Prasanna). We tried to raise emotion-recognition accuracy
on IEMOCAP-6 with the GraphSmile model and now need a PRESENTATION and a WRITTEN REPORT for a professor's
evaluation. All experiments are finished. Your job is to turn our results into slides and a report. Do not run any
experiments and do not change code.

REPO: https://github.com/AdityaKuranjekar/GraphSmile_Research  (branch: experiments/p6-depth-soft-sdp)

STEP 1. Get the files (change nothing in the repo):
  git clone https://github.com/AdityaKuranjekar/GraphSmile_Research.git
  cd GraphSmile_Research && git checkout experiments/p6-depth-soft-sdp && git pull
(If I already have the repo: git fetch origin && git checkout experiments/p6-depth-soft-sdp && git pull.)

STEP 2. Read these in this order, then tell me in 5 lines what you understood:
  1. docs/PROJECT_SUMMARY.md                      <- the main brief: story, methodology, every idea, results, reasons,
                                                     limitations, slide outline, 6-line spoken summary
  2. results/experiments/p10-final-table.md       <- every idea and combination, both protocols, ensembles
  3. results/experiments/p9-final-table.md        <- earlier table (ideas A, B, C, F)
  4. results/experiments/p10-D.md, p10-FE.md, p8c-results.md, p9-soma-AB.md  <- details per idea
  5. results/experiments/README.md, REPRODUCTION.md  <- protocol, reproduction vs the paper

RULES (important):
  - Use ONLY numbers that appear in those files. If a number is missing, say "not in the files" and ask me.
    Never invent, round differently, or "improve" a result.
  - Always report BOTH protocols: "clean" (epoch picked on validation, honest) and "paper" (epoch picked on test,
    comparable with the paper). Explain why they differ (about 3.4 WF1).
  - Be honest: our result is mostly NEGATIVE. No idea passed our keep rule (clean mean up AND paper mean not down).
    Relational KD (C) is the only idea that raises clean accuracy, and PROJECT_SUMMARY.md explains why that is not a
    real win. Keep the "cause not tested" wording where the files say it; do not turn a hypothesis into a fact.
  - Explain in simple language: knowledge distillation (teacher, student, temperature, class-weighted KD), the
    screen (3 seeds) -> confirm (5 seeds x clean/paper) rule, paired delta, and the keep rule.
  - The test set is small and seed std is about 0.5 to 1.0 WF1, so gains below about 1 point are noise.
  - Idea G (MLLM teacher) was NOT run (too slow and risky). Say so; claim nothing about it.
  - No Claude/Anthropic attribution, no Co-Authored-By lines, in any commit or document.

STEP 3. Then produce (ask me which first, or do them in this order):
  A. A 12-slide outline following section 8 of docs/PROJECT_SUMMARY.md, with the exact numbers, a suggested figure
     or table per slide, and 2-3 speaker-note sentences per slide.
  B. The written report (abstract, introduction, background on GraphSmile, methodology and evaluation protocol,
     experiments per idea with hypothesis / definition / result / reason, combinations, ensembles, discussion of
     why accuracy went up or down, limitations, conclusion, references to the repo files).
  C. A short Q&A sheet: the 15 hardest questions a professor could ask (for example "why is clean lower than paper?",
     "why did D not help?", "is C's gain real?", "why did you skip G?") with short, honest answers.
  D. A 1-minute spoken summary (the 6 lines in section 9 of PROJECT_SUMMARY.md, tightened).

My part of the work is: <WRITE YOUR PART HERE, e.g. "slides 1-6 and the methodology section">.
Start by doing STEP 1 and STEP 2, then tell me your 5-line understanding.
```
