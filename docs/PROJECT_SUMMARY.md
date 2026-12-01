# GraphSmile on IEMOCAP-6: project summary for the presentation and report

Team: Aditya, Soma, Prasanna. Evaluation: 1 Dec 2026. Repo: `AdityaKuranjekar/GraphSmile_Research`,
branch `experiments/p6-depth-soft-sdp` (also `aditya/p10`).

This file is written so that a teammate (or an AI assistant) can build slides and the written report from it
without reading the whole repo. Every number comes from a result file in `results/experiments/` (JSON per run,
summaries, and the `p10-final-table.md` generator script `scripts/p10_final_table.py`). Where something is a
guess about *why*, the text says "cause not tested".

---

## 1. One-paragraph story

We reproduced GraphSmile (a multimodal emotion-recognition-in-conversation model) on IEMOCAP-6 and found that the
paper-style number (about 71.6 WF1) depends on choosing the best epoch **on the test set**. With an honest
validation-based choice the same model gets 68.3. We then tried six ideas to raise accuracy (class weights, a
parameter sweep, three knowledge-distillation ideas A, B, C, logit adjustment F, and later D, E, F-KD plus all
sensible combinations). **No idea passed our pre-registered keep rule** (clean mean up AND paper mean not down).
The one idea that raises the honest number is relational KD (C): +1.17 WF1 and +8 Happy F1, but it lowers the paper
number on all 5 seeds, and a control with no teacher information keeps most of its gain, so it is mostly a
regulariser. The result of the project is therefore a careful, honest negative result plus a corrected evaluation
protocol, not a new state of the art.

---

## 2. Background: what model and what task

- **Task:** classify the emotion of every utterance in a conversation. IEMOCAP-6 has six classes:
  Happy, Sad, Neutral, Angry, Excited, Frustrated. Metric: weighted F1 (WF1) and accuracy; Happy F1 is tracked
  separately because Happy is the weakest class. Test set: 144 Happy utterances, 299 Excited.
- **Model (GraphSmile, IEEE TPAMI 2025, doi 10.1109/TPAMI.2025.3581236):** text, audio and video features per
  utterance, encoded over a window of neighbouring utterances (we use 17 past and 17 future); heterogeneous graph
  layers over the modality pairs (text-video, text-audio, video-audio; L = 7 layers in the paper config for
  IEMOCAP-6); a fused utterance representation H; classifiers for emotion, sentiment, and sentiment *shift*
  (whether the sentiment changes between nearby utterances). Total loss = emotion + sentiment + 0.7 x shift.
- **Paper config for IEMOCAP-6:** `--heter_n_layers 7 7 7 --shift_win 19 --lambd 1 1 0.7 --win 17 17`, lr 1e-4,
  batch 16, hidden 512, dropout 0.2, L2 1e-3, 120 epochs.
- **Paper reports:** 72.77 accuracy / 72.81 WF1 (Happy F1 63.09).

---

## 3. Methodology (the part to explain carefully)

### 3.1 Two protocols and why both are reported
| | Paper protocol | Clean protocol |
|---|---|---|
| Epoch chosen on | best **test** F1 | best **validation** F1 |
| Validation split | repo default (validation dialogues are a subset of the training dialogues) | `--clean_valid`: 108 train / 12 valid dialogues, no overlap |
| What it tells you | comparable with the paper, but optimistic | honest estimate of unseen performance |
| Our baseline (5 seeds) | **71.61 ± 0.36** WF1 | **68.26 ± 0.94** WF1 |

Why they differ (about 3.4 points): the paper protocol looks at the test set to pick the best epoch, so it adds
a selection bonus. In the repo's original code the "validation" set was part of the training set, so its
`valid_f1` was really a training metric. The paper does not state how its reported epoch is chosen. We report both
numbers for every run so that the comparison with the paper is possible and the honest estimate is visible.

Note: with the original (overlapping) split and validation-selected epoch the baseline is 70.82 ± 0.47 (p0), which
is not honest either, because validation overlaps training.

### 3.2 Experimental rules (fixed before running)
- Seeds 1, 2, 2024, 3, 4 (n = 5). Mean ± std over seeds.
- **Paired delta** = same-seed run minus baseline, with the number of seeds that went up ("4/5").
- **Screen** = 3 seeds (1, 2, 2024), clean only. **Confirm** = 5 seeds x {clean, paper}.
- **Promotion rule (screen -> confirm):** clean paired delta vs baseline >= +1.0 WF1; for a combination it must
  also beat the best single part on the same seeds (C alone on seeds 1, 2, 2024 = 69.69).
- **Keep rule:** 5-seed clean mean goes up **and** paper mean does not go down. A test-only gain is never a reason
  to keep a change.
- Hyperparameters are picked on clean validation WF1, never on test. No seeds are dropped. Every idea has a control
  that isolates what it adds. All new flags are off by default; with flags off, logs match the baseline line by line
  (parity check).
- Every run saves its softmax predictions so ensembles can be computed.

### 3.3 Knowledge distillation (KD), in plain words (needed for ideas A to D, F-KD)
A *teacher* is a finished model. The *student* is trained on the true label **and** tries to copy the teacher.
- **KD on emotion logits** (`--emo_kd W --emo_kd_tau T`): the teacher gives 6 scores per utterance. We divide the
  scores by a temperature T (we use 2), take softmax, and push the student's softmax towards the teacher's with a KL
  loss, multiplied by T^2 to keep gradient size stable. Higher T flattens the distribution so the small
  probabilities ("mostly Happy, a bit Excited") become visible; that "dark knowledge" is what a hard label cannot
  carry. Loss: `loss += W * mean over utterances of KL`.
- **Class-weighted KD** (`--emo_kd_cw`): each utterance's KD term is multiplied by a weight for its true class,
  N / (K n_c) normalised to mean 1 (Happy about 1.63, the largest class about 0.55). It makes the student copy the
  teacher more carefully on rare classes.
- Teacher for every KD run = the baseline of the same seed trained under the clean protocol (never test-selected).

---

## 4. Timeline of experiments and decisions

| Phase | What we did | Result | Decision |
|---|---|---|---|
| Reproduction | 4 datasets x 12 variants (modality, loss, structure ablations), paper protocol, seed 2024 | IEMOCAP-6 single seed 71.17 WF1. Tables in `REPRODUCTION.md`, PDFs in `docs/` | reproduced the shape of the paper's tables |
| p0 | Added `--seed`, `--select_on`, `--out_json`, `--clean_valid`; 5-seed baselines | clean baseline 68.26 ± 0.94; other datasets clean: IEMOCAP-4 82.48, MELD 65.38, CMU-MOSEI 43.16 | tooling kept |
| p1 | Class-weighted loss (`--class_weight`) | clean 68.38 ± 0.62 vs 68.26 | rejected (no gain) |
| p1b | Checked the dataset file | server `IEMOCAP.pkl` identical to the README release (md5 bfb8f154...) | data is not the issue |
| p2 | Sensitivity sweep of 8 settings (window, shift window, depth, loss weights) | `shift_5` +0.26, `shift_10` +0.09 on 5 seeds, below the margin (std 0.94); paper protocol slightly lower | all rejected. Caveat: stage-1 screening looked at test WF1 at the validation-selected epoch |
| p3 | Why the ablations with the emotion loss off "collapse" on sentiment | explained as an epoch-selection artifact, not a training failure | explained |
| p5 | Idea A: branch self-distillation | see section 5 | dropped |
| p6, p7 | Ideas B (depth SD) and C (relational / soft shift KD) | see section 5 | B dropped, C not kept |
| p8b, p8c | B at L=3 from scratch (Soma); what drives C's gain (Prasanna) | B: no gain; C: mostly regularisation | informative |
| p9 | 5-seed confirmations of A, B, C, F; ensembles; final table 1 | see `p9-final-table.md` | none kept |
| p10 | D, E, F-KD; all combinations; final table 2 | see section 5 and `p10-final-table.md` | none kept; G skipped |

---

## 5. The ideas, what each does, what happened, and why (the core of the report)

Baseline for all comparisons: clean 68.26 ± 0.94, paper 71.61 ± 0.36, Happy F1 45.6 (clean). n = 5 seeds.

| Id | Idea (one sentence) | Clean WF1 (paired delta) | Paper WF1 (paired delta) | Happy F1 clean | Kept? | Reason (what the data show) |
|---|---|---|---|---|---|---|
| A | **Branch self-distillation.** Six auxiliary heads on the directional modality streams (t<-v, v<-t, ...) learn from the detached fused-H logits. | 67.13 ± 1.09 (-1.14, 1/5) | 69.88 ± 0.69 (-1.73, 0/5) | 33.6 | No | Happy F1 collapses 45.6 to 33.6: Happy is predicted as Excited more often (Soma's confusion-matrix reading, summed over 5 seeds). |
| B | **Depth self-distillation.** Exit heads on each graph layer learn from the final layer (`--depth_sd 0.3 --depth_ce 0.3`). | 68.19 ± 0.64 (-0.08, 2/5) | 71.26 ± 0.43 (-0.35, 0/5) | 45.7 | No | Flat for accuracy. Its value is a *speed* result: layer-1 early exit reaches 65.03 WF1 with depth_sd + depth_ce vs 59.08 with depth_sd only (two B variants; there is no L=7 run without exit heads). L=3 from scratch is 1.01 ± 1.20 below an L=3 baseline (Soma). |
| C | **Relational KD.** Make the student's utterance-to-utterance cosine-similarity matrix of H match the teacher's (`--rel_kd 1000`). | **69.44 ± 0.44 (+1.17, 4/5)** | 70.95 ± 0.49 (-0.65, 0/5) | **53.6** | No (paper down) | Only idea that raises clean. But: (i) paper protocol is lower on all 5 seeds; (ii) the all-ones control with no teacher information gives +0.83 of the +1.17, so most of the gain is regularisation; (iii) validation WF1 does not go up, so validation does not confirm it. |
| F | **Logit adjustment** (shift training logits by tau x log class prior). | tau 0.5: 67.68 (-0.58); tau 1.0: 68.20 (-0.06) | 71.66 (+0.05) / 71.59 (-0.02) | 44.8 / 47.1 | No | Flat or lower on clean. |
| KD | **Plain KD on emotion logits** from the normal teacher (W 1, T 2). | 68.67 ± 0.96 (+0.41, 4/5) | 70.59 ± 0.40 (-1.01, 0/5) | 47.5 | No | Paper lower on every seed; +0.41 clean is inside seed noise. Validation WF1 rises (73.64 to 74.37) but test does not follow. |
| D | **Privileged-context student.** Teacher sees the whole dialogue (`--win -1 -1`, offline only) and the normal window-17 student distils it. | 68.33 ± 0.68 (+0.07, 3/5) | 70.38 ± 0.39 (-1.23, 0/5) | 43.4 | No | The full-context teacher is not more accurate than the baseline (68.12 vs 68.26 clean, 70.65 vs 71.61 paper), so it has nothing extra to teach. D minus plain KD = -0.34 clean, -0.22 paper. |
| F-KD | **Class-weighted KD** (plain KD + `--emo_kd_cw`). | 68.33 ± 0.77 (+0.07, 3/5) | 70.43 ± 0.49 (-1.17, 0/5) | 46.4 | No | F-KD minus plain KD = -0.34 clean, -0.16 paper. Class weights add nothing measurable; Happy F1 moves in opposite directions on the two protocols, within seed spread. |
| E | **Graph-free student** (`--graph_free`: skip the heterogeneous graph layers). | 59.59 ± 0.18 (-8.68, 0/5) | 61.03 ± 0.44 (-10.57, 0/5) | 32.5 | No (cost result) | About 7x fewer parameters (12,813,835 to 1,782,283) and about 2x faster per epoch, at 8.7 to 10.6 WF1 lost. Without the graph an utterance cannot use its neighbours. |
| E+KD | E with KD from the full model. | 61.06 ± 2.05 (-7.20, 0/5) | 62.44 ± 0.99 (-9.17, 0/5) | 34.8 | No | KD recovers only about 1.5 of the loss. |
| G | MLLM teacher | not run | not run | | | Skipped: too slow and risky for the evaluation window. We claim nothing about it. |

### Combinations (3-seed screen, clean; baseline on these seeds 67.71, C alone 69.69)

| Combination | Clean WF1 | Delta vs baseline (seeds up) | vs C alone | Promoted? | What we see |
|---|---|---|---|---|---|
| A+C | 68.11 ± 1.10 | +0.40 (1/3) | -1.58 | No | A drags C down. |
| B+C | 69.06 ± 0.71 | +1.35 (3/3) | -0.63 | No | B was flat alone, so it adds nothing to C. |
| A+B | 67.21 ± 1.91 | -0.50 (1/3) | -2.48 | No | A hurts Happy; B cannot repair it. |
| A+B+C | 66.76 ± 1.56 | -0.95 (1/3) | -2.93 | No | Worst arm. |
| C + logit adjustment | 68.71 ± 1.38 | +1.00 (2/3) | -0.99 | No | Happy F1 high (54.2) but WF1 below C; they do not add (cause not tested). |
| C+D | 69.05 ± 0.36 | +1.34 (3/3) | -0.65 | No | Closest, still below C alone. |
| C+F-KD | 68.31 ± 0.93 | +0.60 (2/3) | -1.38 | No | Emotion KD on top of rel-KD did not help (cause not tested). |
| D+F-KD | 68.04 ± 0.53 | +0.33 (3/3) | -1.65 | No | Small gain, far below C. |

No combination reached the promotion rule, so none was confirmed on 5 seeds x 2 protocols.

### Ensembles (softmax average over the 5 seeds)
Baseline 5-model ensemble: clean 69.89 WF1, paper 72.23 WF1 (0.6 below the paper's 72.81). With 10 baseline models
it is 69.21 / 71.55, so part of the 5-model number is seed luck: the honest ensemble range is about 71.5 to 72.2.
No other config's ensemble beats the baseline ensemble on paper WF1. On clean, logit adjustment tau 1.0 (70.13) is
the only ensemble above the baseline's 69.89. Full list in `results/experiments/p10-final-table.md`.

---

## 6. Findings to put on the slides (accuracy up, down, and why)

1. **Reproduction:** 71.61 ± 0.36 WF1 paper protocol (paper: 72.81); 68.26 ± 0.94 honest clean. The 3.4 gap is
   epoch selection on the test set plus a validation split that overlapped training in the original code.
2. **Accuracy went UP only for C (relational KD):** clean +1.17 (4/5 seeds), Happy F1 +8 (45.6 to 53.6). Reasons it
   is not a real win: paper number down 0.65 on 5/5 seeds; all-ones control keeps +0.83 (regularisation); validation
   WF1 does not rise.
3. **Accuracy went DOWN for A** (clean -1.14, paper -1.73), because Happy collapses and is confused with Excited.
4. **Flat (within seed noise):** B, F, plain KD, D, F-KD on clean (-0.58 to +0.41). On the paper protocol all KD on
   emotion logits is about 1 point lower on every seed.
5. **D did not help because the teacher is no better than the student:** seeing the whole dialogue gave 68.12 clean
   vs 68.26, and the validation score rose (+1.32) but test did not follow.
6. **Class-weighted KD did not help:** it adds nothing over plain KD.
7. **Combinations do not stack:** the best (B+C, C+D at about +1.35) are 0.6 below C alone; anything with A is worse.
8. **E is a size/speed trade-off, not an accuracy gain:** 7x smaller, 2x faster, -8.7 to -10.6 WF1.
9. **Validation WF1 does not predict test WF1** here (many arms raise validation without raising test). Validation is
   only 12 dialogues, so it is a noisy selector. This is a limitation of the clean protocol.

---

## 7. Honest limitations (say these out loud)
- Test set is small (144 Happy utterances); seed std is about 0.5 to 1.0 WF1, so gains below about 1 point are noise.
- The p2 screening looked at test WF1 at the validation-selected epoch (disclosed in `README.md`).
- Reasons marked "cause not tested" are hypotheses. Examples: why A hurts Happy, why combinations do not add.
- D's teacher was trained once per seed; we did not test why full context fails (for example noise from distant
  sentences) or other window sizes.
- Ensembles and paper-protocol numbers exist only for the 5-seed configs, not for the 3-seed combinations.
- E parameter count excludes lazily created graph edge weights of the full model.
- G (MLLM teacher) was not run.

---

## 8. Suggested slide outline (12 slides)
1. Task and model (IEMOCAP-6, GraphSmile, what the paper reports).
2. Reproduction result and the two protocols (71.61 vs 68.26); why they differ.
3. Our evaluation rules: seeds, paired delta, screen/confirm, promotion rule, keep rule.
4. Early passes p1 to p3: class weights, sensitivity sweep, collapse check (all rejected or explained).
5. KD in one slide: teacher, student, temperature, class weights.
6. Ideas A, B, C: what each does (diagram) and result.
7. Ideas F, D, F-KD, E: what each does and result.
8. Table: every idea, clean and paper, paired delta, seeds up, Happy F1, keep or not.
9. Why C is not a win (three-point argument; all-ones control).
10. Combinations (table) and why they do not stack.
11. Ensembles and the honest 71.5 to 72.2 range.
12. Takeaways, limitations, and what we skipped (G).

## 9. Six lines to say to the professor
1. We reproduced GraphSmile on IEMOCAP-6 at 71.61 WF1 (paper protocol) and 68.26 (clean, honest), against 72.81 reported.
2. We tested six ideas (A to F) and eight combinations, each with a control and paired per-seed comparison on the same seeds.
3. The only gain is relational KD: +1.17 clean WF1 and Happy F1 53.6 vs 45.6, but lower on the paper protocol on all 5 seeds, and most of it survives an all-ones control, so it is mostly regularisation.
4. KD on emotion logits (plain, class-weighted, full-context teacher) is flat on clean and about 1 point lower on paper; the full-context teacher is no more accurate than the baseline.
5. No combination beat C alone, and A hurts Happy F1 badly.
6. The graph-free student is a cost result: 7x fewer parameters, about 2x faster, 8.7 to 10.6 WF1 lost. G was skipped, and we claim nothing about it.

---

## 10. Where to find the evidence
| Topic | File |
|---|---|
| Final table (all ideas, combos, ensembles) | `results/experiments/p10-final-table.md` |
| Earlier final table (A, B, C, F) | `results/experiments/p9-final-table.md` |
| Plan, hypotheses, rules | `p10-plan.md`, `p10-tasks.md`, `p9-eval-plan.md` |
| D (Soma) | `p10-D.md` |
| F-KD and E (Prasanna) | `p10-FE.md` |
| C variants and control (Prasanna) | `p8c-results.md` |
| A and B (Soma) | `p9-soma-AB.md`, `p5-branch-sd.md`, `p6-p7-results.md` |
| Protocol and early passes | `README.md` (experiment index), `p0-protocol.md`, `p1-summary.md`, `p2-results.md`, `p3-collapse-check.md` |
| Reproduction tables vs paper | `REPRODUCTION.md`, `docs/paper_vs_reproduced.pdf` |
| Per-run logs / JSON / predictions | `results/logs/`, `results/experiments/*.json`, `results/logits/*.npz` |
| Code for the new flags | `run.py`, `trainer.py`, `model.py` (flags `--emo_kd`, `--emo_kd_tau`, `--emo_kd_cw`, `--graph_free`, `--rel_kd`, `--branch_sd`, `--depth_sd`) |
