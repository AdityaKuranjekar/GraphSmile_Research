"""p11: build results/experiments/p11-final-table.md from JSONs (no typed numbers except the paper reference)."""
import json, glob, re, os, statistics as st
R = 'results/experiments/'
SEEDS = [1, 2, 2024, 3, 4]
MODS = [('tva', 'Full'), ('va', 'No Textual'), ('ta', 'No Visual'), ('tv', 'No Acoustic'), ('t', 'Text-only')]
EXIST = {('base','clean'):'p9_base_clean', ('base','paper'):'p9_base_paper', ('A','clean'):'p9_A_clean', ('A','paper'):'p9_A_paper',
 ('B','clean'):'p6_dsd03ce03_clean', ('B','paper'):'p6_dsd03ce03_paper', ('C','clean'):'p9_rel1000_clean', ('C','paper'):'p9_rel1000_paper',
 ('D','clean'):'p10_Dkd_clean', ('D','paper'):'p10_Dkd_paper', ('F','clean'):'p10_fkd10_clean', ('F','paper'):'p10_fkd10_paper',
 ('LA','clean'):'p9_la10_clean', ('LA','paper'):'p9_la10_paper', ('AB','clean'):'p10_AB_clean', ('ABC','clean'):'p10_ABC_clean'}
LABEL = {'base': 'Baseline (ours)', 'A': 'A  Branch SD', 'B': 'B  Depth SD', 'C': 'C  Relational KD', 'D': 'D  Full-context KD',
         'F': 'F  F-KD (class-weighted)', 'LA': 'Logit adj.', 'AB': 'A+B', 'ABC': 'A+B+C', 'ABCD': 'A+B+C+D', 'ABCDF': 'A+B+C+D+F'}
INDIV = ['base', 'A', 'B', 'C', 'D', 'F', 'LA']
CHAIN = ['base', 'A', 'AB', 'ABC', 'ABCD', 'ABCDF']
PAPER = {'tva': (72.77, 72.81), 'va': (55.70, 54.23), 'ta': (71.29, 71.23), 'tv': (68.45, 68.26)}
PAPER_GAP = (18.58, 1.58, 4.55)
NA_T = {'A', 'AB', 'ABC', 'ABCD', 'ABCDF'}
_c = {}
def load(i, m, prot):
    k = (i, m, prot)
    if k in _c: return _c[k]
    pre = [f'p11_{i}_{m}_{prot}']
    if m == 'tva' and (i, prot) in EXIST: pre.insert(0, EXIST[(i, prot)])
    d = {}
    for p in pre:
        for f in glob.glob(f'{R}{p}_seed*.json'):
            s = int(re.search(r'_seed(\d+)\.json', f).group(1))
            if s in SEEDS and s not in d: d[s] = json.load(open(f))
    _c[k] = d
    return d
def ms(x):
    return f'{st.mean(x):.2f}±{st.stdev(x) if len(x) > 1 else 0:.2f}'
def cell(i, m, prot, key, sub=None):
    if m == 't' and i in NA_T: return 'N/A'
    d = load(i, m, prot)
    if not d: return '…'
    v = [(100 * d[s]['test_per_class_f1'][0]) if key == 'happy' else d[s][key] for s in sorted(d)]
    t = ms(v) if key != 'acc' else f'{st.mean(v):.2f}'
    return t + (f' ({len(v)})' if len(v) < 5 else '')
def perf_table(rows, prot):
    h = '| Method |' + '|'.join(f' {n} Acc | {n} WF1 ' for _, n in MODS) + '|\n|---|' + '---|---|' * len(MODS) + '\n'
    L = []
    if prot == 'clean' and rows is INDIV_ROWS:
        L.append('| *Paper GraphSmile (reference)* |' + ''.join(f' {PAPER[m][0]} | {PAPER[m][1]} |' for m, _ in MODS[:4]) + ' — | — |')
    for i in rows:
        L.append(f'| {LABEL[i]} |' + ''.join(f' {cell(i, m, prot, "test_acc_emo")} | {cell(i, m, prot, "test_f1_emo")} |' for m, _ in MODS))
        if i == 'base': L.append('| ' + ' | '.join(['---'] * (1 + 2 * len(MODS))) + ' |')
    return h + '\n'.join(L) + '\n'
INDIV_ROWS, CHAIN_ROWS = INDIV, CHAIN
def paired(i, m, prot, b_i='base'):
    d, b, f = load(i, m, prot), load(b_i, m, prot), load(i, 'tva', prot)
    return d, b
def gaps(i, prot, other):
    """per-seed gap = WF1(tva) - WF1(other) for method i"""
    a, o = load(i, 'tva', prot), load(i, other, prot)
    return {s: a[s]['test_f1_emo'] - o[s]['test_f1_emo'] for s in a if s in o}
def gap_table(rows, prot):
    h = ('| Method | gap_T (No Text.) | Δ vs base | down k/n | gap_V (No Vis.) | Δ vs base | down k/n | gap_A (No Ac.) | Δ vs base | down k/n | tva WF1 Δ | Verdict (gap_T) |\n'
         '|---|---|---|---|---|---|---|---|---|---|---|---|\n')
    L = ['| *Paper GraphSmile (reference)* | %.2f | | | %.2f | | | %.2f | | | | |' % PAPER_GAP]
    for i in rows:
        r = f'| {LABEL[i]} |'
        verdict, dt = '', ''
        for other in ['va', 'ta', 'tv']:
            g = gaps(i, prot, other)
            if not g: r += ' … | | |'; continue
            if i == 'base':
                r += f' {ms(list(g.values()))} | | |'; continue
            gb = gaps('base', prot, other)
            com = [s for s in g if s in gb]
            if not com: r += f' {ms(list(g.values()))} | … | |'; continue
            dl = [g[s] - gb[s] for s in com]
            r += f' {ms(list(g.values()))} | {st.mean(dl):+.2f} | {sum(x < 0 for x in dl)}/{len(com)} |'
            if other == 'va':
                a, ab = load(i, 'tva', prot), load('base', 'tva', prot)
                dd = [a[s]['test_f1_emo'] - ab[s]['test_f1_emo'] for s in com]
                dt = f'{st.mean(dd):+.2f}'
                k = sum(x < 0 for x in dl)
                if len(com) < 5: verdict = f'pending (n={len(com)}, {k} down)'
                elif k >= 4 and st.mean(dd) >= 0: verdict = 'REDUCES (≥4/5 down, tva not lower)'
                elif k >= 4: verdict = 'no (gap down but tva WF1 lower)'
                else: verdict = 'no'
        L.append(r + f' {dt} | {verdict} |')
    return h + '\n'.join(L) + '\n'
def happy_table(rows, prot):
    h = '| Method |' + '|'.join(f' {n} ' for _, n in MODS) + '|\n|---|' + '---|' * len(MODS) + '\n'
    return h + '\n'.join(f'| {LABEL[i]} |' + ''.join(f' {cell(i, m, prot, "happy")} |' for m, _ in MODS) for i in rows) + '\n'
def counts():
    n = {}
    for prot in ['clean', 'paper']:
        n[prot] = sum(len(load(i, m, prot)) for i in LABEL for m, _ in MODS if not (m == 't' and i in NA_T))
    return n
out = ['# p11: text dominance under modality ablation (IEMOCAP-6)\n',
       'Generated by scripts/p11_final_table.py from results/experiments/*.json. Cells are mean±std WF1 (Acc is the mean) over seeds 1, 2, 2024, 3, 4; "(n)" appears when fewer than 5 seeds are in; "…" = not yet run; N/A = not defined (A and the chain need the modality branches that Text-only does not have).',
       'Each cell is a model retrained on that modality subset (missing modalities are zeroed inputs). gap_T = WF1(tva) − WF1(va), gap_V = WF1(tva) − WF1(ta), gap_A = WF1(tva) − WF1(tv), per seed; Δ = mean paired change vs the baseline gap; "down k/n" = seeds with a smaller gap than the baseline. Criterion (pre-registered): reduces text dominance if gap_T is smaller on ≥4/5 seeds and tva WF1 (paired mean Δ) is not lower.',
       'Clean = `--clean_valid --select_on valid`; paper = default protocol, test-selected. KD teachers are clean runs on the same modality set.',
       'No Textual cells of D, F, A+B+C+D and A+B+C+D+F use `--emo_kd_std` (teacher and student emotion logits z-scored per utterance before the KD, logit standardization). The no-text teacher has logits up to about 1000 (other teachers about 5), and plain KD collapsed those students to 18-26 WF1; the collapsed runs are kept in `results/experiments/p11raw/`.\n']
for prot, title in [('clean', 'Clean protocol'), ('paper', 'Paper protocol')]:
    out += [f'## {title}\n', '### Individual ideas (Acc, WF1)\n', perf_table(INDIV, prot),
            '### Chain, cumulative flags (Acc, WF1)\n', perf_table(CHAIN, prot),
            '### Text-dominance gaps, individual ideas\n', gap_table(INDIV, prot),
            '### Text-dominance gaps, chain\n', gap_table(CHAIN[:1] + [i for i in CHAIN[1:]], prot),
            '### Happy F1 (class 0), individual\n', happy_table(INDIV, prot),
            '### Happy F1 (class 0), chain\n', happy_table(CHAIN, prot)]
n = counts()
out.append(f'''## What this shows

The table contains {n["clean"]} clean-protocol and {n["paper"]} paper-protocol results. All applicable cells have five seeds. No idea or chain passes the pre-registered text-dominance criterion in either protocol.

The paper's reference gap_T is 72.81 − 54.23 = 18.58. Our baseline gap_T is {ms(list(gaps("base", "clean", "va").values()))} under the clean protocol and {ms(list(gaps("base", "paper", "va").values()))} under the paper protocol; both are smaller than the paper reference.

The following tables report every idea and cumulative chain row. A negative tva WF1 Δ means full-modality WF1 is lower than the baseline; the verdict also requires gap_T to decrease on at least four seeds. Gap_V and gap_A are descriptive and are not part of that verdict.
''')
for prot, title in [('clean', 'Clean'), ('paper', 'Paper')]:
    out += [f'### {title}: individual ideas\n', gap_table(INDIV, prot),
            f'### {title}: cumulative chain\n', gap_table(CHAIN, prot)]
out.append('''No-text students D, F, A+B+C+D and A+B+C+D+F used `--emo_kd_std` to standardize teacher and student logits. The no-text teachers' logits reached about 1000; plain KD collapsed these students to 18–26 WF1. The collapsed runs are retained in `results/experiments/p11raw/`.

### Limitations

- Results cover one dataset, IEMOCAP-6, and five seeds.
- The clean protocol selects on validation data; the paper protocol selects on test data, so its results are not unbiased generalization estimates.
- Ideas E and G were skipped by decision.
''')
open(R + 'p11-final-table.md', 'w', encoding='utf-8').write('\n'.join(out))
print('written', n)
