"""p10: build the rows of p10-final-table.md from results/experiments/*.json (no typed numbers)."""
import json, glob, re, statistics as st
R = 'results/experiments/'
def load(prefix):
    d = {}
    for f in glob.glob(f'{R}{prefix}_seed*.json'):
        d[int(re.search(r'_seed(\d+)\.json', f).group(1))] = json.load(open(f))
    return d
def ms(x): return f'{st.mean(x):.2f} ± {st.stdev(x) if len(x) > 1 else 0:.2f}'
def prot(cfg_prefix, base_prefix):
    r, b = load(cfg_prefix), load(base_prefix)
    if not r: return None
    s = [k for k in sorted(r) if k in (1, 2, 2024, 3, 4)]
    wf = [r[i]['test_f1_emo'] for i in s]; ac = [r[i]['test_acc_emo'] for i in s]
    hp = [100 * r[i]['test_per_class_f1'][0] for i in s]
    d = [r[i]['test_f1_emo'] - b[i]['test_f1_emo'] for i in s]
    return dict(n=len(s), acc=st.mean(ac), wf=ms(wf), d=st.mean(d), up=sum(x > 0 for x in d), happy=st.mean(hp))
# (id, label, clean prefix, paper prefix or None, reason if not kept)
ROWS = [
 ('0', 'Baseline (reproduction)', 'p9_base_clean', 'p9_base_paper', 'reference'),
 ('A', 'Branch self-distillation', 'p9_A_clean', 'p9_A_paper', 'Happy F1 collapses (45.6 to 33.6): Happy is predicted as Excited more often.'),
 ('B', 'Depth SD + depth CE (L=7)', 'p6_dsd03ce03_clean', 'p6_dsd03ce03_paper', 'Flat for accuracy; its value is usable early exits (speed), not accuracy.'),
 ('C', 'Relational KD, rel_kd 1000', 'p9_rel1000_clean', 'p9_rel1000_paper', 'Clean gain, but paper protocol is lower on every seed; mostly regularisation (all-ones control keeps most of it).'),
 ('C ctrl', 'All-ones rel-KD control (no teacher info)', 'p8c_relones1000_clean', None, 'control: shows most of C is regularisation'),
 ('C var', 'Centred rel_kd 10', 'p8c_relc10_clean', 'p8c_relc10_paper', 'Smaller clean gain, paper still lower.'),
 ('F', 'Logit adjustment tau 0.5', 'p9_la05_clean', 'p9_la05_paper', 'Clean mean goes down.'),
 ('F', 'Logit adjustment tau 1.0', 'p9_la10_clean', 'p9_la10_paper', 'Flat on both protocols.'),
 ('KD', 'Plain emotion KD (kd10), normal teacher', 'p10_kd10_clean', 'p10_kd10_paper', 'Paper lower on every seed (0/5 up); clean +0.41 is inside seed noise.'),
 ('D', 'Full-context teacher, KD to window student', 'p10_Dkd_clean', 'p10_Dkd_paper', 'D minus plain KD is -0.34 clean and -0.22 paper; the full-context teacher is no more accurate than the baseline.'),
 ('D teacher', 'Full-context model itself (offline reference)', 'p10_Dteach_clean', 'p10_Dteach_paper', 'reference: not better than the windowed model'),
 ('F-KD', 'Class-weighted KD (fkd10)', 'p10_fkd10_clean', 'p10_fkd10_paper', 'Class weights add nothing over plain KD; paper lower on every seed.'),
 ('E', 'Graph-free student', 'p10_E_clean', 'p10_E_paper', 'Cost result: about 7x fewer parameters, 8.7 to 10.6 WF1 lost.'),
 ('E+KD', 'Graph-free student + KD', 'p10_Ekd_clean', 'p10_Ekd_paper', 'KD recovers only about 1.5 of the loss.'),
]
COMBO = [  # 3 seeds (1, 2, 2024), clean only
 ('A+C', 'Branch SD + rel_kd', 'p9_AC_clean', 'A drags it down; loses C\'s gain.'),
 ('B+C', 'Depth SD + rel_kd', 'p10_BC_clean', 'Below C alone; B was flat alone, so it adds nothing to C.'),
 ('A+B', 'Branch SD + depth SD', 'p10_AB_clean', 'A hurts Happy; B cannot repair it.'),
 ('A+B+C', 'Branch + depth SD + rel_kd', 'p10_ABC_clean', 'Worst arm: A hurts and C cannot rescue it.'),
 ('C+F', 'rel_kd + logit adjustment 1.0', 'p10_CLA_clean', 'Happy F1 is high (54.2) but WF1 is below C alone; the two do not add up (cause not tested).'),
 ('C+D', 'rel_kd + D-teacher KD', 'p10_CD_clean', 'Closest (3/3 seeds up) but 0.65 below C alone, so not promoted.'),
 ('C+F-KD', 'rel_kd + class-weighted KD', 'p10_CF_clean', 'Below C alone, 2/3 seeds up; adding emotion KD to rel_kd did not help (cause not tested).'),
 ('D+F-KD', 'D teacher + class-weighted KD', 'p10_DF_clean', 'Small gain, far below C alone.'),
]
f = lambda p: f"{p['acc']:.2f} | {p['wf']}" if p else '- | -'
print('## 1. Five-seed configs (seeds 1, 2, 2024, 3, 4)\n')
print('| Id | Method | n | Clean Acc | Clean WF1 | Paired Δ clean (up) | Paper Acc | Paper WF1 | Paired Δ paper (up) | Happy F1 clean | Keep? | Why not |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|')
for i, lab, cp, pp, why in ROWS:
    c = prot(cp, 'p9_base_clean'); p = prot(pp, 'p9_base_paper') if pp else None
    if i == '0': keep = 'reference'
    elif p is None: keep = 'control'
    else: keep = 'Yes' if (c['d'] > 0 and p['d'] >= 0) else 'No'
    dc = f"{c['d']:+.2f} ({c['up']}/{c['n']})"; dp = f"{p['d']:+.2f} ({p['up']}/{p['n']})" if p and i != '0' else ''
    if i == '0': dc = ''
    print(f"| {i} | {lab} | {c['n']} | {c['acc']:.2f} | {c['wf']} | {dc} | {f(p)} | {dp} | {c['happy']:.1f} | {keep} | {why} |")
print('\n## 2. Combinations (screen: seeds 1, 2, 2024, clean)\n')
b = prot_b = load('p9_base_clean'); cc = load('p9_rel1000_clean'); S = [1, 2, 2024]
cmean = st.mean(cc[s]['test_f1_emo'] for s in S); bmean = st.mean(b[s]['test_f1_emo'] for s in S)
print(f'Baseline on these seeds {bmean:.2f}; C alone {cmean:.2f}. Promote only if paired Δ ≥ +1.0 **and** above C alone.\n')
print('| Id | Combination | n | Clean WF1 | Paired Δ vs base (up) | vs C alone | Happy F1 | Valid WF1 | Promoted? | Why |')
print('|---|---|---|---|---|---|---|---|---|---|')
for i, lab, cp, why in COMBO:
    r = load(cp); s = sorted(r); x = [r[k]['test_f1_emo'] for k in s]; d = [r[k]['test_f1_emo'] - b[k]['test_f1_emo'] for k in s]
    vc = st.mean(r[k]['valid_f1_emo'] for k in s); h = st.mean(100 * r[k]['test_per_class_f1'][0] for k in s)
    dcm = st.mean(x) - st.mean(cc[k]['test_f1_emo'] for k in s)
    pro = 'Yes' if (st.mean(d) >= 1.0 and dcm > 0) else 'No'
    print(f"| {i} | {lab} | {len(s)} | {ms(x)} | {st.mean(d):+.2f} ({sum(v > 0 for v in d)}/{len(s)}) | {dcm:+.2f} | {h:.1f} | {vc:.2f} | {pro} | {why} |")
