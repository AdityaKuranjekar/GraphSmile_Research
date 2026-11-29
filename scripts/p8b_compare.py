"""p8b (KD idea B): per-exit test WF1 of each depth-distilled config next to a baseline trained at that depth.

Clean protocol only (--clean_valid --select_on valid). Baselines: p8b_L2_base (L=2), p8b_L3_base (L=3),
p6_base (L=7). A config's full depth is 3 if its name starts with p8b_L3_, else 7.

Usage: python scripts/p8b_compare.py [results/experiments]
"""
import glob, json, os, re, statistics as st, sys
from collections import defaultdict

d = sys.argv[1] if len(sys.argv) > 1 else 'results/experiments'
g = defaultdict(dict)  # config -> seed -> result
for f in sorted(glob.glob(os.path.join(d, 'p[68]*_clean_seed*.json'))):
    m = re.match(r'(p\w+?)_clean_seed(\d+)\.json$', os.path.basename(f))
    if m:
        r = json.load(open(f))
        if 'valid_f1_emo' in r:  # clean-protocol JSONs only
            g[m.group(1)][int(m.group(2))] = r

base = {2: 'p8b_L2_base', 3: 'p8b_L3_base', 7: 'p6_base'}
ms = lambda xs: f"{st.mean(xs):.2f} ± {st.stdev(xs) if len(xs) > 1 else 0:.2f}" if xs else '-'


def base_f1(L, seeds):
    """Baseline test WF1 at depth L on the given seeds (only seeds both runs have)."""
    b = g.get(base.get(L), {})
    return [b[s]['test_f1_emo'] for s in seeds if s in b]


print('Baselines trained at each depth (clean, test WF1 at the valid-selected epoch):\n')
print('| depth | config | n | test WF1 | test Acc |\n|---|---|---|---|---|')
for L, n in sorted(base.items()):
    rs = list(g.get(n, {}).values())
    print(f"| {L} | {n} | {len(rs)} | {ms([r['test_f1_emo'] for r in rs])} | {ms([r['test_acc_emo'] for r in rs])} |")

print('\nDistilled configs, per exit (delta is paired by seed, on seeds both runs have):\n')
print('| config | n | layer | WF1 (exit/H) | baseline @ layer | n_b | delta (paired) |\n|---|---|---|---|---|---|---|')
for k, runs in sorted(g.items()):
    rs = [runs[s] for s in sorted(runs)]
    if not all('test_exit_f1' in r for r in rs):
        continue
    seeds = sorted(runs)
    L = 3 if k.startswith('p8b_L3_') else 7
    rows = [(l, [r['test_exit_f1'][i] for r in rs]) for i, l in enumerate(rs[0]['exits'])]
    rows.append((f'{L} (H)', [r['test_f1_emo'] for r in rs]))
    for l, xs in rows:
        depth = L if isinstance(l, str) else l
        b = base_f1(depth, seeds)
        both = [s for s in seeds if s in g.get(base.get(depth), {})]
        delta = [x - y for x, y in zip([xs[seeds.index(s)] for s in both], b)]
        print(f"| {k} | {len(rs)} | {l} | {ms(xs)} | {ms(b)} | {len(b)} | {ms(delta) if delta else '-'} |")
