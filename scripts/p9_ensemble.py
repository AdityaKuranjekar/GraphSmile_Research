"""p9: 5-seed softmax ensemble per config, next to the single-model mean ± std.

Usage: python scripts/p9_ensemble.py CONFIG_PREFIX [...] [--dir results/logits]
A config prefix such as p9_base_clean matches results/logits/p9_base_clean_seed*.npz.
Each .npz holds prob (N, C), label (N,), uid (N,) from run.py --save_logits.
Rows are aligned by uid; labels must agree across seeds. Happy = class 0.
"""
import argparse, glob, os, re, statistics as st
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

ap = argparse.ArgumentParser()
ap.add_argument('configs', nargs='+')
ap.add_argument('--dir', default='results/logits')
a = ap.parse_args()


def scores(label, pred):
    return (100 * accuracy_score(label, pred), 100 * f1_score(label, pred, average='weighted'),
            100 * f1_score(label, pred, labels=[0], average=None, zero_division=0)[0])


ms = lambda xs: f"{st.mean(xs):.2f} ± {st.stdev(xs) if len(xs) > 1 else 0:.2f}"
print('| config | n | seeds | single Acc | single WF1 | single Happy | ens Acc | ens WF1 | ens Happy |')
print('|---|---|---|---|---|---|---|---|---|')
for c in a.configs:
    files = sorted(glob.glob(os.path.join(a.dir, f'{c}_seed*.npz')))
    if not files:
        print(f'| {c} | 0 | - | | | | | | |')
        continue
    ref, prob_sum, singles, seeds = None, None, [], []
    for f in files:
        d = np.load(f)
        order = np.argsort(d['uid'])
        uid, prob, label = d['uid'][order], d['prob'][order], d['label'][order]
        if ref is None:
            ref = (uid, label)
            prob_sum = np.zeros_like(prob, dtype=np.float64)
        elif not (np.array_equal(uid, ref[0]) and np.array_equal(label, ref[1])):
            raise SystemExit(f'{f}: utterance ids or labels differ from {files[0]}')
        prob_sum += prob
        singles.append(scores(label, prob.argmax(1)))
        seeds.append(re.search(r'_seed(\d+)\.npz$', f).group(1))
    ens = scores(ref[1], prob_sum.argmax(1))
    sa, sw, sh = zip(*singles)
    print(f"| {c} | {len(files)} | {','.join(seeds)} | {ms(sa)} | {ms(sw)} | {ms(sh)} | "
          f"{ens[0]:.2f} | {ens[1]:.2f} | {ens[2]:.2f} |")
