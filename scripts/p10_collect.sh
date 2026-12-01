#!/bin/bash
# p10: run on YOUR LAPTOP (Git Bash) from the repo root, on your own branch, in the background:
#   nohup bash scripts/p10_collect.sh GS_p10_<you> <name> > p10_collect_<name>.log 2>&1 &
# It checks the server every 5 minutes. When <name>.run.jobs.done appears it copies the JSONs, logs and
# saved predictions of every run in scripts/<name>.jobs, writes results/experiments/<name>-summary.md
# (mean ± std per config + 5-seed ensembles), commits and pushes. The server has no GitHub login, so the
# push has to happen here. Keep the laptop on (or rerun the same command later; it is safe to repeat).
H=rashmi_2521cs34@172.30.1.73; WT=/DATA/rashmi_2521cs34/$1; NAME=$2
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=20"
until $SSH $H "test -f $WT/$NAME.run.jobs.done"; do echo "$(date +%H:%M) waiting for $NAME"; sleep 300; done
mkdir -p results/logits results/logs results/experiments
names=$(cut -d'|' -f1 "scripts/$NAME.jobs")
for n in $names; do
  scp -q -o BatchMode=yes "$H:$WT/results/experiments/$n.json" results/experiments/ || echo "MISSING result: $n"
  scp -q -o BatchMode=yes "$H:$WT/results/logs/$n.log" results/logs/ 2>/dev/null
  scp -q -o BatchMode=yes "$H:$WT/results/logits/$n.npz" results/logits/ 2>/dev/null
done
out=results/experiments/$NAME-summary.md
configs=$(for n in $names; do echo "${n%_seed*}"; done | sort -u)
{
  echo "# $NAME summary (collected $(date '+%Y-%m-%d %H:%M'))"; echo
  python -X utf8 scripts/p6_summary.py $(for n in $names; do [ -f results/experiments/$n.json ] && echo results/experiments/$n.json; done)
  echo; python -X utf8 scripts/p9_ensemble.py $configs 2>/dev/null
} > "$out"
cat "$out"
for n in $names; do git add "results/experiments/$n.json" "results/logs/$n.log" 2>/dev/null; git add "results/logits/$n.npz" 2>/dev/null; done
git add "$out"
git commit -q -m "$NAME: results and summary" && git push -q -u origin HEAD && echo "PUSHED $(git log --oneline -1)"
