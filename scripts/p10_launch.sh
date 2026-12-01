#!/bin/bash
# p10: start a job file in the background on the server. It keeps running after ssh closes or the laptop sleeps.
# Run from the laptop:
#   ssh -n rashmi_2521cs34@172.30.1.73 'bash /DATA/rashmi_2521cs34/GS_p10_<you>/scripts/p10_launch.sh /DATA/rashmi_2521cs34/GS_p10_<you> scripts/<name>.jobs <workers>'
# The queue (p6_queue.sh) caps CPU threads, picks the freest GPU, retries failed runs, and makes a job that
# names --teacher_path wait until that teacher file exists. When all jobs end it writes <name>.run.jobs.done.
WT=$1; JOBS=$2; NW=${3:-2}
cd "$WT" || { echo "no worktree $WT"; exit 1; }
mkdir -p results/logs results/experiments results/logits teachers
name=$(basename "$JOBS" .jobs)
if pgrep -f "p6_queue.sh $name.run.jobs" > /dev/null; then echo "already running: $name"; exit 1; fi
cp "$JOBS" "$name.run.jobs"
WT="$WT" setsid nohup bash scripts/p6_queue.sh "$name.run.jobs" "$NW" > "$name.out" 2>&1 < /dev/null &
sleep 1
echo "launched $name: $(wc -l < "$JOBS") jobs, $NW workers. Progress: ls $WT/results/experiments/ | grep -c ...; done marker: $WT/$name.run.jobs.done"
