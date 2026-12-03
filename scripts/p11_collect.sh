#!/bin/bash
# pull finished p11 JSONs from the server and report progress
cd "$(dirname "$0")/.."
ssh -n rashmi_2521cs34@172.30.1.73 'cd /DATA/rashmi_2521cs34/GS_p11/results/experiments && tar cf - p11_*.json 2>/dev/null' | tar xf - -C results/experiments
echo "json: $(ls results/experiments/p11_*.json | wc -l)"
ssh -n rashmi_2521cs34@172.30.1.73 'cd /DATA/rashmi_2521cs34/GS_p11; grep -h retry p11_all.out | tail -3; wc -l < p11_all.run.jobs; ls p11_all.run.jobs.done 2>/dev/null'
