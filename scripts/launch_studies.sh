#!/usr/bin/env bash
# Run studies one after the other, detached from the session (survives a disconnect),
# with the toys stored. Usage: scripts/launch_studies.sh [--workers N] NAME [NAME...]
# NAME = configs/study/NAME.yaml. For each study this writes results/NAME.log, runs
# `summarise`, and creates results/NAME.DONE (or results/NAME.FAILED). Nothing needs
# to be polled: check with `ls results/*.DONE results/*.FAILED` or `tail -n 2 results/NAME.log`.
set -u
workers=40
if [[ ${1:-} == --workers ]]; then workers=$2; shift 2; fi
root=$(cd "$(dirname "$0")/.." && pwd)
tool="$root/.venv/bin/d02hhhh-toys"
cd "$root"
chain=""
for name in "$@"; do
  chain+="rm -f results/$name.DONE results/$name.FAILED; "
  chain+="( $tool study configs/study/$name.yaml --out results/$name --workers $workers --store-toys > results/$name.log 2>&1 "
  chain+="&& $tool summarise results/$name >> results/$name.log 2>&1 "
  chain+="&& touch results/$name.DONE ) || touch results/$name.FAILED; "
done
setsid nohup bash -c "$chain" > /dev/null 2>&1 < /dev/null &
disown
echo "launched: $*  (workers $workers); markers: results/<name>.DONE / .FAILED"
