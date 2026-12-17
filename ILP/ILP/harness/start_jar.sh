#!/usr/bin/env bash
set -euo pipefail
WORK=$(dirname "$(cd "$(dirname "$0")" && pwd)")
[ -f "$WORK/env.sh" ] || { echo "run ../setup.sh first"; exit 1; }
VARS=""
for v in SOLVERS WORKFLOWS SIZES MIGRATION THREADS FORMS DAGSTAR DAGSTAR_THREADS TL REPEAT JAVA_XMX; do
  [ -n "${!v:-}" ] && VARS="$VARS $v=${!v}"
done
CMD="source '$WORK/env.sh' && env $VARS python3 run_jar.py 2>&1 | grep --line-buffered -v -E 'JAVA_TOOL_OPTIONS|_JAVA_OPTIONS' | tee -a run_jar.log; python3 report_jar.py >> run_jar.log 2>&1; echo FINISHED | tee -a run_jar.log; sleep 2"
if command -v tmux >/dev/null; then
  tmux has-session -t jar 2>/dev/null && { echo "already running: tmux attach -t jar"; exit 1; }
  tmux new-session -d -s jar "bash -c \"$CMD\""
  echo "Started (tmux session 'jar'):$VARS"; echo "Watch: tmux attach -t jar   or   tail -f $WORK/harness/run_jar.log"
else
  nohup bash -c "$CMD" >/dev/null 2>&1 &
  echo "Started with nohup:$VARS"; echo "Watch: tail -f $WORK/harness/run_jar.log"
fi
