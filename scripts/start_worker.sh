#!/bin/bash
# Start this machine's share of the campaign in a tmux session, with the right Python and PYTHONPATH.
#
#   scripts/start_worker.sh            dry run, then start the worker (tmux session "campaign_v3")
#   scripts/start_worker.sh --check    dry run only: what each GPU of this machine would do
#   scripts/start_worker.sh --status   progress of the units, as this machine sees them
#   scripts/start_worker.sh --stop     stop the worker (running units resume on the next start)
#
# From the central machine:  ssh MAQ 'eigo_v3/scripts/start_worker.sh'
# Environment: EIGO_PYTHON (default ~/miniconda3/envs/eigo_v2/bin/python), EIGO_SPEC, EIGO_PLAN,
# EIGO_WORKER_ARGS (e.g. "--retry-failed", "--host NAME").
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
PY=${EIGO_PYTHON:-$HOME/miniconda3/envs/eigo_v2/bin/python}
SPEC=${EIGO_SPEC:-configs/campaign/drawbench_v3.yaml}
PLAN=${EIGO_PLAN:-configs/campaign/plan_v3.yaml}
ARGS=${EIGO_WORKER_ARGS:-}
SESSION=campaign_v3
HOST=$(hostname -s)
export PYTHONPATH=$ROOT          # the env has eigo_v2 installed in editable mode

[ -x "$PY" ] || { echo "no Python at $PY (set EIGO_PYTHON)"; exit 1; }
[ -f "$SPEC" ] || { echo "no spec $SPEC"; exit 1; }

case "${1:-}" in
  --status)
    exec "$PY" scripts/campaign.py --spec "$SPEC" status ;;
  --stop)
    tmux has-session -t "$SESSION" 2>/dev/null || { echo "no worker running on $HOST"; exit 0; }
    tmux send-keys -t "$SESSION" C-c
    echo "stop sent to the worker on $HOST (units are terminated and resume on the next start)"
    exit 0 ;;
esac

[ -f "$PLAN" ] || { echo "no plan $PLAN: make one with 'campaign.py plan' and copy it here"; exit 1; }
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "a worker is already running on $HOST (tmux attach -t $SESSION)"; exit 1
fi
echo "== $HOST: what each GPU would do"
"$PY" scripts/campaign.py --spec "$SPEC" worker --plan "$PLAN" $ARGS --dry-run
[ "${1:-}" = "--check" ] && exit 0

tmux new-session -d -s "$SESSION" \
  "cd '$ROOT' && PYTHONPATH='$ROOT' '$PY' scripts/campaign.py --spec '$SPEC' worker --plan '$PLAN' $ARGS 2>&1 | tee -a 'campaign_$HOST.log'"
sleep 5
tmux has-session -t "$SESSION" 2>/dev/null || { echo "the worker exited at once: see campaign_$HOST.log"; tail -5 "campaign_$HOST.log" 2>/dev/null; exit 1; }
echo "worker started on $HOST (tmux attach -t $SESSION; log: $ROOT/campaign_$HOST.log)"
