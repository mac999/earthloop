#!/usr/bin/env bash
# EarthLoop installation check (macOS / Linux): functional test suite + a short
# headless autonomous run per machine. Results in runs/check.log.
#   scripts/check.sh         quick suite
#   scripts/check.sh full    longer episodes
set -u
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
[ -x .venv/bin/python ] && PY=.venv/bin/python
MODE=--quick; [ "${1:-}" = "full" ] && MODE=""
mkdir -p runs
echo "[1/2] functional tests ($MODE) ..."
PYTHONPATH=. "$PY" tools/test_all.py $MODE > runs/check.log 2>&1; RC=$?
grep -E "passed|FAILED" runs/check.log
echo "[2/2] headless autonomous run per machine ..."
for M in excavator dozer roller; do
  echo "  $M"
  "$PY" -m earthloop.cli --machine "$M" autorun --seconds 60 >> runs/check.log 2>&1 || RC=1
done
if [ "$RC" = 0 ]; then echo "RESULT: PASS  (details in runs/check.log)"; else echo "RESULT: FAIL  (see runs/check.log)"; fi
exit $RC
