#!/usr/bin/env bash
# Run the full factorial sweep: 3 standards x 10 N x 10 L x 5 seeds = 1,500 runs.
# Usage: NS3_DIR=/path/to/ns-3.46 JOBS=8 ./scripts/run_sweep.sh [outdir]
# Each run writes data/raw/<standard>_N<n>_L<l>_S<s>.csv (14 rows).
# Already-finished runs are skipped, so the sweep can be resumed.
set -euo pipefail
NS3_DIR=${NS3_DIR:?set NS3_DIR to your ns-3.46 directory}
JOBS=${JOBS:-$(nproc)}
OUT=${1:-data/raw}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
BIN=$(ls "$NS3_DIR"/build/scratch/ns3.46-mac-kpi-sim-* 2>/dev/null | head -1)
[ -x "$BIN" ] || { echo "Build first: copy ns3/mac-kpi-sim.cc to \$NS3_DIR/scratch and run ./ns3 build"; exit 1; }
export BIN OUT
# Seed level is the outer loop, so an interrupted sweep still holds complete replicates.
jobs_list() {
  for s in 1 2 3 4 5; do for std in ax ac n; do for n in 50 45 40 35 30 25 20 15 10 5; do
    for l in 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0; do
      echo "$std $n $l $s"; done; done; done; done
}
run_one() {
  set -- $1
  local pct; pct=$(python3 -c "print(round($3*100))")
  local f="$OUT/${1}_N${2}_L${pct}_S${4}.csv"
  [ -s "$f" ] && return 0
  rm -f "$f.tmp"   # the program appends, so drop any half-written file first
  "$BIN" --standard="$1" --nSta="$2" --load="$3" --seed="$4" --header=1 --out="$f.tmp" > /dev/null && mv "$f.tmp" "$f"
}
export -f run_one
jobs_list | xargs -P "$JOBS" -I{} bash -c 'run_one "{}"'
echo "done: $(ls "$OUT"/*.csv | wc -l) of 1500 runs"
