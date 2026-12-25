#!/usr/bin/env bash
# Extended-range example runs, in which stations can lie below the -88 dBm sensitivity.
# AP in the corner of a square of side 100, 150 or 200 m; all other settings as in the main sweep.
# 3 standards x 3 sides x N {5,10,20} x L {0.2,0.5,0.8} x 5 seeds = 405 runs. Resumable.
# Usage: NS3_DIR=/path/to/ns-3.46 JOBS=4 ./scripts/run_extended_range.sh [outdir]
set -euo pipefail
NS3_DIR=${NS3_DIR:?set NS3_DIR to your ns-3.46 directory}
JOBS=${JOBS:-$(nproc)}
OUT=${1:-data/raw_extended}
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
BIN=$(ls "$NS3_DIR"/build/scratch/ns3.46-mac-kpi-sim-* 2>/dev/null | head -1)
[ -x "$BIN" ] || { echo "Build ns3/mac-kpi-sim.cc first (see README)"; exit 1; }
export BIN OUT
run_one() {
  set -- $1
  local f="$OUT/${1}_A${2}_N${3}_L${4}_S${5}.csv"
  [ -s "$f" ] && return 0
  rm -f "$f.tmp"
  "$BIN" --standard="$1" --area="$2" --apX=0 --apY=0 --nSta="$3" --load="$4" --seed="$5" --header=1 --out="$f.tmp" > /dev/null && mv "$f.tmp" "$f"
}
export -f run_one
for s in 1 2 3 4 5; do for std in ax ac n; do for a in 100 150 200; do for n in 20 10 5; do for l in 0.2 0.5 0.8; do
  echo "$std $a $n $l $s"; done; done; done; done; done | xargs -P "$JOBS" -I{} bash -c 'run_one "{}"'
echo "done: $(ls "$OUT"/*.csv | wc -l) of 405 runs"
