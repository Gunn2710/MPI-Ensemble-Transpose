#!/usr/bin/env bash
# Single-node experiment sweep, no scheduler (e.g. a CloudLab node). Linux + Open MPI.
#
#   scripts/run_node.sh [scaling|size|hybrid|all]      (default: all)
#
# Writes results/raw/<host>-<experiment>.csv, replacing any earlier file for
# that experiment. Environment overrides:
#   CORES  physical cores to use     (default: all physical cores on the node)
#   N      ensemble members          (default: 40)
#   S      state size for scaling and hybrid (default: 1e7)
#   SIZES  state sizes for the size sweep    (default: 1e4,1e5,1e6,1e7)
#   REPS   timed repetitions         (default: 10)
#
# Every rank is pinned to its own block of whole cores (--map-by slot:PE=t),
# and its OpenMP threads are pinned one per core inside that block.
set -euo pipefail
cd "$(dirname "$0")/.."

CORES=${CORES:-$(lscpu -p=core,socket | grep -v '^#' | sort -u | wc -l)}
N=${N:-40}
S=${S:-1e7}
SIZES=${SIZES:-1e4,1e5,1e6,1e7}
REPS=${REPS:-10}
HOST=$(hostname -s)
OUT=results/raw
mkdir -p "$OUT"
make -s build/bench

pow2_upto() { local i=1; while (( i <= $1 )); do echo "$i"; i=$((i * 2)); done; }

run() {  # run <ranks> <threads> <csv> <bench args...>
    local p=$1 t=$2 csv=$3
    shift 3
    echo "[$(date +%T)] ranks=$p threads=$t $*" >&2
    OMP_NUM_THREADS=$t OMP_PROC_BIND=close OMP_PLACES=cores \
        mpirun -np "$p" --map-by "slot:PE=$t" --bind-to core \
        build/bench --strategy A,B,C --reps "$REPS" --out "$csv" "$@"
}

scaling() {  # ranks 1..CORES, one thread each
    local csv=$OUT/$HOST-scaling.csv
    rm -f "$csv"
    for p in $(pow2_upto "$CORES"); do run "$p" 1 "$csv" --N "$N" --S "$S"; done
}

size() {  # all cores as ranks, sweep S
    local csv=$OUT/$HOST-size.csv
    rm -f "$csv"
    run "$CORES" 1 "$csv" --N "$N" --S "$SIZES"
}

hybrid() {  # fixed core count, trade ranks for threads
    local csv=$OUT/$HOST-hybrid.csv
    rm -f "$csv"
    for t in $(pow2_upto "$CORES"); do run $((CORES / t)) "$t" "$csv" --N "$N" --S "$S"; done
}

case "${1:-all}" in
    scaling) scaling ;;
    size) size ;;
    hybrid) hybrid ;;
    all) scaling; size; hybrid ;;
    *) echo "usage: $0 [scaling|size|hybrid|all]" >&2; exit 2 ;;
esac
echo "[$(date +%T)] done" >&2
