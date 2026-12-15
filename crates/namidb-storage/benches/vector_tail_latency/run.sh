#!/usr/bin/env bash
# Vector query latency against the flat (exactly scanned) tail of a vector index (3.8, review rW45-2).
#
# Every query scans an index's flat delta tail exactly, from the resident codes and decoded rows while they fit
# NAMIDB_VECTOR_CODE_CACHE_BYTES / NAMIDB_VECTOR_DELTA_EXACT_CACHE_BYTES and from pages past them. This script measures
# what that costs through a release namidb-server on a local file store:
#
#   run.sh static  <dim> <base rows> "<tail sizes>"   load a base and let it build, then hold rebuilds off and grow the
#                                                     tail to each size in turn, timing 100 k=10 queries at each
#   run.sh sustain <dim> <base rows> <rows/s> <secs>  load a base and let it build, then write <rows/s> for <secs> with
#                                                     the default rebuild rules while one connection times k=10 queries
#
# Environment: BIN (server binary, release build with --features vector-index,text-index; required), PORT (18080),
# ENGINE_CPUS / CLIENT_CPUS (taskset lists, default unpinned), PY (python3 with numpy), OUT (results dir, ./results),
# TAIL_BENCH_DATA (optional vectors.npy + queries.npy, see tail_latency.py), and any NAMIDB_* settings to test,
# passed as extra VAR=value arguments after the mode's own. Results are JSON lines in $OUT/static.jsonl or
# $OUT/sustain.jsonl (sustain also writes every query's start time and latency next to it).
#
# Reading the numbers: a sustain run's samples come from a closed loop, so slow periods give fewer samples; weight
# each query by its own duration for the latency a query arriving at a random moment meets. Compare two builds on
# the same cores, ideally at the same time on disjoint cores. Measured for 3.8.0 at a 200,000 x 768 base (engine on
# 8 cores): static k=10 p50 2.3 ms with no tail, 23 ms at 32,768 tail rows, 31 ms at 43,000, 301 ms at 65,536 (past
# the default row cache), 749 ms at 131,072.
set -u
MODE=$1; shift
DIR=$(cd "$(dirname "$0")" && pwd)
: "${BIN:?set BIN to a namidb-server release binary}"
PORT=${PORT:-18080}; PY=${PY:-python3}; OUT=${OUT:-$PWD/results}; mkdir -p "$OUT"
pin() { if [ -n "${1:-}" ]; then echo "taskset -c $1"; fi; }
ENG=$(pin "${ENGINE_CPUS:-}"); CLI=$(pin "${CLIENT_CPUS:-}")
D=$(mktemp -d); LOG=$OUT/engine-$MODE-$$.log; PID=
serve() {
  env -i PATH=/usr/bin:/bin HOME="$D" RUST_LOG=info NAMIDB_NO_AUTH=1 NAMIDB_AUTO_INDEX=0 NAMIDB_COMPACTION_INTERVAL=30s \
    NAMIDB_SPOOL_DIR="$D/spool" NAMIDB_INDEX_BUILD_SPOOL_DIR="$D/spool" NAMIDB_BOLT_LISTEN=127.0.0.1:$((PORT + 1)) "$@" \
    $ENG "$BIN" --store "file://$D/store?ns=bench" --listen 127.0.0.1:$PORT >> "$LOG" 2>&1 < /dev/null &
  PID=$!
  for _ in $(seq 1 600); do curl -sf -o /dev/null http://127.0.0.1:$PORT/v0/livez && return 0; sleep 0.3; done
  echo "server not live; see $LOG"; return 1
}
stop() { [ -n "$PID" ] && kill $PID 2>/dev/null; for _ in $(seq 1 300); do kill -0 $PID 2>/dev/null || break; sleep 0.2; done; PID=; }
trap 'stop; rm -rf "$D"' EXIT
mkdir -p "$D/store" "$D/spool"
T="$CLI $PY -I $DIR/tail_latency.py"
case $MODE in
  static)
    DIM=$1 BASE=$2 TAILS=$3; shift 3
    serve "$@" || exit 1
    $T setup $PORT $DIM && $T load $PORT $DIM 0 $BASE && $PY -I $DIR/tail_latency.py waitbase "$LOG" $BASE 600
    sleep 30; $T query $PORT $DIM 100 static-$DIM-tail0 "$OUT/static.jsonl"; stop
    serve NAMIDB_SEARCH_LSM_VECTOR_BASE_MAX_DELTA_ROWS=100000000 NAMIDB_SEARCH_LSM_VECTOR_BASE_GROWTH_PERCENT=100000 \
      NAMIDB_SEARCH_LSM_VECTOR_BASE_DELTA_ROWS=100000000 "$@" || exit 1
    cur=$BASE
    for t in $TAILS; do
      $T load $PORT $DIM $cur $((BASE + t)); cur=$((BASE + t)); sleep 35
      $T query $PORT $DIM 100 static-$DIM-tail$t "$OUT/static.jsonl"
    done ;;
  sustain)
    DIM=$1 BASE=$2 RATE=$3 SECS=$4; shift 4
    serve "$@" || exit 1
    $T setup $PORT $DIM && $T load $PORT $DIM 0 $BASE && $PY -I $DIR/tail_latency.py waitbase "$LOG" $BASE 600
    sleep 20; $T sustain $PORT $DIM $RATE $SECS sustain-$DIM-$RATE "$OUT/sustain.jsonl" "$LOG" ;;
  *) sed -n 2,20p "$0"; exit 2 ;;
esac
