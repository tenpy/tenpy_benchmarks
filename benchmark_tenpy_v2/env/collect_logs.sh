#!/usr/bin/env bash
# env/collect_logs.sh -- copy the full logs of Phases B1/B2 from the work dirs into the repo (builds/logs/) and print their sha256.
#   bash env/collect_logs.sh
# Copies: $W1/logs/{create-env-v1,build-v1,verify-v1,pytest-v1}-*.log, $W2/logs/{clone-tenpy-v2,lasyten-campaign-build,verify-v2}-*.log,
#         the lasyten build_info.json (builds/lasyten-build_info.json), the tenpy v1 build info (builds/tenpy-v1-build-info.json).
# Only files of this run (names above) are copied, never the older logs of the condaenv run. Does not delete anything.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(cd "$HERE/.." && pwd)"
W1="${BENCH_WORK_V1:-$BENCH_ROOT/tenpyv1bench_work}"; W2="${BENCH_WORK:-$BENCH_ROOT/tenpyv2bench_work}"
mkdir -p "$REPO/builds/logs"
for pat in "$W1/logs/create-env-v1-*.log" "$W1/logs/build-v1-*.log" "$W1/logs/verify-v1-*.log" "$W1/logs/pytest-v1-*.log" \
           "$W2/logs/clone-tenpy-v2-*.log" "$W2/logs/lasyten-campaign-build-*.log" "$W2/logs/verify-v2-*.log"; do
    for f in $pat; do [ -e "$f" ] && cp -p "$f" "$REPO/builds/logs/"; done
done
cp -p "${BENCH_ENV_V1:-$BENCH_CONDA_ROOT/envs/tenpyv1bench}/share/tenpy-v1-build-info.json" "$REPO/builds/" 2>/dev/null
cp -p "$W2/campaign/lasyten-022e8da3c213/site/build_info.json" "$REPO/builds/lasyten-build_info.json" 2>/dev/null
( cd "$REPO/builds" && sha256sum logs/* *.json | sed 's/^/  /' )
