#!/usr/bin/env bash
# env/verify_login.sh -- verify the benchmark env on the login host (no GPU: cuda unavailable is expected, `skip`).
# Not for use inside a slurm job (use env/slurm/submit_verify_gpu.sh for the GPU node). BENCH_ENV_PREFIX may be overridden
# (negative control: BENCH_ENV_PREFIX=<some env that is not the benchmark env>). Extra arguments go to verify_env.py (e.g. --report-dir).
set -u
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"
[ -z "${SLURM_JOB_ID:-}" ] || { echo "verify_login.sh must not run inside a slurm job" >&2; exit 2; }
bench_check_paths || exit 1
trap bench_cleanup_tmp EXIT   # also on Ctrl-C/kill: no stale $BENCH_WORK/tmp/<id> dirs
[ -x "$BENCH_ENV_PREFIX/bin/python" ] || { echo "no python in $BENCH_ENV_PREFIX" >&2; exit 2; }
bench_home_audit_start
"$BENCH_ENV_PREFIX/bin/python" "$BENCH_ENV_DIR/verify_env.py" --report-dir "$BENCH_WORK/reports" "$@"
rc=$?
bench_home_audit_check || rc=1
bench_cleanup_tmp
exit $rc
