#!/usr/bin/env bash
# env/v1/verify_v1.sh -- Phase B1 steps 5+6 (plan B2.v2 section 11.1): compare numeric stacks, verify the v1 install, run the quiet test subset.
#   bash env/v1/verify_v1.sh [--no-tests]
# Writes: env/reports/ENVCHK-v1-<UTC>-<hex>.json (verify_b2_env.py), env/reports/ENVCMP-v1-v2-<UTC>.json (compare_envs.py),
#         the pytest output to $BENCH_WORK/logs/pytest-v1-<UTC>.log. Runs from $TMPDIR (outside the source tree, so the INSTALLED tenpy is tested).
set -u
export BENCH_ENV_NAME=tenpyv1bench BENCH_WORK="${BENCH_WORK_V1:-${BENCH_ROOT:?set BENCH_ROOT}/tenpyv1bench_work}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../b2_common.sh" || exit 1
trap bench_cleanup_tmp EXIT
bench_check_paths || exit 1
PY="$BENCH_ENV_PREFIX/bin/python"; SRC="$BENCH_WORK/src/tenpy-v1.1.1"
REP="$B2_REPO/env/reports"; mkdir -p "$REP"
U="$(b2_stamp)"; HEXID="$(head -c 3 /dev/urandom | od -An -tx1 | tr -d ' \n')"
LOG="$BENCH_WORK/logs/verify-v1-$U.log"; exec > >(tee -a "$LOG") 2>&1
b2_say "verify_v1.sh start; log=$LOG"
bench_home_audit_start
GUARD="$BENCH_WORK/guard-b1.txt"; b2_guard "verify start" "$GUARD" || b2_die "guard"
STAMP="$BENCH_WORK/tmp/v2bench-stamp-verify-$U"; : > "$STAMP"
# thread/BLAS environment of plan section 7 (the harness' run_one.sh sets the same for the real runs)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_DYNAMIC=FALSE NUMBA_NUM_THREADS=1 TENPY_OPTIMIZE=1 PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
unset LD_PRELOAD MKL_THREADING_LAYER MKL_CBWR KMP_AFFINITY PYTHONHOME PYTHONPATH
cd "$TMPDIR" || exit 1
b2_say "step: compare numeric stacks (v1 vs tenpyv2bench)"
"$PY" -I -B "$HERE/compare_envs.py" "$BENCH_ENV_PREFIX" "$B2_V2BENCH_PREFIX" --out "$REP/ENVCMP-v1-v2-$U.json"; rc_cmp=$?
[ "$rc_cmp" -eq 0 ] || b2_die "numeric stack differs between the envs (see $REP/ENVCMP-v1-v2-$U.json)"
b2_say "step: verify_b2_env.py --code v1"
"$PY" "$HERE/../verify_b2_env.py" --code v1 --out "$REP/ENVCHK-v1-$U-$HEXID.json"; rc_v=$?
[ "$rc_v" -eq 0 ] || b2_die "verification failed (see $REP/ENVCHK-v1-$U-$HEXID.json)"
if [ "${1:-}" != "--no-tests" ]; then
    b2_say "step: pytest (quiet) on the installed tenpy; tests from $SRC/tests; log $BENCH_WORK/logs/pytest-v1-$U.log"
    TL="$BENCH_WORK/logs/pytest-v1-$U.log"
    ( cd "$TMPDIR" && "$PY" -m pytest -q -p no:cacheprovider --rootdir="$TMPDIR" "$SRC"/tests/test_np_conserved.py "$SRC"/tests/test_krylov_based.py \
        "$SRC"/tests/test_truncation.py "$SRC"/tests/test_mps.py "$SRC"/tests/test_mpo.py "$SRC"/tests/test_dmrg.py ) > "$TL" 2>&1
    rc_t=$?; tail -5 "$TL"
    b2_say "pytest rc=$rc_t (0 = all passed)"
    [ "$rc_t" -eq 0 ] || b2_say "WARNING: pytest not clean (rc=$rc_t); record in your build notes"
fi
b2_v2bench_newer "$STAMP" || b2_die "tenpyv2bench prefix changed"
b2_guard "verify end" "$GUARD" || b2_die "guard changed"
[ -z "$(git -C "$SRC" status --porcelain)" ] || b2_die "source tree dirty after tests: $(git -C "$SRC" status --porcelain | head -3)"
bench_home_audit_check || b2_die "home audit"
b2_say "verify_v1.sh done OK (reports: ENVCMP-v1-v2-$U.json, ENVCHK-v1-$U-$HEXID.json)"
