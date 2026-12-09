#!/usr/bin/env bash
# env/v2/verify_v2.sh -- Phase B2 step 3 (local plan BENCH_PLAN_v1_vs_v2_nosym.md section 11.2): verify tenpy v2 @ pin + lasyten Release, tiny DMRG smoke. Writes env/reports/ENVCHK-v2-<UTC>-<hex>.json.
#   bash env/v2/verify_v2.sh [--no-tests]
# The python of tenpyv2bench is used with PYTHONPATH=<lasyten site>:<tenpy-v2 clone> (see env/README.md). lasyten config: benchmarks/B2/lasytenconfig.yaml
# (a copy is written to env/v2/lasytenconfig.yaml; the harness will use benchmarks/B2/lasytenconfig.yaml with identical content).
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../b2_common.sh" || exit 1
trap bench_cleanup_tmp EXIT
bench_check_paths || exit 1
PY="$BENCH_ENV_PREFIX/bin/python"
TENPY="$BENCH_WORK/campaign/tenpy-v2-${B2_V2_SHA:0:12}"; SITE="$BENCH_WORK/campaign/lasyten-${B2_LASYTEN_SHA:0:12}/site"
REP="$B2_REPO/env/reports"; mkdir -p "$REP"
U="$(b2_stamp)"; HEXID="$(head -c 3 /dev/urandom | od -An -tx1 | tr -d ' \n')"
LOG="$BENCH_WORK/logs/verify-v2-$U.log"; exec > >(tee -a "$LOG") 2>&1
b2_say "verify_v2.sh start; log=$LOG"
bench_home_audit_start
GUARD="$BENCH_WORK/guard-b2.txt"; b2_guard "verify start" "$GUARD" || b2_die "guard"
STAMP="$BENCH_WORK/tmp/v2bench-stamp-verify-$U"; : > "$STAMP"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_DYNAMIC=FALSE NUMBA_NUM_THREADS=1 TENPY_OPTIMIZE=1 PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
export LASYTEN_CONFIG_FILE="$HERE/lasytenconfig.yaml" LASYTEN_SU_N_DATA_PATH="$TMPDIR/no-su-n-data"
export PYTHONPATH="$SITE:$TENPY"
unset LD_PRELOAD MKL_THREADING_LAYER MKL_CBWR KMP_AFFINITY PYTHONHOME
cd "$TMPDIR" || exit 1
b2_say "step: verify_b2_env.py --code v2 (PYTHONPATH=$PYTHONPATH)"
"$PY" "$HERE/../verify_b2_env.py" --code v2 --tenpy-src "$TENPY" --lasyten-site "$SITE" --out "$REP/ENVCHK-v2-$U-$HEXID.json"; rc_v=$?
[ "$rc_v" -eq 0 ] || b2_die "verification failed (see $REP/ENVCHK-v2-$U-$HEXID.json)"
b2_v2bench_newer "$STAMP" || b2_die "tenpyv2bench prefix changed"
[ -z "$(git -C "$TENPY" status --porcelain)" ] || b2_die "tenpy v2 clone dirty: $(git -C "$TENPY" status --porcelain | head -3)"
b2_guard "verify end" "$GUARD" || b2_die "guard changed"
bench_home_audit_check || b2_die "home audit"
b2_say "verify_v2.sh done OK (report ENVCHK-v2-$U-$HEXID.json)"
