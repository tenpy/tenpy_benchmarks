#!/usr/bin/env bash
# env/v1/create_env_v1.sh -- Phase B1 step 1+2 (plan B2.v2 section 11.1): create env `tenpyv1bench` from env/v1/environment-v1.yml.
#   bash env/v1/create_env_v1.sh [--online]
# Offline first (all packages are in $CONDA_PKGS_DIRS = miniconda3/pkgs; `--copy`: no hard links shared with tenpyv2bench).
# --online: the same command without --offline (only if the offline solve failed; then record it in your build notes).
# Never uses --force: an existing prefix aborts the script. Writes the full log to $BENCH_WORK/logs/create-env-v1-<UTC>.log.
set -u
export BENCH_ENV_NAME=tenpyv1bench BENCH_WORK="${BENCH_WORK_V1:-${BENCH_ROOT:?set BENCH_ROOT}/tenpyv1bench_work}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../b2_common.sh" || exit 1
trap bench_cleanup_tmp EXIT
OFFLINE=(--offline); [ "${1:-}" = "--online" ] && OFFLINE=()
bench_check_paths || exit 1
mkdir -p "$BENCH_WORK"/{src,logs,tmp,cache,home-sandbox}
LOG="$BENCH_WORK/logs/create-env-v1-$(b2_stamp).log"
exec > >(tee -a "$LOG") 2>&1
b2_say "create_env_v1.sh start; host=$(hostname) prefix=$BENCH_ENV_PREFIX log=$LOG"
b2_say "micromamba: $(HOME="$BENCH_WORK/home-sandbox" "$BENCH_MAMBA" --version)  sha256 expected $BENCH_MAMBA_SHA256"
echo "$BENCH_MAMBA_SHA256  $BENCH_MAMBA" | sha256sum -c - || b2_die "micromamba sha256 mismatch"
[ -e "$BENCH_ENV_PREFIX" ] && b2_die "$BENCH_ENV_PREFIX already exists (never --force here)"
bench_home_audit_start
GUARD="$BENCH_WORK/guard-b1.txt"; b2_guard "B1 start" "$GUARD" || b2_die "guard"
STAMP="$BENCH_WORK/tmp/v2bench-stamp-$(b2_stamp)"; : > "$STAMP"
b2_say "environment-v1.yml sha256: $(sha256sum "$HERE/environment-v1.yml" | cut -d' ' -f1)"
T0=$(date +%s)
CMD=(bench_mamba create -y -p "$BENCH_ENV_PREFIX" --copy "${OFFLINE[@]}" -f "$HERE/environment-v1.yml")
b2_say "command: ${CMD[*]}   (bench_mamba adds: --override-channels -c conda-forge --strict-channel-priority; runs with --no-rc, HOME=$BENCH_WORK/home-sandbox)"
"${CMD[@]}"; rc=$?
b2_say "micromamba rc=$rc after $(( $(date +%s)-T0 )) s"
[ "$rc" -eq 0 ] || b2_die "env creation failed (rc=$rc)"
"$BENCH_ENV_PREFIX/bin/python" -c 'import sys, numpy, scipy; print("python", sys.version.split()[0], "numpy", numpy.__version__, "scipy", scipy.__version__)' || b2_die "python smoke failed"
b2_v2bench_newer "$STAMP" || b2_die "tenpyv2bench prefix changed"
b2_guard "B1 after env create" "$GUARD" || b2_die "guard changed"
bench_home_audit_check || b2_die "home audit"
b2_say "create_env_v1.sh done OK"
