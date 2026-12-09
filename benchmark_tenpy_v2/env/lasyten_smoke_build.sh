#!/usr/bin/env bash
# env/lasyten_smoke_build.sh [--src <lasyten git dir>] [--ref <sha>] [--slurm-build | --in-slurm | --check-only] [--cmake-define K=V ...]
# Throwaway proof that the env can build lasyten (which links the same libtorch as `import torch`) in Release mode and run a tiny
# tenpy v2 DMRG with it. NOT the campaign build (GUIDE R8/R9 still apply when the owner pins v2_main) and not a pin.
#   default       : submit the build as a CPU-only gpu-partition job (no --gres, --qos=gpu, 8 cores, 2 h), then run the checks
#                   (import, ldd, build type, DMRG) on the login host.
#   --local-build : build on the login host instead (nice 19, 4 jobs, ~8 min).
#   --in-slurm    : build only (what the job runs).     --check-only : checks only (a build must exist).
# Everything lives in $BENCH_WORK/lasyten-smoke/{src,build,site}-<sha12>; the checkouts (BENCH_TENPY_V2_SRC, BENCH_LASYTEN_SRC) are only read:
# `git status --porcelain` of both is hashed before and after (guard file) and the script fails if it changed.
# Written 2026-12-01 UTC (run `condaenv`, task t4).
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=activate.sh
source "$HERE/activate.sh" || exit 1

SRC="${BENCH_LASYTEN_SRC:?set BENCH_LASYTEN_SRC to a local lasyten clone (or pass --src)}"
TENPY="${BENCH_TENPY_V2_SRC:?set BENCH_TENPY_V2_SRC to a local tenpy v2 clone}"
REF=""; PHASE=all; DEFINES=(); DEFARGS=""
# The env's linker (binutils 2.46) adds a GLIBC_ABI_GNU2_TLS version dependency to every output that uses TLS descriptors; that
# version exists only in glibc >= 2.42, so the module fails to import on the login host (glibc 2.39) although the sysroot is 2.39
# ("version `GLIBC_ABI_GNU2_TLS' not found", tested 2026-12-01 with builds on a gpu node and on the login host). Switch the tag off.
export LDFLAGS="${LDFLAGS:-} -Wl,--no-gnu2-tls-tag"
# conda-forge ships no lapacke.h for MKL (only mkl_lapacke.h); env/shims/lapacke.h forwards to it (see the comment there)
DEFINES=("-C" "cmake.define.LASYTEN_LAPACKE_INCLUDE_DIR=$HERE/shims")
# FindBLAS default picks libmkl_intel_lp64 + libmkl_intel_thread + libiomp5 directly; libmkl_intel_thread.so.3 then fails to load with
# "undefined symbol: __atomic_compare_exchange" (no NEEDED libatomic; tested 2026-12-01). BLA_VENDOR=Intel10_64_dyn links libmkl_rt only,
# the same entry point numpy/scipy/torch use in this env (R11: one MKL loading path).
DEFINES+=("-C" "cmake.define.BLA_VENDOR=Intel10_64_dyn")
while [ $# -gt 0 ]; do
    case "$1" in
        --src) SRC="${2:?}"; shift ;;
        --ref) REF="${2:?}"; shift ;;
        --in-slurm) PHASE=build ;;
        --slurm-build) PHASE=all ;;
        --local-build) PHASE=local ;;
        --check-only) PHASE=check ;;
        --cmake-define) DEFINES+=("-C" "cmake.define.${2:?}"); DEFARGS="$DEFARGS --cmake-define $2"; shift ;;
        *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
    shift
done
[ -n "$REF" ] || REF="$(git -C "$SRC" rev-parse HEAD)" || exit 1
SHA="$(git -C "$SRC" rev-parse "$REF")" || exit 1
S12="${SHA:0:12}"
ROOT="$BENCH_WORK/lasyten-smoke"
CLONE="$ROOT/src-$S12"; BUILD="$ROOT/build-$S12"; SITE="$ROOT/site-$S12"; GUARD="$ROOT/guard-$S12.txt"
PY="$BENCH_ENV_PREFIX/bin/python"
trap bench_cleanup_tmp EXIT   # also on Ctrl-C/kill: no stale $BENCH_WORK/tmp/<id> dirs
bench_check_paths || exit 1

guard_state() { { git -C "$TENPY" status --porcelain; echo ---; git -C "$SRC" status --porcelain; } | sha256sum | cut -c1-16; }
guard() {  # $1 = label; first call stores the hash, later calls compare
    local now; now="$(guard_state)"
    if [ ! -e "$GUARD" ]; then echo "$now" > "$GUARD"; echo "[guard] $1: checkouts' git status hash $now (stored)"; return 0; fi
    if [ "$(cat "$GUARD")" != "$now" ]; then echo "[guard] $1: CHECKOUT CHANGED (was $(cat "$GUARD"), now $now)" >&2; return 1; fi
    echo "[guard] $1: checkouts' git status unchanged ($now)"
}

phase_build() {
    echo "[$(bench_utc)] lasyten smoke build: sha=$SHA host=$(hostname) job=${SLURM_JOB_ID:-none}"
    guard "before build" || return 1
    echo "CXX=$CXX"; "$CXX" --version | head -1
    local cxxpath; cxxpath="$(command -v "$CXX")"
    case "$cxxpath" in "$BENCH_ENV_PREFIX"/*) echo "CXX resolves to $cxxpath" ;; *) echo "ERROR: CXX is not the conda g++ ($CXX -> $cxxpath)" >&2; return 1 ;; esac
    mkdir -p "$ROOT"
    if [ ! -d "$CLONE/.git" ]; then
        git clone -q --no-hardlinks "$SRC" "$CLONE" || return 1
    fi
    git -C "$CLONE" checkout -q "$SHA" || return 1
    git -C "$CLONE" submodule update --init --recursive 2>&1 | tail -4 || return 1
    git -C "$CLONE" submodule status | cut -c1-70
    rm -rf "$BUILD" "$SITE"
    local log="$BENCH_WORK/logs/lasyten-smoke-$(date -u +%Y%m%dT%H%M%SZ).log" t0; t0=$(date +%s)
    echo "build log: $log"
    export CMAKE_BUILD_PARALLEL_LEVEL="${SLURM_CPUS_PER_TASK:-4}"
    local nice=(); [ -z "${SLURM_JOB_ID:-}" ] && nice=(nice -n 19)
    ( cd "$CLONE" && "${nice[@]}" "$PY" -m pip install -v --no-build-isolation --no-deps --target "$SITE" \
        -C cmake.build-type=Release -C "build-dir=$BUILD" "${DEFINES[@]}" . ) > "$log" 2>&1
    local rc=$?
    echo "[$(bench_utc)] pip install rc=$rc after $(( $(date +%s)-t0 )) s"
    if [ "$rc" -ne 0 ]; then echo "--- tail of $log"; tail -25 "$log" | cut -c1-200; return 1; fi
    guard "after build" || return 1
    echo "BUILD OK: $SITE (sha $SHA, Release, $(( $(date +%s)-t0 )) s)"
}

DMRG_PY='
import json, os, sys, time
import numpy as np
import torch, lasyten as lasy
import tenpy
from tenpy.algorithms import dmrg
from tenpy.algorithms.exact_diag import ExactDiag
from tenpy.models.spins import SpinChain
from tenpy.networks import mps

def run(L, chi, S=1, conserve="Sz"):
    M = SpinChain(dict(L=L, S=S, Jx=1., Jy=1., Jz=1., bc_MPS="finite", conserve=conserve))
    psi = mps.MPS.from_product_state(M.lattice.mps_sites(), [S] * L, bc="finite", unit_cell_width=M.lattice.mps_unit_cell_width)
    pars = {"mixer": False, "max_sweeps": 30, "N_sweeps_check": 1, "max_E_err": 1e-10, "combine": False,
            "trunc_params": {"chi_max": chi, "svd_min": 1e-10}}
    t0 = time.time()
    E, psi = dmrg.TwoSiteDMRGEngine(psi, M, pars).run()
    return M, float(E), time.time() - t0

print("lasyten", lasy.__file__); print("tenpy", tenpy.__file__)
M6, E6, _ = run(6, 64)
ED = ExactDiag.from_model(M6); ED.build_full_H_from_mpo(); ED.full_diagonalization()
E_ed = float(np.min(ED.E))
print(f"L=6  S=1 Heisenberg: DMRG E = {E6:.10f}   ED E0 = {E_ed:.10f}   diff = {abs(E6 - E_ed):.2e}")
assert abs(E6 - E_ed) < 1e-7, "DMRG disagrees with exact diagonalization"
M, E, dt = run(10, 16)
print(f"L=10 S=1 Heisenberg (conserve=Sz, chi_max=16, mixer off, numpy block backend, 1 thread): E = {E:.10f}  E/L = {E/10:.8f}  ({dt:.1f} s)")
# optional: one tensor on the torch block backend (cpu)
bb = lasy.TorchBlockBackend.from_factory("cpu:0")
blk = bb.block_from_ndarray(np.arange(6.0).reshape(2, 3))
print("torch block backend (cpu) round trip:", type(bb.to_ndarray(blk)).__name__, bool((bb.to_numpy(blk) == np.arange(6.0).reshape(2, 3)).all()))
'

phase_check() {
    [ -d "$SITE/lasyten" ] || { echo "no build at $SITE (run without --check-only first)" >&2; return 1; }
    local so; so="$(ls "$SITE"/lasyten/_core*.so 2>/dev/null | head -1)"
    echo "[$(bench_utc)] checks on $(hostname)"
    PYTHONPATH="$SITE" "$PY" -c 'import torch, lasyten; print("import torch + lasyten OK:", lasyten.__file__, "torch", torch.__version__)' || return 1
    [ -n "$so" ] || { echo "no _core*.so in $SITE/lasyten" >&2; return 1; }
    echo "ldd $(basename "$so"):"; ldd "$so" | grep -E "torch|c10|mkl|lapack|not found" | sed 's/^/  /' | cut -c1-150
    if ldd "$so" | grep -q "not found"; then echo "ERROR: unresolved libraries" >&2; return 1; fi
    ldd "$so" | grep -E "libtorch" | grep -q "$BENCH_ENV_PREFIX/lib" || { echo "ERROR: libtorch not from $BENCH_ENV_PREFIX/lib" >&2; return 1; }
    local bt; bt="$(grep -h '^CMAKE_BUILD_TYPE' "$BUILD/CMakeCache.txt" | head -1)"
    echo "CMakeCache: $bt"; [ "$bt" = "CMAKE_BUILD_TYPE:STRING=Release" ] || { echo "ERROR: not a Release build" >&2; return 1; }
    echo ".so sha256: $(sha256sum "$so" | cut -c1-16)  size $(stat -c %s "$so")"
    echo "--- tiny tenpy v2 DMRG (tenpy from $TENPY, read only; PYTHONPYCACHEPREFIX=$PYTHONPYCACHEPREFIX)"
    ( cd "$TMPDIR" && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_DYNAMIC=FALSE \
        PYTHONPATH="$SITE:$TENPY" "$PY" -c "$DMRG_PY" ) 2>&1 | tail -15 | cut -c1-200
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "ERROR: DMRG check failed" >&2; return 1; }
    guard "after checks" || return 1
}

rc=0
case "$PHASE" in
    build) phase_build || rc=1 ;;
    check) phase_check || rc=1 ;;
    local)
        guard "start" || exit 1
        phase_build || rc=1
        [ "$rc" -eq 0 ] && { phase_check || rc=1; } ;;
    all)
        guard "start" || exit 1
        sbatch --wait ${BENCH_SLURM_ACCOUNT:+-A "$BENCH_SLURM_ACCOUNT"} -p "${BENCH_SLURM_PARTITION:-gpu}" --qos="${BENCH_SLURM_QOS:-gpu}" -J tpv2bench-lasyten-smoke -n 1 -c 8 --mem=32G -t 02:00:00 \
            --chdir="$BENCH_WORK" --output="$BENCH_WORK/logs/%x-%j.out" --export="NONE,BENCH_ENV_DIR=$BENCH_ENV_DIR" \
            --wrap="bash $BENCH_ENV_DIR/lasyten_smoke_build.sh --in-slurm --src $SRC --ref $SHA$DEFARGS" | tail -1
        jid="$(ls -t "$BENCH_WORK"/logs/tpv2bench-lasyten-smoke-*.out | head -1)"
        echo "slurm log: $jid"; tail -12 "$jid" | cut -c1-200
        grep -q '^BUILD OK' "$jid" || { echo "BUILD FAILED"; rc=1; }
        [ "$rc" -eq 0 ] && { phase_check || rc=1; } ;;
esac
bench_cleanup_tmp
exit $rc
