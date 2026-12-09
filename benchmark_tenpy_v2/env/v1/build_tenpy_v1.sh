#!/usr/bin/env bash
# env/v1/build_tenpy_v1.sh -- Phase B1 steps 3+4 (plan B2.v2 section 11.1): clone tenpy v1.1.1, build it with MKL, install into tenpyv1bench.
#   bash env/v1/build_tenpy_v1.sh
# Source: shallow clone (tag v1.1.1) of $B2_TENPY_SRC (GitHub tenpy/tenpy by default or a local clone, only READ). The clone lives in
# $BENCH_WORK/src/tenpy-v1.1.1 and is built in tree (build/, *.egg-info, *.c/*.cpp/*.so are git-ignored, so `git status` stays clean).
# Build flags: conda compilers of the v1 env (via env/activate.sh), LDFLAGS += -Wl,--no-gnu2-tls-tag (env/README.md), TENPY_OPTIMIZE=1, HAVE_MKL=1.
# Full build log: $BENCH_WORK/logs/build-v1-<UTC>.log (copied into the repo by env/collect_logs.sh; the copies are not published). Exit != 0 on any failed check.
set -u
export BENCH_ENV_NAME=tenpyv1bench BENCH_WORK="${BENCH_WORK_V1:-${BENCH_ROOT:?set BENCH_ROOT}/tenpyv1bench_work}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../activate.sh" || exit 1          # PATH, CONDA_PREFIX, conda compiler variables of the v1 env (needs BENCH_ENV_NAME/BENCH_WORK, set above)
source "$HERE/../b2_common.sh" || exit 1         # after activate.sh: activate.sh re-sources config.sh, which would undo the audit wrapper of b2_common.sh
trap bench_cleanup_tmp EXIT
bench_check_paths || exit 1
PY="$BENCH_ENV_PREFIX/bin/python"
SRC="$BENCH_WORK/src/tenpy-v1.1.1"
LOG="$BENCH_WORK/logs/build-v1-$(b2_stamp).log"
exec > >(tee -a "$LOG") 2>&1
b2_say "build_tenpy_v1.sh start; host=$(hostname) log=$LOG"
bench_home_audit_start
GUARD="$BENCH_WORK/guard-b1.txt"; b2_guard "build start" "$GUARD" || b2_die "guard"
STAMP="$BENCH_WORK/tmp/v2bench-stamp-build-$(b2_stamp)"; : > "$STAMP"

# ---- source (read-only clone of the pinned tag)
if [ ! -d "$SRC/.git" ]; then
    mkdir -p "$BENCH_WORK/src"
    CMD="git clone --depth 1 --branch $B2_V1_TAG $B2_TENPY_URL $SRC"; b2_say "command: $CMD"; $CMD 2>&1 | tail -3
fi
HEAD="$(git -C "$SRC" rev-parse HEAD)"
[ "$HEAD" = "$B2_V1_SHA" ] || b2_die "HEAD $HEAD != pin $B2_V1_SHA"
[ -z "$(git -C "$SRC" status --porcelain)" ] || b2_die "source tree not clean: $(git -C "$SRC" status --porcelain | head -3)"
b2_say "source: tag $B2_V1_TAG HEAD=$HEAD tree clean"

# ---- flags
b2_build_flags
export TENPY_OPTIMIZE=1 HAVE_MKL=1
unset MKL_DIR MKLROOT MKL_HOME            # setup.py then takes CONDA_PREFIX/{include,lib} (mkl-devel in the v1 env)
# the conda activation scripts must have set the compiler and its flags (attempt 1 of B1 had none: deviation D2 of the env build)
for v in CC CXX CFLAGS CXXFLAGS LDFLAGS; do [ -n "${!v:-}" ] || b2_die "$v is not set after env/activate.sh (gcc_linux-64/gxx_linux-64 activation missing)"; done
case "$CFLAGS" in *-march=nocona*) ;; *) b2_die "CFLAGS has no -march=nocona (conda flags missing): $CFLAGS" ;; esac
export CC CXX CFLAGS CXXFLAGS CPPFLAGS LDFLAGS
b2_say "build environment:"
for v in CONDA_PREFIX CC CXX CFLAGS CXXFLAGS CPPFLAGS LDFLAGS TENPY_OPTIMIZE HAVE_MKL PYTHONNOUSERSITE TMPDIR PIP_CACHE_DIR; do echo "  $v=${!v-<unset>}"; done
"$CXX" --version | head -1; "$CC" --version | head -1
"$PY" -c 'import Cython, numpy, scipy, setuptools, sys; print("python", sys.version.split()[0], "| Cython", Cython.__version__, "| numpy", numpy.__version__, "| scipy", scipy.__version__, "| setuptools", setuptools.__version__)'
ls -l "$BENCH_ENV_PREFIX/lib/libiomp5.so" "$BENCH_ENV_PREFIX/lib/libmkl_rt.so" "$BENCH_ENV_PREFIX/include/mkl.h" || b2_die "iomp5/mkl_rt/mkl.h missing in the v1 env"

# ---- build + install
T0=$(date +%s)
CMD=(nice -n 19 "$PY" -m pip install -v --no-deps --no-build-isolation --no-index --no-cache-dir .)
b2_say "command (cwd $SRC): ${CMD[*]}"
( cd "$SRC" && "${CMD[@]}" ); rc=$?
b2_say "pip install rc=$rc after $(( $(date +%s)-T0 )) s"
[ "$rc" -eq 0 ] || b2_die "build failed (see $LOG)"
grep -E "compile with HAVE_MKL|MKL interface layer" "$LOG" | head -3

# ---- post checks
[ -z "$(git -C "$SRC" status --porcelain)" ] || b2_die "source tree dirty after build: $(git -C "$SRC" status --porcelain | head -3)"
SO="$(ls "$BENCH_ENV_PREFIX"/lib/python3*/site-packages/tenpy/linalg/_npc_helper*.so 2>/dev/null | head -1)"
[ -n "$SO" ] || b2_die "no _npc_helper*.so installed (Cython part not built)"
b2_say "ldd $(basename "$SO"):"; ldd "$SO" | sed 's/^/  /' | cut -c1-170
ldd "$SO" | grep -q "not found" && b2_die "unresolved libraries"
ldd "$SO" | grep -E "libmkl_rt|libiomp5|libomp" | grep -qv "$BENCH_ENV_PREFIX" && b2_die "mkl/omp resolved outside $BENCH_ENV_PREFIX"
ldd "$SO" | grep -q "libmkl_rt" || b2_die "_npc_helper not linked to libmkl_rt"
OUT="$BENCH_ENV_PREFIX/share/tenpy-v1-build-info.json"
UTC="$(b2_utc)" HEAD="$HEAD" SO="$SO" LOGF="$LOG" "$PY" -I -B - "$OUT" <<'PYEOF'
import hashlib, json, os, sys
e = os.environ
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
info = {"what": "tenpy v1 build info (written by env/v1/build_tenpy_v1.sh; installed tenpy has no git, so its SHA is recorded here)",
        "built_utc": e["UTC"], "tag": e["B2_V1_TAG"], "git_sha": e["HEAD"], "source_dir": e["BENCH_WORK"] + "/src/tenpy-v1.1.1",
        "source_remote": e["B2_TENPY_URL"] + " (read-only clone, --depth 1 --branch " + e["B2_V1_TAG"] + ")",
        "TENPY_OPTIMIZE": e["TENPY_OPTIMIZE"], "HAVE_MKL": e["HAVE_MKL"],
        "CC": e.get("CC"), "CXX": e.get("CXX"), "CFLAGS": e.get("CFLAGS"), "CXXFLAGS": e.get("CXXFLAGS"), "LDFLAGS": e.get("LDFLAGS"),
        "npc_helper_so": e["SO"], "npc_helper_so_sha256": sha(e["SO"]), "build_log": os.path.basename(e["LOGF"]), "build_log_sha256": sha(e["LOGF"])}
json.dump(info, open(sys.argv[1], "w"), indent=2)
print(json.dumps(info, indent=2))
PYEOF
b2_v2bench_newer "$STAMP" || b2_die "tenpyv2bench prefix changed"
b2_guard "build end" "$GUARD" || b2_die "guard changed"
bench_home_audit_check || b2_die "home audit"
b2_say "build_tenpy_v1.sh done OK"
