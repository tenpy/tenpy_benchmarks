#!/usr/bin/env bash
# env/lasyten_campaign_build.sh -- Phase B2 steps 2+3 (plan B2.v2 section 11.2, GUIDE R8/R9): Release build of lasyten at the pin.
#   bash env/lasyten_campaign_build.sh [--check-only]
# A copy of env/lasyten_smoke_build.sh (same three build settings from env/README.md) that (a) builds the PINNED sha
# 022e8da3c213bf541683447450a4e944fb69dde4 in $BENCH_WORK/campaign/lasyten-022e8da3c213/{src,build,site} with `pip install --target`
# (the env tenpyv2bench is NOT modified), (b) writes site/build_info.json (R9), (c) checks import/ldd/Release. Local build, nice 19.
# Sources are cloned from $B2_LASYTEN_SRC (GitHub tenpy/lasyten by default, or a local read-only clone); submodules come from github (https).
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/activate.sh" || exit 1                 # tenpyv2bench PATH + conda compiler variables (CC/CXX/CFLAGS/...)
source "$HERE/b2_common.sh" || exit 1                # after activate.sh: activate.sh re-sources config.sh, which would undo the audit wrapper of b2_common.sh
trap bench_cleanup_tmp EXIT
bench_check_paths || exit 1
CHECK_ONLY=0; [ "${1:-}" = "--check-only" ] && CHECK_ONLY=1
S12="${B2_LASYTEN_SHA:0:12}"
ROOT="$BENCH_WORK/campaign/lasyten-$S12"; SRC="$ROOT/src"; BUILD="$ROOT/build"; SITE="$ROOT/site"
PY="$BENCH_ENV_PREFIX/bin/python"; ENV_ID="ENV-20261201-1"
LOG="$BENCH_WORK/logs/lasyten-campaign-build-$(b2_stamp).log"; mkdir -p "$ROOT"
exec > >(tee -a "$LOG") 2>&1
b2_say "lasyten_campaign_build.sh start; host=$(hostname) root=$ROOT log=$LOG check_only=$CHECK_ONLY"
bench_home_audit_start
GUARD="$BENCH_WORK/guard-b2.txt"; b2_guard "lasyten start" "$GUARD" || b2_die "guard"
STAMP="$BENCH_WORK/tmp/v2bench-stamp-lasyten-$(b2_stamp)"; : > "$STAMP"

if [ "$CHECK_ONLY" -eq 0 ]; then
    # the three build settings of env/README.md ("Building lasyten in this env needs three build settings")
    b2_build_flags                                                              # 1. LDFLAGS += -Wl,--no-gnu2-tls-tag
    DEFINES=(-C "cmake.define.LASYTEN_LAPACKE_INCLUDE_DIR=$HERE/shims"           # 2. lapacke.h shim (forwards to mkl_lapacke.h)
             -C "cmake.define.BLA_VENDOR=Intel10_64_dyn")                       # 3. link libmkl_rt like numpy/scipy/torch
    b2_say "CXX=$CXX -> $(command -v "$CXX")"; "$CXX" --version | head -1
    case "$(command -v "$CXX")" in "$BENCH_ENV_PREFIX"/*) ;; *) b2_die "CXX is not the conda g++" ;; esac
    if [ ! -d "$SRC/.git" ]; then
        CMD="git clone --no-hardlinks $B2_LASYTEN_URL $SRC"; b2_say "command: $CMD"; $CMD 2>&1 | tail -2 || b2_die "clone failed"
    fi
    if ! git -C "$SRC" cat-file -e "${B2_LASYTEN_SHA}^{commit}" 2>/dev/null; then   # pin only reachable via remote-tracking refs of the source repo
        CMD="git -C $SRC fetch $B2_LASYTEN_URL +refs/remotes/origin/*:refs/src-origin/*"; b2_say "pin not in cloned heads; command: $CMD"; $CMD 2>&1 | tail -2
    fi
    git -C "$SRC" cat-file -e "${B2_LASYTEN_SHA}^{commit}" || b2_die "lasyten pin not in clone"
    git -C "$SRC" checkout -q --detach "$B2_LASYTEN_SHA" || b2_die "checkout failed"
    b2_say "command: git -C $SRC submodule update --init --recursive"
    git -C "$SRC" submodule update --init --recursive 2>&1 | tail -4 || b2_die "submodule update failed"
    [ "$(git -C "$SRC" rev-parse HEAD)" = "$B2_LASYTEN_SHA" ] || b2_die "HEAD != pin"
    [ -z "$(git -C "$SRC" status --porcelain)" ] || b2_die "src not clean: $(git -C "$SRC" status --porcelain | head -3)"
    git -C "$SRC" submodule status --recursive
    rm -rf "$BUILD" "$SITE"
    T0=$(date +%s)
    export CMAKE_BUILD_PARALLEL_LEVEL=4
    CMD=(nice -n 19 "$PY" -m pip install -v --no-build-isolation --no-deps --no-index --no-cache-dir --target "$SITE"
         -C cmake.build-type=Release -C "build-dir=$BUILD" "${DEFINES[@]}" .)
    b2_say "build environment:"; for v in CONDA_PREFIX CC CXX CFLAGS CXXFLAGS CPPFLAGS LDFLAGS CMAKE_BUILD_PARALLEL_LEVEL PIP_CACHE_DIR TMPDIR; do echo "  $v=${!v-<unset>}"; done
    b2_say "command (cwd $SRC): ${CMD[*]}"
    ( cd "$SRC" && "${CMD[@]}" ); rc=$?
    b2_say "pip install rc=$rc after $(( $(date +%s)-T0 )) s"
    [ "$rc" -eq 0 ] || b2_die "lasyten build failed (see $LOG)"
    [ -z "$(git -C "$SRC" status --porcelain)" ] || b2_die "src dirty after build: $(git -C "$SRC" status --porcelain | head -3)"
fi

# ---- checks + build_info.json (R9)
SO="$(ls "$SITE"/lasyten/_core*.so 2>/dev/null | head -1)"
[ -n "$SO" ] || b2_die "no _core*.so in $SITE/lasyten"
PYTHONPATH="$SITE" "$PY" -I -B -c 'import sys; sys.path.insert(0, sys.argv[1]); import torch, lasyten; print("import torch + lasyten OK:", lasyten.__file__, "torch", torch.__version__)' "$SITE" || b2_die "import failed"
b2_say "ldd $(basename "$SO"):"; ldd "$SO" | grep -E "torch|c10|mkl|lapack|omp|not found" | sed 's/^/  /' | cut -c1-170
ldd "$SO" | grep -q "not found" && b2_die "unresolved libraries"
ldd "$SO" | grep -E "libtorch|libmkl_rt" | grep -qv "$BENCH_ENV_PREFIX/lib" && b2_die "libtorch/mkl not from $BENCH_ENV_PREFIX/lib"
grep -h '^CMAKE_BUILD_TYPE\|^CMAKE_CXX_FLAGS\|^CMAKE_CXX_COMPILER:\|^BLA_VENDOR\|^LASYTEN_LAPACKE_INCLUDE_DIR' "$BUILD/CMakeCache.txt"
grep -q '^CMAKE_BUILD_TYPE:STRING=Release' "$BUILD/CMakeCache.txt" || b2_die "not a Release build"
if [ "$CHECK_ONLY" -eq 1 ] && [ -e "$SITE/build_info.json" ]; then b2_say "build_info.json exists, kept (written $(date -u -r "$SITE/build_info.json" +%FT%TZ))"; else
UTC="$(b2_utc)" SRC="$SRC" BUILD="$BUILD" SITE="$SITE" SO="$SO" ENV_ID="$ENV_ID" LOGF="$LOG" HOST="$(hostname)" \
  "$PY" -I -B - "$SITE/build_info.json" <<'PYEOF'
import hashlib, json, os, re, subprocess, sys
e = os.environ
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def git(*a): return subprocess.run(["git", "-C", e["SRC"], *a], capture_output=True, text=True).stdout.strip()
cache = dict(re.findall(r"^([A-Za-z_0-9]+):[A-Z]+=(.*)$", open(e["BUILD"] + "/CMakeCache.txt").read(), re.M))
subs = {l.split()[1]: l.split()[0].lstrip("+-U ") for l in git("submodule", "status", "--recursive").splitlines()}
cxx = subprocess.run([e["CXX"], "--version"], capture_output=True, text=True).stdout.splitlines()[0]
cmake = subprocess.run(["cmake", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
info = {"what": "lasyten campaign build info (env/lasyten_campaign_build.sh, plan B2.v2 / GUIDE R9)", "built_utc": e["UTC"], "host": e["HOST"],
        "lasyten_sha": git("rev-parse", "HEAD"), "lasyten_describe": git("describe", "--tags", "--always"), "src_tree_clean": git("status", "--porcelain") == "",
        "SUN_symbols_sha": subs.get("external/SUN_symbols"), "hdf5_io_sha": subs.get("external/hdf5_io"), "submodules": subs,
        "CMAKE_BUILD_TYPE": cache.get("CMAKE_BUILD_TYPE"), "CMAKE_CXX_FLAGS": cache.get("CMAKE_CXX_FLAGS"),
        "CMAKE_CXX_FLAGS_RELEASE": cache.get("CMAKE_CXX_FLAGS_RELEASE"), "CMAKE_CXX_COMPILER": cache.get("CMAKE_CXX_COMPILER"),
        "BLA_VENDOR": cache.get("BLA_VENDOR"), "LASYTEN_LAPACKE_INCLUDE_DIR": cache.get("LASYTEN_LAPACKE_INCLUDE_DIR"),
        "CXX_version": cxx, "cmake_version": cmake, "env_vars": {k: e.get(k) for k in ["CC", "CXX", "CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS"]},
        "so_path": e["SO"], "so_sha256": sha(e["SO"]), "so_size": os.path.getsize(e["SO"]), "env_id": e["ENV_ID"], "env_prefix": e["BENCH_ENV_PREFIX"],
        "pip_command": "pip install -v --no-build-isolation --no-deps --no-index --no-cache-dir --target <site> -C cmake.build-type=Release -C build-dir=<build> "
                       "-C cmake.define.LASYTEN_LAPACKE_INCLUDE_DIR=<repo>/env/shims -C cmake.define.BLA_VENDOR=Intel10_64_dyn .",
        "build_log": os.path.basename(e["LOGF"])}
json.dump(info, open(sys.argv[1], "w"), indent=2)
print(json.dumps(info, indent=2))
PYEOF
fi
b2_v2bench_newer "$STAMP" || b2_die "tenpyv2bench prefix changed"
b2_guard "lasyten end" "$GUARD" || b2_die "guard changed"
bench_home_audit_check || b2_die "home audit"
b2_say "lasyten_campaign_build.sh done OK"
