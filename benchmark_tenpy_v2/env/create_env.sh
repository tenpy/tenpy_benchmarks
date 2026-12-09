#!/usr/bin/env bash
# env/create_env.sh [--from-lock <lockfile> | --solve] [--force]
# Create the benchmark env $BENCH_ENV_PREFIX (default .../miniconda3/envs/tenpyv2bench) with the pinned micromamba.
#   --solve       solve from env/environment.yml, then write env/locks/<ENV-ID>.linux-64.explicit.txt and <ENV-ID>.meta.json
#                 (default when env/locks/ holds no lock)
#   --from-lock   create from an explicit lock (no solve); only a meta json is written (default when a lock exists: newest by name)
#   --force       an existing prefix is renamed to <prefix>.old-<UTC> first (never rm -rf)
# Meant to run in a slurm job (env/slurm/submit_build.sh), but works on the login host (nothing depends on GPU detection).
# Exit non-zero if a post-check or the home audit fails.
set -u
# shellcheck source=config.sh
source "${BENCH_ENV_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}/config.sh"
LOCKDIR="$BENCH_ENV_DIR/locks"
trap bench_cleanup_tmp EXIT   # also on Ctrl-C/kill: no stale $BENCH_WORK/tmp/<id> dirs

mode=""; lockfile=""; force=0
while [ $# -gt 0 ]; do
    case "$1" in
        --solve) mode=solve ;;
        --from-lock) mode=lock; lockfile="${2:-}"; shift ;;
        --force) force=1 ;;
        -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
        *) echo "create_env.sh: unknown argument $1" >&2; exit 2 ;;
    esac
    shift
done

die() { echo "[$(bench_utc)] ERROR: $*" >&2; bench_home_audit_check >&2; bench_cleanup_tmp; exit 1; }

bench_check_paths || exit 1
bench_home_audit_start
T0=$(date +%s); START_UTC="$(bench_utc)"
echo "[$START_UTC] create_env.sh start: host=$(hostname) job=${SLURM_JOB_ID:-none} prefix=$BENCH_ENV_PREFIX"
echo "driver: $(head -1 /proc/driver/nvidia/version 2>/dev/null || echo 'n/a (no nvidia driver visible)')"
nvidia-smi -L 2>/dev/null | head -4 || true
echo "micromamba: $(HOME="$BENCH_WORK/home-sandbox" "$BENCH_MAMBA" --version)  CONDA_OVERRIDE_CUDA=$CONDA_OVERRIDE_CUDA"

# default mode
if [ -z "$mode" ]; then
    lockfile="$(ls -1 "$LOCKDIR"/ENV-*.linux-64.explicit.txt 2>/dev/null | sort | tail -1)"
    if [ -n "$lockfile" ]; then mode=lock; else mode=solve; fi
fi
if [ "$mode" = lock ]; then
    [ -r "$lockfile" ] || die "lock file not readable: '$lockfile'"
    lockfile="$(realpath "$lockfile")"
fi
echo "mode=$mode ${lockfile:+lock=$lockfile}"

# existing prefix
if [ -e "$BENCH_ENV_PREFIX" ]; then
    [ "$force" -eq 1 ] || die "$BENCH_ENV_PREFIX exists (use --force to move it aside)"
    old="$BENCH_ENV_PREFIX.old-$(date -u +%Y%m%dT%H%M%SZ)"
    mv -- "$BENCH_ENV_PREFIX" "$old" || die "cannot rename existing prefix"
    echo "existing prefix moved to $old"
fi

# ENV-ID = ENV-<UTC date>-<1 + number of locks/metas of that date>
d="$(date -u +%Y%m%d)"
k=$(( $(ls -1 "$LOCKDIR"/ENV-"$d"-*.meta.json 2>/dev/null | wc -l) + 1 ))
ENV_ID="ENV-$d-$k"
echo "ENV-ID=$ENV_ID"

# create
T1=$(date +%s)
if [ "$mode" = solve ]; then
    bench_mamba create -y -p "$BENCH_ENV_PREFIX" -f "$BENCH_ENV_DIR/environment.yml" 2>&1 | tail -25
    rc=${PIPESTATUS[0]}
else
    bench_mamba create -y -p "$BENCH_ENV_PREFIX" -f "$lockfile" 2>&1 | tail -25
    rc=${PIPESTATUS[0]}
    if [ "$rc" -ne 0 ]; then
        echo "micromamba failed (rc=$rc); fallback: conda create --file (no solver needed)"
        [ -e "$BENCH_ENV_PREFIX" ] && mv -- "$BENCH_ENV_PREFIX" "$BENCH_ENV_PREFIX.failed-$(date -u +%Y%m%dT%H%M%SZ)"
        bench_conda create -y -p "$BENCH_ENV_PREFIX" --file "$lockfile" 2>&1 | tail -25
        rc=${PIPESTATUS[0]}
    fi
fi
[ "$rc" -eq 0 ] || die "env creation failed (rc=$rc)"
T2=$(date +%s)
echo "[$(bench_utc)] env created in $((T2-T1)) s"

# hard post-checks
PY="$BENCH_ENV_PREFIX/bin/python"
[ -x "$PY" ] || die "$PY missing"
"$PY" - <<'PYEOF' || die "post-check (torch) failed"
import torch
assert torch.__version__.startswith("2.15.0"), torch.__version__
assert (torch.version.cuda or "").startswith("13."), f"not a CUDA-13 build: {torch.version.cuda}"
assert torch.backends.mkl.is_available(), "torch without MKL"
print("post-check torch OK:", torch.__version__, "cuda", torch.version.cuda, "mkl", torch.backends.mkl.is_available())
PYEOF
ls "$BENCH_ENV_PREFIX"/conda-meta/pytorch-2.15.0-cuda134_mkl* >/dev/null 2>&1 || die "conda-meta has no pytorch-2.15.0-cuda134_mkl*"
ls "$BENCH_ENV_PREFIX"/conda-meta/libblas-*mkl*.json >/dev/null 2>&1 || die "conda-meta has no libblas *mkl*"
echo "post-check conda-meta OK (pytorch cuda134_mkl, libblas mkl)"

# lock (only after --solve) + meta
mkdir -p "$LOCKDIR"
LOCK_OUT=""
if [ "$mode" = solve ]; then
    LOCK_OUT="$LOCKDIR/$ENV_ID.linux-64.explicit.txt"
    tmp="$TMPDIR/lock.body"
    bench_conda list -p "$BENCH_ENV_PREFIX" --explicit --md5 > "$tmp" 2>"$TMPDIR/lock.err"
    if ! grep -q '^@EXPLICIT' "$tmp" || ! grep -q '#[0-9a-f]\{32\}$' "$tmp"; then
        echo "conda list --explicit gave no usable lock, trying micromamba env export"
        bench_mamba env export -p "$BENCH_ENV_PREFIX" --explicit --md5 > "$tmp" 2>>"$TMPDIR/lock.err"
    fi
    grep -q '^@EXPLICIT' "$tmp" && grep -q '#[0-9a-f]\{32\}$' "$tmp" || { tail -5 "$TMPDIR/lock.err" >&2; die "could not produce an explicit lock with md5"; }
    {
        echo "# $ENV_ID  explicit lock for linux-64 (conda list --explicit --md5), created $(bench_utc)"
        echo "# host=$(hostname) slurm_job=${SLURM_JOB_ID:-none} CONDA_OVERRIDE_CUDA=$CONDA_OVERRIDE_CUDA"
        echo "# micromamba=$(HOME="$BENCH_WORK/home-sandbox" "$BENCH_MAMBA" --version) environment.yml sha256=$(sha256sum "$BENCH_ENV_DIR/environment.yml" | awk '{print $1}')"
        echo "# reproduce: bash env/create_env.sh --from-lock env/locks/$ENV_ID.linux-64.explicit.txt"
        cat "$tmp"
    } > "$LOCK_OUT"
    echo "lock written: $LOCK_OUT ($(grep -c '^https' "$LOCK_OUT") packages)"
fi

META="$LOCKDIR/$ENV_ID.meta.json"
ENV_ID="$ENV_ID" MODE="$mode" LOCK_IN="$lockfile" LOCK_OUT="$LOCK_OUT" START_UTC="$START_UTC" END_UTC="$(bench_utc)" \
CREATE_SECONDS=$((T2-T1)) TOTAL_SECONDS=$(( $(date +%s)-T0 )) \
DRIVER="$(head -1 /proc/driver/nvidia/version 2>/dev/null)" GPU_LIST="$(nvidia-smi -L 2>/dev/null | head -4)" \
MM_VERSION="$(HOME="$BENCH_WORK/home-sandbox" "$BENCH_MAMBA" --version)" \
ENVYML_SHA="$(sha256sum "$BENCH_ENV_DIR/environment.yml" | awk '{print $1}')" \
PREFIX_SIZE="$(du -sh "$BENCH_ENV_PREFIX" 2>/dev/null | cut -f1)" \
"$PY" - "$META" <<'PYEOF' || die "could not write meta json"
import collections, glob, json, os, socket, subprocess, sys
e = os.environ
prefix = e["BENCH_ENV_PREFIX"]
def pkgver(name):
    out = []
    for f in sorted(glob.glob(f"{prefix}/conda-meta/{name}-[0-9]*.json")):
        j = json.load(open(f))
        if j.get("name") == name:
            out.append(f'{j["version"]}={j["build"]}')
    return out[0] if len(out) == 1 else (out or None)
names = ["python", "pytorch", "libtorch", "cuda-version", "libcudnn", "cuda-arch", "nccl", "triton", "mkl", "libblas",
         "liblapack", "liblapacke", "numpy", "scipy", "hdf5", "h5py", "gxx", "cmake", "nanobind", "cuda-nvcc",
         "libcublas-dev", "llvm-openmp", "_openmp_mutex"]
pip = subprocess.run([prefix + "/bin/python", "-m", "pip", "list", "--format=json"], capture_output=True, text=True)
try:
    piplist = json.loads(pip.stdout)
except Exception:
    piplist = {"error": pip.stderr[-300:]}
npk = len(glob.glob(prefix + "/conda-meta/*.json"))
installers = collections.Counter(open(f).read().strip() for f in glob.glob(prefix + "/lib/python3*/site-packages/*.dist-info/INSTALLER"))
meta = {
    "env_id": e["ENV_ID"], "created_utc": e["END_UTC"], "start_utc": e["START_UTC"],
    "mode": e["MODE"], "from_lock": (os.path.basename(e["LOCK_IN"]) if e["LOCK_IN"] else None),
    "lock_file": (os.path.basename(e["LOCK_OUT"]) if e["LOCK_OUT"] else None),
    "prefix": prefix, "host": socket.gethostname(), "slurm_job_id": e.get("SLURM_JOB_ID"),
    "slurm_nodelist": e.get("SLURM_JOB_NODELIST"), "node_driver_line": e["DRIVER"] or None, "gpus_visible": e["GPU_LIST"] or None,
    "micromamba": e["MM_VERSION"], "conda_override_cuda": e["CONDA_OVERRIDE_CUDA"],
    "environment_yml_sha256": e["ENVYML_SHA"], "create_seconds": int(e["CREATE_SECONDS"]), "total_seconds": int(e["TOTAL_SECONDS"]),
    "prefix_du": e["PREFIX_SIZE"], "n_conda_packages": npk, "resolved": {n: pkgver(n) for n in names},
    "pip_list": piplist, "dist_info_installers": dict(installers),
    "pip_note": "pip list also shows conda-installed python packages; INSTALLER counts show what really came from pip (nothing if only 'conda')",
}
json.dump(meta, open(sys.argv[1], "w"), indent=2)
print("meta written:", sys.argv[1])
PYEOF

echo "--- home audit"
bench_home_audit_check; arc=$?
bench_cleanup_tmp
echo "[$(bench_utc)] create_env.sh done: $ENV_ID, total $(( $(date +%s)-T0 )) s"
exit $arc
