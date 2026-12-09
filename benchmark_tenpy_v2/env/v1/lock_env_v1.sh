#!/usr/bin/env bash
# env/v1/lock_env_v1.sh -- Phase B1 step 7 (plan B2.v2 section 11.1): explicit lock + meta of tenpyv1bench.
#   bash env/v1/lock_env_v1.sh
# Writes env/locks/ENV-<UTC date>-<k>.linux-64.explicit.txt (conda list --explicit --md5 via micromamba), ENV-...pip-freeze.txt
# and ENV-....meta.json (env id, tenpy v1 SHA, .so sha256, build-log sha256, versions, environment-v1.yml sha256). k = 1 + number of metas of that date.
set -u
export BENCH_ENV_NAME=tenpyv1bench BENCH_WORK="${BENCH_WORK_V1:-${BENCH_ROOT:?set BENCH_ROOT}/tenpyv1bench_work}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../b2_common.sh" || exit 1
trap bench_cleanup_tmp EXIT
bench_check_paths || exit 1
PY="$BENCH_ENV_PREFIX/bin/python"; LOCKDIR="$B2_REPO/env/locks"; mkdir -p "$LOCKDIR"
d="$(date -u +%Y%m%d)"; k=$(( $(ls -1 "$LOCKDIR"/ENV-"$d"-*.meta.json 2>/dev/null | wc -l) + 1 )); ENV_ID="ENV-$d-$k"
b2_say "lock_env_v1.sh: $ENV_ID"
tmp="$TMPDIR/lock.body"
bench_mamba env export -p "$BENCH_ENV_PREFIX" --explicit --md5 > "$tmp" 2> "$TMPDIR/lock.err" || { cat "$TMPDIR/lock.err" >&2; b2_die "env export failed"; }
grep -q '^@EXPLICIT' "$tmp" && grep -q '#[0-9a-f]\{32\}$' "$tmp" || b2_die "export without md5"
ENVYML_SHA="$(sha256sum "$HERE/environment-v1.yml" | cut -d' ' -f1)"
{ echo "# $ENV_ID  explicit lock for linux-64 (micromamba env export --explicit --md5), created $(b2_utc)"
  echo "# env name tenpyv1bench (tenpy v1.1.1 is pip-installed from source on top, see $ENV_ID.meta.json), host=$(hostname)"
  echo "# micromamba=$(HOME="$BENCH_WORK/home-sandbox" "$BENCH_MAMBA" --version) environment-v1.yml sha256=$ENVYML_SHA"
  echo "# reproduce: bash env/v1/create_env_v1.sh   (spec) -- or conda create --file <this file> (exact packages)"
  cat "$tmp"; } > "$LOCKDIR/$ENV_ID.linux-64.explicit.txt"
"$PY" -m pip freeze --all > "$LOCKDIR/$ENV_ID.pip-freeze.txt" 2>/dev/null
b2_say "lock: $(grep -c '^https' "$LOCKDIR/$ENV_ID.linux-64.explicit.txt") packages; pip freeze: $(wc -l < "$LOCKDIR/$ENV_ID.pip-freeze.txt") lines"
ENV_ID="$ENV_ID" ENVYML_SHA="$ENVYML_SHA" UTC="$(b2_utc)" "$PY" -I -B - "$LOCKDIR/$ENV_ID.meta.json" <<'PYEOF'
import glob, hashlib, json, os, sys
e = os.environ; prefix = e["BENCH_ENV_PREFIX"]
def pk(n):
    out = [json.load(open(f)) for f in glob.glob(f"{prefix}/conda-meta/{n}-[0-9]*.json")]
    out = [f'{j["version"]}={j["build"]}' for j in out if j["name"] == n]
    return out[0] if len(out) == 1 else (out or None)
bi = json.load(open(f"{prefix}/share/tenpy-v1-build-info.json"))
meta = {"env_id": e["ENV_ID"], "created_utc": e["UTC"], "prefix": prefix, "host": os.uname().nodename, "kind": "tenpy v1 benchmark env (B2.v2 phase B1)",
        "environment_v1_yml_sha256": e["ENVYML_SHA"], "n_conda_packages": len(glob.glob(prefix + "/conda-meta/*.json")),
        "numeric_stack_same_as": "ENV-20261201-1 (verified by env/v1/compare_envs.py, see env/reports/ENVCMP-v1-v2-*.json)",
        "resolved": {n: pk(n) for n in ["python", "numpy", "scipy", "mkl", "mkl-devel", "libblas", "liblapack", "llvm-openmp", "libgcc", "libstdcxx",
                                       "tbb", "h5py", "hdf5", "cython", "bottleneck", "gxx", "pytest"]},
        "tenpy_v1": bi}
json.dump(meta, open(sys.argv[1], "w"), indent=2)
print("meta written:", sys.argv[1])
PYEOF
b2_say "lock_env_v1.sh done: $ENV_ID"
echo "$ENV_ID" > "$BENCH_WORK/last-env-id.txt"
