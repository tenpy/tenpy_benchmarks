# env/config.sh -- sourced by every script of the benchmark-env tooling (run id `condaenv`, written 2026-12-01 UTC).
#
# Purpose: pin every path (env, package cache, pip cache, TMPDIR, logs, builds) to $BENCH_ROOT (a large, non-home filesystem) and make it
# impossible to write to the home directory ($HOME) or to the local /tmp by accident.
# REQUIRED: export BENCH_ROOT=<directory on a large non-home filesystem> before sourcing; all other locations default to subdirectories of it.
# Safe to source twice. Never sets `set -e` in the caller's shell; functions return exit codes.
#
# shellcheck shell=bash

if [ -z "${BENCH_ROOT:-}" ]; then
    echo "env/config.sh: BENCH_ROOT is not set (export BENCH_ROOT=<large directory outside your home>)" >&2
    return 1 2>/dev/null || exit 1
fi

# ---- locations -------------------------------------------------------------------------------------------------------
export BENCH_CONDA_ROOT="${BENCH_CONDA_ROOT:-$BENCH_ROOT/miniconda3}"
export BENCH_ENV_NAME="${BENCH_ENV_NAME:-tenpyv2bench}"
export BENCH_ENV_PREFIX="${BENCH_ENV_PREFIX:-$BENCH_CONDA_ROOT/envs/$BENCH_ENV_NAME}"
export BENCH_WORK="${BENCH_WORK:-$BENCH_ROOT/tenpyv2bench_work}"
export BENCH_TOOLS="${BENCH_TOOLS:-$BENCH_ROOT/tools}"
export BENCH_MAMBA_VERSION="2.10.0"
export BENCH_MAMBA="${BENCH_MAMBA:-$BENCH_TOOLS/micromamba-$BENCH_MAMBA_VERSION/bin/micromamba}"
export BENCH_MAMBA_SHA256="701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd"

# BENCH_ENV_DIR = the repo's env/ directory (the directory of this file unless the caller, e.g. a slurm job, passed it in).
if [ -z "${BENCH_ENV_DIR:-}" ]; then
    BENCH_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
export BENCH_ENV_DIR

# ---- tool / cache variables (everything under $BENCH_WORK or $BENCH_CONDA_ROOT) -----------------------------------------
export MAMBA_ROOT_PREFIX="$BENCH_WORK/mamba-root"
export CONDA_PKGS_DIRS="$BENCH_CONDA_ROOT/pkgs"
export PIP_CACHE_DIR="$BENCH_WORK/cache/pip"
export XDG_CACHE_HOME="$BENCH_WORK/cache/xdg"
export TORCH_HOME="$BENCH_WORK/cache/torch"
export CUDA_CACHE_PATH="$BENCH_WORK/cache/cuda"
export TRITON_CACHE_DIR="$BENCH_WORK/cache/triton"
export MPLCONFIGDIR="$BENCH_WORK/cache/matplotlib"
export PYTHONPYCACHEPREFIX="$BENCH_WORK/cache/pycache"
export PYTHONNOUSERSITE=1
# per-process scratch dir; the script that created it removes it (bench_cleanup_tmp)
export TMPDIR="$BENCH_WORK/tmp/${SLURM_JOB_ID:-login-$$}"
export TMP="$TMPDIR" TEMP="$TMPDIR"

# ---- conda behaviour -------------------------------------------------------------------------------------------------------
# CONDA_OVERRIDE_CUDA: the build host may have no GPU (login host, CPU-only job on a gpu node); the virtual package __cuda
# would then be missing and a solver could fall back to the CPU pytorch. The pytorch build string is pinned as well.
export CONDA_OVERRIDE_CUDA="${CONDA_OVERRIDE_CUDA:-13.4}"
export CONDA_REGISTER_ENVS=false          # conda would append to ~/.conda/environments.txt
export CONDA_CHANNEL_PRIORITY=strict
export CONDA_NUMBER_CHANNEL_NOTICES=0

# ---- environment hygiene -----------------------------------------------------------------------------------------------------
# LD_PRELOAD=libgtk3-nocsd.so.0 comes from the desktop session and makes ld.so complain on every process of a slurm node.
unset LD_PRELOAD PYTHONPATH PYTHONHOME CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL

mkdir -p "$BENCH_WORK"/{logs,tmp,reports,lasyten-smoke,cache,home-sandbox,mamba-root} \
         "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" \
         "$MPLCONFIGDIR" "$PYTHONPYCACHEPREFIX" "$TMPDIR" 2>/dev/null

# ---- functions ---------------------------------------------------------------------------------------------------------------
bench_utc() { date -u +%Y-%m-%dT%H:%M:%SZ; }

# Remove the per-process TMPDIR (only if it is a directory below $BENCH_WORK/tmp).
bench_cleanup_tmp() {
    case "$TMPDIR" in
        "$BENCH_WORK"/tmp/?*) rm -rf -- "$TMPDIR" ;;
    esac
    [ -n "${BENCH_AUDIT_STAMP:-}" ] && rm -f -- "$BENCH_AUDIT_STAMP"
}

# Fails (exit 1) and names the variable if one of the path variables resolves under $HOME.
bench_check_paths() {
    local v p bad=0
    for v in BENCH_CONDA_ROOT BENCH_ENV_PREFIX BENCH_WORK BENCH_TOOLS BENCH_MAMBA MAMBA_ROOT_PREFIX CONDA_PKGS_DIRS \
             PIP_CACHE_DIR XDG_CACHE_HOME TORCH_HOME CUDA_CACHE_PATH TRITON_CACHE_DIR MPLCONFIGDIR PYTHONPYCACHEPREFIX \
             TMPDIR TMP TEMP; do
        p="$(realpath -m -- "${!v}")"
        case "$p" in
            "$HOME_REAL"|"$HOME_REAL"/*) echo "bench_check_paths: $v=${!v} resolves to $p (under $HOME)" >&2; bad=1 ;;
        esac
    done
    # the local disk is nearly full too: nothing may point at /tmp, /var/tmp or the root fs scratch
    for v in TMPDIR PIP_CACHE_DIR XDG_CACHE_HOME BENCH_WORK; do
        p="$(realpath -m -- "${!v}")"
        case "$p" in
            /tmp|/tmp/*|/var/tmp|/var/tmp/*) echo "bench_check_paths: $v=${!v} resolves to local $p" >&2; bad=1 ;;
        esac
    done
    [ "$bad" -eq 0 ] && return 0
    return 1
}

# micromamba with: HOME in a sandbox, no rc files, conda-forge only (strict) for solving commands.
bench_mamba() {
    local -a args=("$@") pre=() post=()
    local n=1 have_chan=0 a
    [ "${#args[@]}" -ge 1 ] || { echo "bench_mamba: no subcommand" >&2; return 2; }
    [ "${args[0]}" = env ] && n=2
    pre=("${args[@]:0:$n}")
    post=("${args[@]:$n}")
    for a in "${post[@]}"; do
        case "$a" in -c|--channel|--channel=*|--override-channels) have_chan=1 ;; esac
    done
    local solve=0
    case "${args[0]}" in
        create|install|update) solve=1 ;;
        env) [ "${args[1]:-}" = create ] && solve=1 ;;
    esac
    if [ "$solve" -eq 1 ] && [ "$have_chan" -eq 0 ]; then
        post=(--override-channels -c conda-forge --strict-channel-priority "${post[@]}")
    fi
    HOME="$BENCH_WORK/home-sandbox" "$BENCH_MAMBA" "${pre[@]}" --no-rc "${post[@]}"
}

# Base conda, only via "python -m conda" (bin/conda has a shebang into <other install>). Its libmamba plugin is
# broken, so use it only where no solver is needed (list --explicit, create --file <explicit lock>).
bench_conda() {
    HOME="$BENCH_WORK/home-sandbox" "$BENCH_CONDA_ROOT/bin/python" -m conda "$@" \
        2> >(grep -v 'Error while loading conda entry point: conda-libmamba-solver' >&2)
}

# Home audit: stamp at start, `find` newer than the stamp in the places conda/mamba/pip/torch/nvidia tools write to.
# Does not scan all of $HOME (other tools, e.g. IDEs and coding agents, write there continuously).
bench_home_audit_start() {
    export BENCH_AUDIT_STAMP="$BENCH_WORK/tmp/home-audit-$(date -u +%Y%m%dT%H%M%SZ)-$$.stamp"
    : > "$BENCH_AUDIT_STAMP"
}

bench_home_audit_check() {
    local rc=0 p hits=""
    [ -n "${BENCH_AUDIT_STAMP:-}" ] && [ -e "$BENCH_AUDIT_STAMP" ] || { echo "bench_home_audit_check: no stamp (call bench_home_audit_start)" >&2; return 2; }
    local -a roots=()
    for p in "$HOME_REAL/.conda" "$HOME_REAL/.condarc" "$HOME_REAL/.mamba" "$HOME_REAL/micromamba" "$HOME_REAL/.local" \
             "$HOME_REAL/.nv" "$HOME_REAL/.triton" "$HOME_REAL/.config/matplotlib" "$HOME_REAL/.ipython" \
             "$HOME_REAL/.bashrc" "$HOME_REAL/.profile" \
             "$HOME_REAL/.cache/pip" "$HOME_REAL/.cache/torch" "$HOME_REAL/.cache/matplotlib" "$HOME_REAL/.cache/conda" \
             "$HOME_REAL/.cache/mamba" "$HOME_REAL/.cache/triton" "$HOME_REAL/.cache/huggingface"; do
        [ -e "$p" ] && roots+=("$p")
    done
    # find -H: ~/.cache may be a symlink to another filesystem; the subdirs above are where pip, torch, matplotlib,
    # conda, triton would write if the overrides of this file were ever lost (only these, other tools use ~/.cache concurrently)
    hits="$(find -H "${roots[@]}" -maxdepth 4 -newer "$BENCH_AUDIT_STAMP" 2>/dev/null | head -20)"
    hits="$hits$(find "$HOME_REAL" -maxdepth 1 -name 'slurm-*.out' -newer "$BENCH_AUDIT_STAMP" 2>/dev/null | head -5)"
    if [ -n "$hits" ]; then
        echo "HOME AUDIT: FAIL, new/changed files under home since $(date -u -r "$BENCH_AUDIT_STAMP" +%Y-%m-%dT%H:%M:%SZ):" >&2
        echo "$hits" >&2
        rc=1
    else
        echo "HOME AUDIT: clean (checked ${#roots[@]} locations)"
    fi
    echo "home-sandbox content (what a tool tried to put in home):"
    find "$BENCH_WORK/home-sandbox" -mindepth 1 -maxdepth 3 2>/dev/null | head -20 | sed 's/^/  /'
    return $rc
}
