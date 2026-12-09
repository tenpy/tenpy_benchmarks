#!/usr/bin/env bash
# env/slurm/submit_build.sh [--wait] [--with-gpu [--gpu-type h100_90g|h200_140g|a100_80g|any]] [--nodelist <node>] [-- <create_env.sh args: --solve|--from-lock F|--force>]
# Submit env/slurm/build_env.sbatch. Prints job id, log path, final state.
# --export form (tested 2026-12-01 on one GPU node): "NONE,BENCH_ENV_DIR=<dir>" and "BENCH_ENV_DIR=<dir>" both gave a job without
# LD_PRELOAD and with BENCH_ENV_DIR set; NONE is used so that nothing else from the (desktop) login shell is exported.
# The slurm output goes to an absolute path under $BENCH_WORK/logs: the default (submit dir) could be the worktree in home.
set -u
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/../config.sh"
command -v sbatch >/dev/null || { echo "sbatch not found" >&2; exit 1; }
bench_check_paths || exit 1
wait=(); extra=(); args=(); withgpu=0; gtype=h100_90g
while [ $# -gt 0 ]; do
    case "$1" in
        --wait) wait=(--wait) ;;
        --with-gpu) withgpu=1 ;;
        --gpu-type) gtype="${2:?}"; shift ;;
        --nodelist) extra+=(--nodelist="${2:?}"); shift ;;
        --) shift; args=("$@"); break ;;
        *) args+=("$1") ;;
    esac
    shift
done
if [ "$withgpu" -eq 1 ]; then
    case "$gtype" in
        any) extra+=(--gres=gpu:1) ;;
        h100_90g|h200_140g|a100_80g) extra+=(--gres="gpu:$gtype:1") ;;
        *) echo "unknown --gpu-type $gtype (h100_90g, h200_140g, a100_80g, any)" >&2; exit 2 ;;
    esac
fi
mkdir -p "$BENCH_WORK/logs"
acct=(); [ -n "${BENCH_SLURM_ACCOUNT:-}" ] && acct=(-A "$BENCH_SLURM_ACCOUNT")   # optional slurm account (cluster specific)
[ -n "${BENCH_SLURM_PARTITION:-}" ] && acct+=(-p "$BENCH_SLURM_PARTITION")   # optional: overrides `#SBATCH -p` of the sbatch (cluster specific)
[ -n "${BENCH_SLURM_QOS:-}" ] && acct+=(--qos="$BENCH_SLURM_QOS")   # optional: overrides `#SBATCH --qos` of the sbatch (cluster specific)
out="$(sbatch "${acct[@]}" "${wait[@]}" "${extra[@]}" --chdir="$BENCH_WORK" --output="$BENCH_WORK/logs/%x-%j.out" \
        --export="NONE,BENCH_ENV_DIR=$BENCH_ENV_DIR" "$BENCH_ENV_DIR/slurm/build_env.sbatch" "${args[@]}")" || { echo "$out" >&2; exit 1; }
echo "$out"
jid="$(echo "$out" | grep -o '[0-9]\+' | tail -1)"
echo "[$(bench_utc)] job $jid log: $BENCH_WORK/logs/tpv2bench-build-$jid.out"
if [ "${#wait[@]}" -gt 0 ]; then
    sacct -j "$jid" -n -X -o State,ExitCode,NodeList -P | sed 's/^/final state (State|ExitCode|NodeList): /'
    sacct -j "$jid" -n -X -o State -P | grep -q '^COMPLETED$' || exit 1
fi
