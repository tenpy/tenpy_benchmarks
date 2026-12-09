#!/usr/bin/env bash
# env/slurm/submit_verify_gpu.sh [--wait] [--gpu-type h100_90g|h200_140g|a100_80g|any] [--nodelist <node>]
# Submit env/slurm/verify_gpu.sbatch (one GPU, qos debug, 20 min). The GPU type defaults to h100_90g (the benchmark GPU runs used H100). The command-line --gres overrides the `#SBATCH --gres=gpu:1` of the sbatch; `--gpu-type any` keeps gpu:1 (any type).
# A PASS on one GPU type does not cover the others (sm_90 H100/H200 vs sm_80 A100). Same --export form as submit_build.sh (NONE,BENCH_ENV_DIR=...).
# GPUs may be fully booked: without --wait only the job id is printed; check with squeue -j <id> -h -o %R.
set -u
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/../config.sh"
command -v sbatch >/dev/null || { echo "sbatch not found" >&2; exit 1; }
bench_check_paths || exit 1
wait=(); extra=(); gtype=h100_90g
while [ $# -gt 0 ]; do
    case "$1" in
        --wait) wait=(--wait) ;;
        --gpu-type) gtype="${2:?}"; shift ;;
        --nodelist) extra+=(--nodelist="${2:?}"); shift ;;
        *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
    shift
done
case "$gtype" in
    any) extra+=(--gres=gpu:1) ;;
    h100_90g|h200_140g|a100_80g) extra+=(--gres="gpu:$gtype:1") ;;
    *) echo "unknown --gpu-type $gtype (h100_90g, h200_140g, a100_80g, any)" >&2; exit 2 ;;
esac
echo "GPU request: ${extra[*]}"
mkdir -p "$BENCH_WORK/logs"
acct=(); [ -n "${BENCH_SLURM_ACCOUNT:-}" ] && acct=(-A "$BENCH_SLURM_ACCOUNT")   # optional slurm account (cluster specific)
[ -n "${BENCH_SLURM_PARTITION:-}" ] && acct+=(-p "$BENCH_SLURM_PARTITION")   # optional: overrides `#SBATCH -p` of the sbatch (cluster specific)
[ -n "${BENCH_SLURM_QOS:-}" ] && acct+=(--qos="$BENCH_SLURM_QOS")   # optional: overrides `#SBATCH --qos` of the sbatch (cluster specific)
out="$(sbatch "${acct[@]}" "${wait[@]}" "${extra[@]}" --chdir="$BENCH_WORK" --output="$BENCH_WORK/logs/%x-%j.out" \
        --export="NONE,BENCH_ENV_DIR=$BENCH_ENV_DIR" "$BENCH_ENV_DIR/slurm/verify_gpu.sbatch")" || { echo "$out" >&2; exit 1; }
echo "$out"
jid="$(echo "$out" | grep -o '[0-9]\+' | tail -1)"
echo "[$(bench_utc)] job $jid log: $BENCH_WORK/logs/tpv2bench-verify-$jid.out"
if [ "${#wait[@]}" -gt 0 ]; then
    sacct -j "$jid" -n -X -o State,ExitCode,NodeList -P | sed 's/^/final state (State|ExitCode|NodeList): /'
    sacct -j "$jid" -n -X -o State -P | grep -q '^COMPLETED$' || exit 1
fi
