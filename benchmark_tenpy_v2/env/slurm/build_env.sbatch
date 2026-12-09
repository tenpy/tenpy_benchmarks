#!/bin/bash
#SBATCH -p gpu
#SBATCH --qos=gpu
#SBATCH -J tpv2bench-build
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 03:00:00
# env/slurm/build_env.sbatch -- create the benchmark env on a gpu-partition node (no --gres by default, see README).
# #SBATCH lines cannot expand shell variables: submit_build.sh passes --chdir/--output ($BENCH_WORK) and -A ($BENCH_SLURM_ACCOUNT, optional). The partition/qos below are those of the original cluster: set BENCH_SLURM_PARTITION / BENCH_SLURM_QOS (and BENCH_SLURM_ACCOUNT) to override them, or edit these lines.
# Arguments are passed to env/create_env.sh (--solve | --from-lock <file> | --force). BENCH_ENV_DIR must be exported by the
# submitter (submit_build.sh does: --export=NONE,BENCH_ENV_DIR=...). Submit with submit_build.sh, not directly.
: "${BENCH_ENV_DIR:?BENCH_ENV_DIR not set; use env/slurm/submit_build.sh}"
source "$BENCH_ENV_DIR/config.sh"
echo "[$(bench_utc)] tpv2bench-build on $(hostname), job $SLURM_JOB_ID"
bash "$BENCH_ENV_DIR/create_env.sh" "$@"
