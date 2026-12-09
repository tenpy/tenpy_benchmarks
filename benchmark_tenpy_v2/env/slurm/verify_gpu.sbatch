#!/bin/bash
#SBATCH -p gpu
#SBATCH --qos=debug
#SBATCH --gres=gpu:1
#SBATCH -J tpv2bench-verify
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:20:00
# env/slurm/verify_gpu.sbatch -- verify the benchmark env on a GPU node (torch.cuda.is_available() must be True).
# `--gres=gpu:1` here is only the fallback: submit_verify_gpu.sh overrides it on the command line with gpu:<type>:1 (default h100_90g).
# --chdir/--output/-A come from the submit script. The partition/qos below are those of the original cluster: set BENCH_SLURM_PARTITION / BENCH_SLURM_QOS (and BENCH_SLURM_ACCOUNT) to override them, or edit these lines.
# Submit with env/slurm/submit_verify_gpu.sh (exports BENCH_ENV_DIR; nothing else from the login shell).
: "${BENCH_ENV_DIR:?BENCH_ENV_DIR not set; use env/slurm/submit_verify_gpu.sh}"
source "$BENCH_ENV_DIR/config.sh"
echo "[$(bench_utc)] tpv2bench-verify on $(hostname), job $SLURM_JOB_ID"
bench_check_paths || exit 1
trap bench_cleanup_tmp EXIT
bench_home_audit_start
"$BENCH_ENV_PREFIX/bin/python" "$BENCH_ENV_DIR/verify_env.py" --expect-gpu --report-dir "$BENCH_WORK/reports" "$@"
rc=$?
bench_home_audit_check || rc=1
bench_cleanup_tmp
exit $rc
