# env/activate.sh -- source this for interactive use or for builds that need the conda compilers (CC/CXX/...).
# Does what `conda activate` does, without calling conda (base conda is broken here, see README):
#   source env/activate.sh            # BENCH_ENV_NAME / BENCH_ENV_PREFIX may be set before to pick another env
# Benchmark runs call "$BENCH_ENV_PREFIX/bin/python" directly (GUIDE section 2) and do not need this.
# shellcheck shell=bash
_bench_act_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=config.sh
source "$_bench_act_dir/config.sh"
unset _bench_act_dir
if [ ! -x "$BENCH_ENV_PREFIX/bin/python" ]; then
    echo "env/activate.sh: $BENCH_ENV_PREFIX/bin/python does not exist (create the env: bash env/slurm/submit_build.sh --wait)" >&2
    return 1 2>/dev/null || exit 1
fi
export CONDA_PREFIX="$BENCH_ENV_PREFIX"
export CONDA_DEFAULT_ENV="$BENCH_ENV_PREFIX"
export PATH="$BENCH_ENV_PREFIX/bin:$PATH"
# conda's activate.d scripts reference unset variables (e.g. NVCC_PREPEND_FLAGS): run them with nounset off
_bench_act_u=0; case $- in *u*) _bench_act_u=1 ;; esac; set +u
for _bench_act_f in "$BENCH_ENV_PREFIX"/etc/conda/activate.d/*.sh; do
    [ -r "$_bench_act_f" ] && . "$_bench_act_f"
done
unset _bench_act_f
[ "$_bench_act_u" -eq 1 ] && set -u
unset _bench_act_u
