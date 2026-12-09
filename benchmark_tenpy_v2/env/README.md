# Benchmark conda env `tenpyv2bench`

Written 2026-12-01 (UTC), run `condaenv`. One env for all tenpy v2 benchmarks, usable on the login host (no GPU)
and on slurm GPU nodes. Everything lives under `$BENCH_ROOT` (a large non-home filesystem you choose); **nothing is written to the home directory.**

| | |
|---|---|
| Prefix | `$BENCH_CONDA_ROOT/envs/tenpyv2bench` (= `$BENCH_ENV_V2` in the configs; NFS in the original setup, see caveats) |
| Env build ID / lock | `ENV-20261201-1`, `env/locks/ENV-20261201-1.linux-64.explicit.txt` |
| Verification reports | login host: **PASS** (2026-12-01, `env/verify_login.sh`). GPU-node report: **pending** (all GPUs were booked; run `bash env/slurm/submit_verify_gpu.sh --wait`). The original JSON reports contain host names and are not published. |

What the benchmark results depend on (GUIDE R1, R10, R11):
- python 3.14.10; **pytorch 2.15.0 = conda-forge CUDA 13.4 build with MKL** (`cuda134_mkl_py314`, pinned by build string); cuDNN 9.28.
- **numpy 2.5.5 / scipy 1.18.1 on MKL 2026.2** (`libblas`/`liblapack` = `*_mkl`): one MKL env for v1 and v2 (R11).
- OpenMP runtime is **llvm-openmp (`libomp`)** only. Threads are set per code via `OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS`, `MKL_DYNAMIC=FALSE`, `NUMBA_NUM_THREADS` and verified at runtime (R10); `verify_env.py` checks that
  threadpoolctl and `torch.get_num_threads()` follow them.
- h5py 3.16 / hdf5 2.1, lasyten build toolchain (conda g++ 15.3, cmake, ninja, nanobind, eigen, CUDA 13.4 dev libraries).

## Environment variables
All optional except `BENCH_ROOT` (read by `env/config.sh`, which sources everything else):

| Variable | Default | Meaning |
|---|---|---|
| `BENCH_ROOT` | (required) | large non-home filesystem under which everything lives |
| `BENCH_CONDA_ROOT`, `BENCH_WORK`, `BENCH_WORK_V1`, `BENCH_TOOLS` | subdirectories of `BENCH_ROOT` | conda install, work/log/report dir, v1 work dir, tool dir |
| `BENCH_ENV_NAME` | `tenpyv2bench` | env name (v1 scripts set `tenpyv1bench`) |
| `BENCH_ENV_PREFIX` | `$BENCH_CONDA_ROOT/envs/$BENCH_ENV_NAME` | env prefix; overrides the name-derived path |
| `BENCH_MAMBA` | `$BENCH_TOOLS/micromamba-<version>/bin/micromamba` | micromamba binary (installed by `env/install_micromamba.sh`, sha256-checked) |
| `BENCH_SLURM_ACCOUNT` | unset | slurm account, passed as `-A` by `env/slurm/submit_*.sh` |
| `BENCH_SLURM_PARTITION` | unset (sbatch default: `gpu`) | passed as `-p`; overrides the `#SBATCH -p` line |
| `BENCH_SLURM_QOS` | unset (sbatch default: `gpu` for build, `debug` for verify) | passed as `--qos`; overrides the `#SBATCH --qos` line |
| `BENCH_AUDIT_IGNORE` | nothing ignored | extended regex of paths under `$HOME` that the no-home audit (`bench_home_audit_check`) lists as "ignored" instead of failing, for files written by other tools in the same login session (e.g. an editor or coding agent writing under `~/.local`); the benchmark scripts themselves never write to home |
| `BENCH_ALLOW_HOME` | unset | `1` disables the check that campaign output paths are not under `$HOME` (harness) |

## Use
```bash
$BENCH_ENV_V2/bin/python script.py   # preferred for benchmark runs
source env/activate.sh        # interactive / builds: sets PATH, CONDA_PREFIX and the conda compiler variables (CC, CXX, ...)
```
Do not use `conda activate`, `conda run` or `bin/conda` (see caveats). v1 and v2 are switched via `PYTHONPATH` (R11).

## Create (reproducible, from the lock)
```bash
bash env/slurm/submit_build.sh --wait            # slurm job on a gpu-partition node (no GPU needed to build); newest lock in env/locks/
bash env/create_env.sh --from-lock env/locks/ENV-20261201-1.linux-64.explicit.txt   # same on the login host; nothing needs GPU detection
```
Options: `--force` moves an existing prefix to `<prefix>.old-<UTC>` (never deleted), `--with-gpu` (submit wrapper) adds `--gres=gpu:1`.
Another name/prefix: `BENCH_ENV_NAME=foo` or `BENCH_ENV_PREFIX=...` in the environment. Download ~3.4 GB; both the slurm job and the login host give the same 239 packages.

## Re-solve (new ENV-ID)
Edit `env/environment.yml`, then `bash env/slurm/submit_build.sh --wait -- --solve --force`. This writes
`env/locks/ENV-<UTC date>-<k>.{linux-64.explicit.txt,meta.json}`; commit them. Keep the pytorch build string pin and `cuda-version=13.4`.

## Verify
```bash
bash env/verify_login.sh                         # login host: PASS expected; cuda unavailable is expected there (check is `skip`)
bash env/slurm/submit_verify_gpu.sh --wait       # GPU node, default H100 (--gpu-type h100_90g); needs torch.cuda.is_available()==True + matmul check
```
GPU types (`--gpu-type`, also for `submit_build.sh --with-gpu`): `h100_90g` (**default: GPU benchmarks run on H100**),
`h200_140g`, `a100_80g`, `any` (type names are cluster specific; adapt `env/slurm/submit_verify_gpu.sh`). A PASS on one type does not cover the others. Both write `ENVCHK-<UTC>-<hex>.json` to `$BENCH_WORK/reports` (copy into `env/reports/` to document an env). PASS = no check with
status `fail`: python 3.14, MKL BLAS, torch 2.15.0 CUDA build + MKL, thread control, h5py round trip, toolchain, no-home variables.
`env/lasyten_smoke_build.sh` builds lasyten (Release) in `$BENCH_WORK/lasyten-smoke` and runs a tiny DMRG. It is a throwaway proof that
the env can build lasyten, **not** the campaign build (GUIDE R8/R9 still apply once `v2_main` is pinned).

## No-home rules
`env/config.sh` (sourced by every script) sets, all under `$BENCH_ROOT`: `BENCH_WORK` (default `$BENCH_ROOT/tenpyv2bench_work`)
(logs, tmp, reports, caches, smoke builds), `MAMBA_ROOT_PREFIX`, `CONDA_PKGS_DIRS=<miniconda3>/pkgs`, `PIP_CACHE_DIR`, `TMPDIR/TMP/TEMP`
(per process, removed afterwards), `XDG_CACHE_HOME`, `TORCH_HOME`, `CUDA_CACHE_PATH`, `TRITON_CACHE_DIR`, `MPLCONFIGDIR`,
`PYTHONPYCACHEPREFIX`, `PYTHONNOUSERSITE=1`. `bench_check_paths` fails if one resolves under `$HOME` or local `/tmp`.
- micromamba always runs with `--no-rc` and `HOME=$BENCH_WORK/home-sandbox` (it would otherwise read `~/.condarc`, which points to
  `/scratch`, and conda registers envs in `~/.conda/environments.txt`). What it tried to write ends up in the sandbox and is listed.
- `bench_home_audit_start/check` look for files newer than a stamp in `~/.conda ~/.condarc ~/.mamba ~/micromamba ~/.local ~/.nv ~/.triton
  ~/.config/matplotlib ~/.ipython ~/.bashrc ~/.profile` and `~/slurm-*.out`; every create/verify script runs it.
- Slurm: `--output` and `--chdir` are absolute paths under `$BENCH_WORK` (the default is the submit dir, which may be in home);
  jobs are submitted with `--export=NONE,BENCH_ENV_DIR=...`, so nothing of the login environment (e.g. `LD_PRELOAD`) leaks in.
- `config.sh` creates `$BENCH_WORK/tmp/login-<pid>` for every shell that sources it. The scripts remove it on exit (EXIT trap); in an
  interactive shell run `bench_cleanup_tmp` before leaving, or delete stale `tmp/login-*` dirs.
- `LD_PRELOAD=libgtk3-nocsd.so.0` (desktop session) makes every process on a node print `ld.so ... cannot be preloaded`; `config.sh` unsets it.

## Caveats
- **Base conda is not used.** `$BENCH_CONDA_ROOT` was a copy of another conda install: 112 scripts in its `bin/`
  (including `conda`) have a shebang into the original install, and its libmamba solver plugin is broken (the classic solver failed). Solving/creating uses a pinned, sha256-checked standalone micromamba 2.10.0 (`env/install_micromamba.sh`, installed in
  `$BENCH_TOOLS`). If base conda is needed, call `.../miniconda3/bin/python -m conda`; never `conda init`.
- **CUDA 13.4, not 12.x.** pytorch 2.15.0 `cuda129_mkl` is unsolvable here: its libcudnn needs `cuda-arch`, whose CUDA-12 builds need the
  virtual package `__cuda_arch`, which neither conda 24.11 nor micromamba 2.10 provide. The gpu-node driver 620.70.10 supports CUDA 13
  (A100/H100/H200). `CONDA_OVERRIDE_CUDA=13.4` is set because build hosts may have no GPU; the pinned build string prevents a CPU fallback.
- **CUDA dev packages are in the env** because lasyten links the same libtorch as `import torch` and the CUDA libtorch's CMake config requires
  `find_package(CUDAToolkit)`. lasyten's torch backend itself is plain C++.
- **NFS.** The env (and anything cached next to it) is on a non-home NFS filesystem: the first (cold) `import torch` + verification run is much slower than later ones,
  and cold-cache timings include NFS reads (GUIDE R6 asks for local disk). Record prefix and filesystem in result files; decide before the
  first publication campaign whether to recreate the env from the lock on local disk.
- **Building lasyten in this env needs three build settings** (all in `env/lasyten_smoke_build.sh`, tested 2026-12-01 on lasyten
  `4145d234`; a campaign R9 build must use them too, e.g. `source env/activate.sh` first):
  1. `LDFLAGS += -Wl,--no-gnu2-tls-tag`: the env's binutils 2.46 tags outputs with `GLIBC_ABI_GNU2_TLS` (glibc >= 2.42 only); without
     the flag `import lasyten` fails on the login host (glibc 2.39).
  2. `-C cmake.define.LASYTEN_LAPACKE_INCLUDE_DIR=<repo>/env/shims`: conda-forge ships no `lapacke.h` for MKL; `env/shims/lapacke.h`
     forwards to `mkl_lapacke.h`. (Installing `libopenblas` for the header would make CMake's FindBLAS pick OpenBLAS: R11.)
  3. `-C cmake.define.BLA_VENDOR=Intel10_64_dyn`: link `libmkl_rt` like numpy/torch do; the default link line
     (`libmkl_intel_thread`) fails to load with `undefined symbol: __atomic_compare_exchange`.
  Result of the smoke build: Release, 2.5 min on 8 cores, libtorch from the env, `import torch, lasyten` works, L=6 spin-1 Heisenberg DMRG
  equals exact diagonalisation (3.6e-15), L=10 `E=-12.8943532776`; one OpenMP runtime (`libomp`), MKL threading layer `intel`.
- Slurm: the `#SBATCH` lines in `env/slurm/*.sbatch` (partition `gpu`, qos `gpu` / `debug`, memory, time) are those of the original cluster. Adjust them to yours, or override from the environment, see "Environment variables". GPU jobs may wait in the queue; the build needs no GPU.
  GUIDE R26 ("slurm not used") is unchanged; this env only builds/verifies.
