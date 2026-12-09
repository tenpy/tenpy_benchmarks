#!/usr/bin/env python
"""env/verify_env.py -- verify the benchmark conda env; writes a JSON report with a unique id and UTC stamps.

Run with the env's own python (stdlib + packages of the env only):
    $BENCH_ENV_PREFIX/bin/python env/verify_env.py [--expect-gpu] [--report-dir DIR]
(env/verify_login.sh and env/slurm/verify_gpu.sbatch wrap this with config.sh and the home audit.)
Each check is {name, status: pass|fail|warn|skip, value, expected}. Exit code 1 if any check failed.
Report id: ENVCHK-<YYYYMMDDTHHMMSSZ>-<6 hex>; file <report-dir>/<id>.json (default $BENCH_WORK/reports).
Written 2026-12-01 UTC (run `condaenv`); requirements: GUIDE R10 (threads), R11 (MKL), R1 (documentation).
"""
import argparse
import datetime as dt
import json
import os
import platform
import re
import secrets
import shutil
import site
import subprocess
import sys
import tempfile
from pathlib import Path

HOME_ROOT = os.path.realpath(os.path.expanduser("~"))
DEFAULT_WORK = os.environ.get("BENCH_WORK", os.path.join(os.environ.get("BENCH_ROOT", "."), "tenpyv2bench_work"))
EXPECT_TORCH = "2.15.0"
EXPECT_PY = (3, 14)

CHECKS = []


def utc():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def add(name, status, value=None, expected=None):
    CHECKS.append({"name": name, "status": status, "value": value, "expected": expected})
    return status == "pass"


def run(cmd, env=None, timeout=120):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout + p.stderr).strip()
    except Exception as exc:  # missing binary, timeout
        return 127, f"{type(exc).__name__}: {exc}"


def under_home(path):
    return os.path.realpath(path).startswith(HOME_ROOT + "/") or os.path.realpath(path) == HOME_ROOT


# --------------------------------------------------------------------------------------------------------------------
def check_identity(report, lock_dir):
    report["hostname"] = platform.node()
    report["slurm_job_id"] = os.environ.get("SLURM_JOB_ID")
    report["slurm_job_nodelist"] = os.environ.get("SLURM_JOB_NODELIST")
    report["kernel"] = platform.release()
    report["sys_prefix"] = sys.prefix
    report["sys_version"] = sys.version
    env_id = None
    try:
        metas = sorted(lock_dir.glob("ENV-*.meta.json"))
        for m in reversed(metas):
            j = json.loads(m.read_text())
            if os.path.realpath(j.get("prefix", "")) == os.path.realpath(sys.prefix):
                env_id = j["env_id"]
                break
    except Exception as exc:
        env_id = f"error: {exc}"
    report["env_id"] = env_id
    add("env id from env/locks meta", "pass" if env_id and not str(env_id).startswith("error") else "warn", env_id,
        "a meta.json whose prefix equals sys.prefix")


def check_no_home():
    add("sys.prefix outside home", "fail" if under_home(sys.prefix) else "pass", sys.prefix, "not under " + HOME_ROOT)
    for var in ["TMPDIR", "PIP_CACHE_DIR", "CONDA_PKGS_DIRS", "XDG_CACHE_HOME", "TORCH_HOME", "CUDA_CACHE_PATH",
                "TRITON_CACHE_DIR", "MPLCONFIGDIR", "PYTHONPYCACHEPREFIX"]:
        v = os.environ.get(var)
        if not v:
            add(f"{var} set and outside home", "fail", None, "set (source env/config.sh), not under " + HOME_ROOT)
        else:
            parts = [p for p in v.split(os.pathsep) if p]
            bad = [p for p in parts if under_home(p)]
            add(f"{var} set and outside home", "fail" if bad else "pass", v, "not under " + HOME_ROOT)
    add("PYTHONNOUSERSITE set", "pass" if os.environ.get("PYTHONNOUSERSITE") else "fail",
        os.environ.get("PYTHONNOUSERSITE"), "1")
    add("site.ENABLE_USER_SITE false", "pass" if not site.ENABLE_USER_SITE else "fail", site.ENABLE_USER_SITE, False)
    add("LD_PRELOAD unset", "pass" if not os.environ.get("LD_PRELOAD") else "fail", os.environ.get("LD_PRELOAD"), "unset")


def check_python():
    ok = sys.version_info[:2] == EXPECT_PY
    add("python is 3.14", "pass" if ok else "fail", ".".join(map(str, sys.version_info[:3])), "3.14.x")


def pool_summary(pools):
    return [{"user_api": p.get("user_api"), "internal_api": p.get("internal_api"), "version": p.get("version"),
             "num_threads": p.get("num_threads"), "filepath": p.get("filepath")} for p in pools]


def loaded_libs():
    """Basenames of the shared libraries mapped into this process (Linux /proc fallback when threadpoolctl is missing)."""
    try:
        with open("/proc/self/maps") as fh:
            return sorted({os.path.basename(ln.split()[-1]) for ln in fh if ".so" in ln})
    except OSError:
        return []


def check_blas(report):
    try:
        import numpy  # noqa: F401
        import scipy.linalg  # noqa: F401
    except Exception as exc:
        add("BLAS is MKL (R11)", "fail", f"import error: {type(exc).__name__}: {exc}", "numpy, scipy importable")
        return
    for mod in ("numpy", "scipy"):
        report[f"{mod}_version"] = sys.modules[mod].__version__
    try:
        from threadpoolctl import threadpool_info
    except Exception as exc:
        # fallback so that the BLAS verdict does not depend on a missing helper package
        libs = loaded_libs()
        mkl = [x for x in libs if "mkl_rt" in x or "libmkl" in x]
        other = [x for x in libs if re.search(r"openblas|libblis|libatlas", x)]
        add("BLAS is MKL (R11)", "pass" if mkl and not other else "fail",
            {"via": "/proc/self/maps (threadpoolctl missing)", "mkl": mkl[:4], "other_blas": other}, "MKL loaded, no other BLAS")
        add("threadpoolctl importable", "fail", f"{type(exc).__name__}: {exc}", "importable (needed for the R10 runtime check)")
        return
    pools = threadpool_info()
    blas = [p for p in pools if p.get("user_api") == "blas"]
    ok = bool(blas) and all(p.get("internal_api") == "mkl" for p in blas)
    add("BLAS is MKL (R11)", "pass" if ok else "fail", pool_summary(blas), 'all user_api=="blas" pools have internal_api=="mkl"')
    report["mkl_version"] = next((p.get("version") for p in blas if p.get("internal_api") == "mkl"), None)


def check_torch(report):
    try:
        import torch
    except Exception as exc:
        for n in ("torch version is " + EXPECT_TORCH, "torch is a CUDA build", "torch has MKL"):
            add(n, "fail", f"import torch failed: {type(exc).__name__}: {exc}", "importable")
        return None
    add("torch version is " + EXPECT_TORCH, "pass" if torch.__version__.startswith(EXPECT_TORCH) else "fail",
        torch.__version__, EXPECT_TORCH + "*")
    cu = torch.version.cuda
    add("torch is a CUDA build", "pass" if (cu is not None and cu.startswith("13.")) else "fail", cu, "torch.version.cuda starts with 13.")
    add("torch has MKL", "pass" if torch.backends.mkl.is_available() else "fail", torch.backends.mkl.is_available(), True)
    try:
        report["cudnn_version"] = torch.backends.cudnn.version()
        report["torch_config_head"] = torch.__config__.show().splitlines()[:40]
    except Exception as exc:
        report["torch_config_head"] = f"error: {exc}"
    return torch


THREAD_CODE = r"""
import json, os, numpy, scipy.linalg, torch
# touch the BLAS/LAPACK paths once so that lazily loaded MKL threading layers (libmkl_*_thread) and their OpenMP runtimes appear
a = numpy.random.default_rng(0).standard_normal((96, 96)); a @ a; scipy.linalg.svd(a); torch.from_numpy(a) @ torch.from_numpy(a)
torch.linalg.svd(torch.from_numpy(a))
try:
    from threadpoolctl import threadpool_info
    pools = [[p.get("user_api"), p.get("internal_api"), p.get("num_threads"), p.get("filepath")] for p in threadpool_info()]
except ImportError:  # fallback: no per-pool counts, only the OpenMP runtimes mapped into the process
    with open("/proc/self/maps") as fh:
        libs = sorted({ln.split()[-1] for ln in fh if ".so" in ln})
    pools = [["openmp", "unknown", None, f] for f in libs if any(k in os.path.basename(f) for k in ("gomp", "libomp", "iomp"))]
print(json.dumps({"pools": pools, "torch_threads": torch.get_num_threads()}))
"""


def check_threads(report):
    omp_files = set()
    for n in (1, 2):
        env = dict(os.environ)
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
            env[k] = str(n)
        env["MKL_DYNAMIC"] = "FALSE"
        rc, out = run([sys.executable, "-c", THREAD_CODE], env=env)
        name = f"threads follow env vars = {n} (R10)"
        if rc != 0:
            add(name, "fail", out[-300:], f"all pools and torch report {n}")
            continue
        try:
            j = json.loads(out.splitlines()[-1])
        except Exception:
            add(name, "fail", out[-300:], "json")
            continue
        counts = [p[2] for p in j["pools"] if p[2] is not None]
        ok = all(c == n for c in counts) and j["torch_threads"] == n
        add(name, "pass" if ok else "fail", {"pool_threads": counts, "torch_threads": j["torch_threads"]},
            f"all {n}")
        for p in j["pools"]:
            if p[0] == "openmp":
                omp_files.add(os.path.basename(p[3] or ""))
    kinds = {re.sub(r"[.-]?\d.*$", "", f).replace(".so", "") for f in omp_files if f}
    # libgomp / libomp / libiomp5: more than one distinct runtime loaded at once is a thread-oversubscription risk
    runtimes = {k for k in kinds if re.search(r"gomp|omp|iomp", k)}
    report["openmp_runtimes"] = sorted(omp_files)
    add("single OpenMP runtime loaded", "warn" if len(runtimes) > 1 else "pass", sorted(omp_files), "one of libgomp/libomp/libiomp")


def check_gpu(torch, expect_gpu, report):
    info = {}
    if torch is not None:
        try:
            info["cuda_is_available"] = bool(torch.cuda.is_available())
            info["device_count"] = torch.cuda.device_count()
            info["names"] = [torch.cuda.get_device_name(i) for i in range(info["device_count"])]
        except Exception as exc:
            info["error"] = f"{type(exc).__name__}: {exc}"
    rc, out = run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
    info["nvidia_smi"] = out.splitlines()[:8] if rc == 0 else f"unavailable ({out[:80]})"
    report["gpu"] = info
    if not expect_gpu:
        add("GPU (not expected on this host)", "skip", info.get("cuda_is_available"), "n/a without --expect-gpu")
        return
    avail = info.get("cuda_is_available", False)
    add("torch.cuda.is_available()", "pass" if avail else "fail", info, True)
    if not avail:
        add("CUDA float64 matmul agrees with CPU", "fail", "no CUDA", "rel. diff < 1e-10")
        return
    try:
        g = torch.Generator().manual_seed(0)
        a = torch.randn(2048, 2048, dtype=torch.float64, generator=g)
        b = torch.randn(2048, 2048, dtype=torch.float64, generator=g)
        c_cpu = a @ b
        c_gpu = (a.cuda() @ b.cuda()).cpu()
        rel = float(torch.linalg.norm(c_gpu - c_cpu) / torch.linalg.norm(c_cpu))
        add("CUDA float64 matmul agrees with CPU", "pass" if rel < 1e-10 else "fail", rel, "rel. diff < 1e-10")
        report["gpu"]["matmul_device"] = torch.cuda.get_device_name(0)
        report["gpu"]["driver_line"] = (Path("/proc/driver/nvidia/version").read_text().splitlines() or [""])[0] \
            if Path("/proc/driver/nvidia/version").exists() else None
    except Exception as exc:
        add("CUDA float64 matmul agrees with CPU", "fail", f"{type(exc).__name__}: {exc}", "rel. diff < 1e-10")


def check_io():
    try:
        import h5py
        add("h5py / hdf5 versions", "pass", {"h5py": h5py.__version__, "hdf5": h5py.version.hdf5_version}, "importable")
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR") or None) as d:
            f = os.path.join(d, "t.h5")
            import numpy as np
            with h5py.File(f, "w") as h:
                h["x"] = np.arange(10.0)
            with h5py.File(f, "r") as h:
                ok = bool((h["x"][:] == np.arange(10.0)).all())
        add("HDF5 write/read round trip in TMPDIR", "pass" if ok else "fail", ok, True)
    except Exception as exc:
        add("h5py / hdf5 versions", "fail", f"{type(exc).__name__}: {exc}", "importable")
    vers = {}
    for mod in ("numpy", "scipy", "psutil", "yaml", "threadpoolctl", "pytest", "sympy", "toml"):
        try:
            m = __import__(mod)
            vers[mod] = getattr(m, "__version__", "?")
        except Exception as exc:
            vers[mod] = f"MISSING ({type(exc).__name__})"
    add("package versions (numpy scipy psutil yaml threadpoolctl pytest sympy toml)",
        "fail" if any(str(v).startswith("MISSING") for v in vers.values()) else "pass", vers, "all importable")


def check_toolchain(torch):
    pre = Path(sys.prefix)
    gxx = pre / "bin" / "x86_64-conda-linux-gnu-g++"
    nvcc = next((p for p in (pre / "bin" / "nvcc", pre / "targets/x86_64-linux/bin/nvcc") if p.exists()), None)
    tools = {
        "conda g++": [str(gxx), "--version"],
        "cmake": [str(pre / "bin" / "cmake"), "--version"],
        "ninja": [str(pre / "bin" / "ninja"), "--version"],
        "nvcc": [str(nvcc) if nvcc else str(pre / "bin" / "nvcc"), "--version"],
        "doxygen": [str(pre / "bin" / "doxygen"), "--version"],
    }
    for name, cmd in tools.items():
        rc, out = run(cmd)
        lines = out.splitlines()
        first = lines[0] if lines else ""
        if name == "nvcc" and rc == 0:
            first = next((ln for ln in lines if "release" in ln), first)
        add(f"toolchain: {name}", "pass" if rc == 0 else "fail", first[:120], "runs")
    rc, out = run([sys.executable, "-m", "nanobind", "--cmake_dir"])
    add("toolchain: nanobind cmake dir", "pass" if rc == 0 and os.path.isdir(out.strip()) else "fail", out[:120], "existing dir")
    if torch is not None:
        p = torch.utils.cmake_prefix_path
        add("toolchain: torch.utils.cmake_prefix_path exists", "pass" if os.path.isdir(p) else "fail", p, "existing dir")
    else:
        add("toolchain: torch.utils.cmake_prefix_path exists", "fail", "torch not importable", "existing dir")


# --------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--expect-gpu", action="store_true", help="require torch.cuda.is_available() and a GPU matmul check")
    ap.add_argument("--report-dir", default=None)
    a = ap.parse_args()
    work = os.environ.get("BENCH_WORK", DEFAULT_WORK)
    report_dir = Path(a.report_dir or os.path.join(work, "reports"))
    report_dir.mkdir(parents=True, exist_ok=True)
    start = utc()
    rid = "ENVCHK-" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(3)
    report = {"id": rid, "start_utc": start, "expect_gpu": a.expect_gpu}
    steps = [
        ("identity", lambda: check_identity(report, Path(__file__).resolve().parent / "locks")),
        ("no-home", check_no_home),
        ("python", check_python),
        ("blas", lambda: check_blas(report)),
    ]
    torch_holder = {}
    steps += [
        ("torch", lambda: torch_holder.update(t=check_torch(report))),
        ("threads", lambda: check_threads(report)),
        ("gpu", lambda: check_gpu(torch_holder.get("t"), a.expect_gpu, report)),
        ("io", check_io),
        ("toolchain", lambda: check_toolchain(torch_holder.get("t"))),
    ]
    for name, fn in steps:
        try:
            fn()
        except Exception as exc:  # a check must never crash the report
            add(f"{name}: internal error", "fail", f"{type(exc).__name__}: {exc}", "no exception")
    report["checks"] = CHECKS
    failed = [c for c in CHECKS if c["status"] == "fail"]
    report["result"] = "FAIL" if failed else "PASS"
    report["end_utc"] = utc()
    path = report_dir / f"{rid}.json"
    path.write_text(json.dumps(report, indent=2, default=str))
    print(f"{rid}  host={report['hostname']}  prefix={sys.prefix}  env_id={report.get('env_id')}")
    for c in CHECKS:
        v = json.dumps(c["value"], default=str)
        print(f"  [{c['status'].upper():4}] {c['name']}: {v[:110]}")
    print(f"report: {path}")
    print(report["result"] + (f" ({len(failed)} failed: " + "; ".join(c['name'] for c in failed) + ")" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
