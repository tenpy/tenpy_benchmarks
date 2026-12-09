#!/usr/bin/env python
"""env/verify_b2_env.py -- Phase B1/B2 verification of one code install (plan B2.v2 sections 11.1/11.2; run b2plan-build, 2026-12-01 UTC).

Run with the python OF THE ENV UNDER TEST, with the thread variables of plan section 7 set (env/v1/verify_v1.sh and
env/v2/verify_v2.sh do that), from a directory outside every source tree:

    verify_b2_env.py --code v1 --out env/reports/ENVCHK-v1-<UTC>-<hex>.json
    verify_b2_env.py --code v2 --out ... --tenpy-src <clone> --lasyten-site <site>

Checks (every check is recorded with status pass/fail/info and its evidence; exit 1 if any check failed):
  stack      versions + conda builds of python/numpy/scipy/MKL/BLAS/OpenMP/libgcc/libstdcxx/tbb (from conda-meta of sys.prefix)
  threads    threadpoolctl: every pool at 1 thread, MKL is the BLAS (internal_api == 'mkl'), version recorded
  mkl_used   MKL_VERBOSE=1 subprocess: DGEMM and DGESDD calls are served by MKL (numpy matmul, scipy.linalg.svd)
  code       v1: tenpy in site-packages of the env, version 1.1.1, git SHA from share/tenpy-v1-build-info.json == pin,
                 _npc_helper compiled_with_MKL == 1, ldd -> libmkl_rt inside the prefix, cython functions active after a DMRG
             v2: tenpy from the pinned clone (git HEAD == pin, tree clean), lasyten from <lasyten-site>, build_info.json
                 (Release, SHA == pin)
  smoke      tiny two-site DMRG (S=1/2 L=10, S=1 L=6), conserve=None (v2: no_symmetry/numpy) vs an independent ED; under
             MKL_VERBOSE=1 and the count of MKL DGEMM/DGESDD calls inside the DMRG. NOT a benchmark: wall times are not used.
"""
import argparse, hashlib, json, os, re, subprocess, sys, tempfile, time, glob, platform

PIN = {
    "v1_tag": "v1.1.1", "v1_sha": "f08212bc972e0a08d123209288a0941379119963",
    "v2_sha": "ff9e6c998fab48ffccca5faacd3429d9eb833eaa", "lasyten_sha": "022e8da3c213bf541683447450a4e944fb69dde4",
}
STACK = ["python", "numpy", "scipy", "mkl", "mkl-devel", "libblas", "libcblas", "liblapack", "llvm-openmp", "_openmp_mutex",
         "libgcc", "libstdcxx", "tbb", "h5py", "hdf5", "pyyaml", "psutil", "threadpoolctl", "cython"]
E0_EXACT = {1.0: -12.894560132211}      # plan section 8 / 17, L=10 S=1 open chain, independent scipy ED (2026-12-01)
CHECKS = []


def check(name, status, **evidence):
    CHECKS.append({"name": name, "status": status, **evidence})
    print(f"[{status.upper():4s}] {name}: " + json.dumps(evidence, default=str)[:600], flush=True)
    return status != "fail"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def conda_meta(name):
    out = []
    for f in glob.glob(os.path.join(sys.prefix, "conda-meta", f"{name}-[0-9]*.json")):
        j = json.load(open(f))
        if j["name"] == name:
            out.append(f'{j["version"]}={j["build"]}')
    return out[0] if len(out) == 1 else (out or None)


# ---------------------------------------------------------------------------------------------------------------------
def ed_open_heisenberg(L, S):
    """Independent ED (scipy sparse eigsh, no tenpy): lowest eigenvalue of sum S_i.S_{i+1}, open chain."""
    import numpy as np
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh
    d = int(round(2 * S + 1)); m = np.arange(S, -S - 1, -1)
    Sz = np.diag(m); Sp = np.zeros((d, d))
    for k in range(1, d):
        Sp[k - 1, k] = np.sqrt(S * (S + 1) - m[k] * (m[k] + 1))
    Sm = Sp.T
    def op(o, i):
        return sp.kron(sp.kron(sp.identity(d ** i), sp.csr_matrix(o)), sp.identity(d ** (L - i - 1)), format="csr")
    H = sp.csr_matrix((d ** L, d ** L))
    for i in range(L - 1):
        H = H + op(Sz, i) @ op(Sz, i + 1) + 0.5 * (op(Sp, i) @ op(Sm, i + 1) + op(Sm, i) @ op(Sp, i + 1))
    return float(eigsh(H, k=1, which="SA")[0][0])


def smoke(code):
    """Tiny two-site DMRG L=10 (run in the child process under MKL_VERBOSE). Returns a dict, printed as SMOKE_JSON."""
    import numpy as np
    res = {}
    # (S, L): S=1/2 L=10 and S=1 L=6 are exact with chi_max=256 and finish in about a second in both codes. S=1 L=10 is NOT used for v2:
    # at the pin a v2 S=1 sweep at chi=243 takes minutes (finding F1 of the env build, see env/diag/), the first version of this smoke hung there.
    for S, L in ((0.5, 10), (1.0, 6)):
        neel = [int(round(S + (S if i % 2 == 0 else -S))) for i in range(L)]       # index of m = +S / -S
        chi = 256
        if code == "v1":
            from tenpy.algorithms import dmrg
            from tenpy.models.spins import SpinChain
            from tenpy.networks.mps import MPS
            M = SpinChain(dict(L=L, S=S, Jx=1., Jy=1., Jz=1., bc_MPS="finite", conserve=None))
            psi = MPS.from_product_state(M.lat.mps_sites(), neel, bc="finite")
            opts = {"mixer": False, "combine": False, "max_sweeps": 40, "max_E_err": 1e-11,
                    "trunc_params": {"chi_max": chi, "svd_min": 1e-14}}
            t0 = time.perf_counter()
            eng = dmrg.TwoSiteDMRGEngine(psi, M, opts)
            E, psi = eng.run()
            res[str(S)] = {"L": L, "E": float(E), "max_chi": int(max(psi.chi)), "sweeps": int(eng.sweeps), "t_s": time.perf_counter() - t0,
                           "mpo_dtype": str(M.H_MPO.dtype), "mps_dtype": str(psi.dtype)}
        else:
            import lasyten as lasy
            from tenpy.algorithms import dmrg
            from tenpy.models.spins import SpinChain
            from tenpy.networks.mps import MPS
            M = SpinChain(dict(L=L, S=S, Jx=1., Jy=1., Jz=1., bc_MPS="finite", conserve=None,
                               symmetry_backend="no_symmetry", block_backend="numpy"))
            site = M.lattice.unit_cell[0]
            assert site.backend == lasy.get_backend("no_symmetry", "numpy"), site.backend
            psi = MPS.from_product_state(M.lattice.mps_sites(), neel, bc="finite", unit_cell_width=M.lattice.mps_unit_cell_width)
            opts = {"mixer": False, "combine": False, "max_sweeps": 40, "max_E_err": 1e-11,
                    "trunc_params": {"chi_max": chi, "svd_min": 1e-14}}
            t0 = time.perf_counter()
            eng = dmrg.TwoSiteDMRGEngine(psi, M, opts)
            E, psi = eng.run() if hasattr(eng, "run") else (None, None)
            res[str(S)] = {"L": L, "E": float(E), "max_chi": int(max(psi.chi)), "sweeps": int(getattr(eng, "sweeps", -1)),
                           "t_s": time.perf_counter() - t0, "backend": str(site.backend),
                           "mpo_dtype": str(M.H_MPO.dtype), "mps_dtype": str(psi.dtype)}
        res[str(S)]["E_ed"] = ed_open_heisenberg(L, S)
        res[str(S)]["E0_plan_L10_S1"] = E0_EXACT.get(S) if L == 10 else None
    if code == "v1":
        import tenpy.tools.optimization as opt
        res["have_cython_functions"] = opt.have_cython_functions
        res["compiled_with_MKL_runtime"] = opt.compiled_with_MKL
        res["bottleneck"] = None if opt.bottleneck is None else opt.bottleneck.__version__
    print("SMOKE_JSON " + json.dumps(res))


# ---------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", choices=["v1", "v2"], required=True)
    ap.add_argument("--out")
    ap.add_argument("--tenpy-src"); ap.add_argument("--lasyten-site")
    ap.add_argument("--child-smoke", action="store_true")
    a = ap.parse_args()
    if a.child_smoke:
        smoke(a.code); return
    code = a.code
    t_start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    env = {k: os.environ.get(k) for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_DYNAMIC", "NUMBA_NUM_THREADS",
                                          "TENPY_OPTIMIZE", "PYTHONHASHSEED", "PYTHONNOUSERSITE", "PYTHONPATH", "LD_PRELOAD",
                                          "MKL_THREADING_LAYER", "MKL_CBWR", "KMP_AFFINITY", "LASYTEN_CONFIG_FILE", "TMPDIR"]}
    print(f"python {sys.version.split()[0]} at {sys.executable}; prefix {sys.prefix}")
    check("env_vars", "info", **env)
    check("prefix", "pass" if f"envs/tenpy{code}bench" in sys.prefix else "fail", prefix=sys.prefix)

    # ---- stack
    stack = {n: conda_meta(n) for n in STACK}
    import numpy, scipy
    check("stack", "pass" if all(stack.values()) else "fail", conda=stack, numpy=numpy.__version__, scipy=scipy.__version__,
          python=platform.python_version(), implementation=platform.python_implementation(), build=platform.python_build())
    cfg = {}
    try:
        c = numpy.__config__.CONFIG
        cfg["numpy_blas"] = {k: c["Build Dependencies"]["blas"].get(k) for k in ("name", "version", "pc file directory")}
        cfg["numpy_lapack"] = c["Build Dependencies"]["lapack"].get("name")
        cfg["scipy_blas"] = scipy.__config__.CONFIG["Build Dependencies"]["blas"].get("name")
    except Exception as exc:
        cfg["error"] = repr(exc)
    check("numpy_scipy_build_config", "info", **cfg)

    # ---- threads (threadpoolctl): MKL is the BLAS, every pool at 1 thread
    import threadpoolctl
    import numpy as np
    np.random.rand(50, 50) @ np.random.rand(50, 50)
    import scipy.linalg
    scipy.linalg.svd(np.random.rand(30, 30))
    pools = threadpoolctl.threadpool_info()
    blas = [p for p in pools if p.get("user_api") == "blas"]
    ok = bool(blas) and all(p["internal_api"] == "mkl" for p in blas) and all(p["num_threads"] == 1 for p in pools)
    check("threadpools", "pass" if ok else "fail", pools=[{k: p.get(k) for k in ("user_api", "internal_api", "version", "num_threads", "threading_layer", "filepath")} for p in pools])
    if code == "v2" and "torch" in sys.modules:
        check("torch_threads", "pass" if sys.modules["torch"].get_num_threads() == 1 else "fail", n=sys.modules["torch"].get_num_threads())

    # ---- MKL really used (MKL_VERBOSE)
    snippet = ("import numpy as np, scipy.linalg as sl; a=np.random.rand(300,300); b=a@a; u=sl.svd(a); "
               "import tenpy.linalg.np_conserved as npc" if code == "v1" else
               "import numpy as np, scipy.linalg as sl; a=np.random.rand(300,300); b=a@a; u=sl.svd(a)")
    child_env = dict(os.environ, MKL_VERBOSE="1")
    r = subprocess.run([sys.executable, "-c", snippet], capture_output=True, text=True, env=child_env, cwd=tempfile.gettempdir())
    mv = [l for l in r.stdout.splitlines() if l.startswith("MKL_VERBOSE")]
    gemm = [l for l in mv if "DGEMM" in l]; svd = [l for l in mv if "DGESDD" in l]
    ver = next((l for l in mv if "oneMKL" in l or "Intel(R) MKL" in l), mv[0] if mv else None)
    check("mkl_used_numpy_scipy", "pass" if gemm and svd else "fail", n_mkl_lines=len(mv), n_dgemm=len(gemm), n_dgesdd=len(svd),
          first_line=(ver or "")[:200], dgemm_example=(gemm[0][:200] if gemm else None), dgesdd_example=(svd[0][:200] if svd else None))

    # ---- code identity
    if code == "v1":
        import tenpy
        from tenpy import version as tv
        tfile = os.path.realpath(tenpy.__file__)
        bi = json.load(open(os.path.join(sys.prefix, "share", "tenpy-v1-build-info.json")))
        check("tenpy_v1_identity", "pass" if tfile.startswith(os.path.realpath(sys.prefix) + "/lib/") and tv.full_version == "1.1.1"
              and bi["git_sha"] == PIN["v1_sha"] and tv.released else "fail",
              tenpy_file=tfile, version=tv.version, full_version=tv.full_version, released=tv.released, build_info=bi)
        from tenpy.linalg import _npc_helper
        so = _npc_helper.__file__
        ld = subprocess.run(["ldd", so], capture_output=True, text=True).stdout
        mkl_lines = [l.strip() for l in ld.splitlines() if re.search(r"mkl_rt|iomp5|libomp", l)]
        ok = (_npc_helper.compiled_with_MKL == 1 and "not found" not in ld and any("libmkl_rt" in l for l in mkl_lines)
              and all(sys.prefix in l or os.path.realpath(sys.prefix) in l for l in mkl_lines))
        check("npc_helper_mkl", "pass" if ok else "fail", compiled_with_MKL=_npc_helper.compiled_with_MKL, so=so, so_sha256=sha256(so),
              ldd_mkl_omp=mkl_lines, ldd_not_found="not found" in ld)
    else:
        src, site = os.path.realpath(a.tenpy_src), os.path.realpath(a.lasyten_site)
        import tenpy, lasyten
        from tenpy import version as tv
        tfile, lfile = os.path.realpath(tenpy.__file__), os.path.realpath(lasyten.__file__)
        head = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", src, "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        check("tenpy_v2_identity", "pass" if tfile.startswith(src + "/") and head == PIN["v2_sha"] and not dirty else "fail",
              tenpy_file=tfile, git_head=head, tree_clean=not dirty, version=tv.version, git_revision_reported=tv.git_revision,
              full_version=tv.full_version)
        bi = json.load(open(os.path.join(site, "build_info.json")))
        check("lasyten_identity", "pass" if lfile.startswith(site + "/") and bi.get("lasyten_sha") == PIN["lasyten_sha"]
              and bi.get("CMAKE_BUILD_TYPE") == "Release" else "fail", lasyten_file=lfile, build_info=bi)
        import torch
        so = bi.get("so_path") or next(iter(glob.glob(os.path.join(site, "lasyten", "_core*.so"))), None)
        ld = subprocess.run(["ldd", so], capture_output=True, text=True).stdout
        pref = os.path.realpath(sys.prefix)
        libs = [l.strip() for l in ld.splitlines() if re.search(r"torch|c10|mkl|lapack|omp", l)]
        ok = "not found" not in ld and all(("=> " + sys.prefix in l) or ("=> " + pref in l) for l in libs)
        check("lasyten_so_ldd", "pass" if ok else "fail", so=so, so_sha256=sha256(so), libs=libs, ldd_not_found="not found" in ld, torch=torch.__version__)

    # ---- smoke (child process under MKL_VERBOSE, stdout to a temp file: only the counts are kept)
    with tempfile.TemporaryDirectory() as td:
        outf = os.path.join(td, "smoke.out")
        with open(outf, "w") as fo:
            try:
                r = subprocess.run([sys.executable, os.path.abspath(__file__), "--code", code, "--child-smoke"], stdout=fo, stderr=subprocess.PIPE,
                                   text=True, env=dict(os.environ, MKL_VERBOSE="1"), cwd=td, timeout=300)   # a smoke must take seconds; never hang
            except subprocess.TimeoutExpired as exc:
                r = subprocess.CompletedProcess(exc.cmd, -9, "", f"smoke timed out after {exc.timeout} s")
        n_gemm = n_svd = n_mkl = 0; payload = None
        for line in open(outf, errors="replace"):
            if line.startswith("SMOKE_JSON "):
                payload = json.loads(line[len("SMOKE_JSON "):])
            elif line.startswith("MKL_VERBOSE"):
                n_mkl += 1; n_gemm += ("GEMM(" in line); n_svd += ("GESDD(" in line)
    if r.returncode != 0 or payload is None:
        check("smoke_dmrg", "fail", rc=r.returncode, stderr_tail=r.stderr[-800:])
    else:
        errs = {s: abs(payload[s]["E"] - payload[s]["E_ed"]) for s in ("0.5", "1.0")}
        ref1 = None
        ok = all(e < 1e-8 for e in errs.values()) and n_gemm > 0 and n_svd > 0
        if code == "v1":
            ok = ok and payload["have_cython_functions"] is True and payload["compiled_with_MKL_runtime"] in (1, True)
        check("smoke_dmrg", "pass" if ok else "fail", result=payload, abs_err_vs_independent_ED=errs,
              mkl_verbose_lines=n_mkl, mkl_gemm_calls_any_dtype=n_gemm, mkl_gesdd_calls_any_dtype=n_svd, note="smoke only, timings not meaningful")
    status = "PASS" if all(c["status"] != "fail" for c in CHECKS) else "FAIL"
    report = {"schema": "b2-envchk/1", "code": code, "status": status, "start_utc": t_start,
              "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": platform.node(), "python": sys.executable,
              "pin": PIN, "checks": CHECKS}
    if a.out:
        json.dump(report, open(a.out, "w"), indent=1, default=str)
        print("report:", a.out)
    print("RESULT:", status)
    sys.exit(0 if status == "PASS" else 1)


if __name__ == "__main__":
    main()
