"""driver.py (B3, round 4): code-agnostic driver of the U(1) benchmarks (one process = one arm, one S, one ladder, one thread count N).
Arms: v1u (tenpy 1.1.1, conserve='Sz'), v2a (tenpy v2, conserve='Sz', symmetry_backend='abelian'), v2f (symmetry_backend='fusion_tree'); both v2 arms matched (F1 + F2).
Derived from benchmarks/B2/driver.py (round 3); changes: arm -> adapter map and `adapter.configure(params, arm)`; N threads (thread check against N and the CPU set,
threading layer recorded, thread check again at the end of the ladder); G0u (adapter.u1_checks: resolved symmetry/backend, MPO w and virtual-leg charges, initial
total charge, sector-content sign calibration); per-sweep sector content per bond (`sectors`, outside the timed region) for G2u/EQ/GT and the work proxy.
The B2 adapters (adapter_v1, adapter_v2, adapter_v2m) are imported unchanged from ../B2.

Plans: EXEC_PLAN_round1_optionA.md sections 3-5 and 9.2; EXEC_PLAN_round2_v2matched.md (arm v2m: G0 enforced via the adapter hooks
g0_enforced() / level_check(), see adapter_v2m.py); EXEC_PLAN_round3_mirror.md (arm v2mm, adapter_v2mm.py; optional hook component_extras()). Started by harness/run_one.py as
    taskset -c 3 <env python> -I -B benchmarks/B2/driver.py --code v1|v2|v2m --S 0.5 --profile bench --ladder common --out <run dir> ...
Writes into --out: driver_meta.json (setup facts, G0), progress.jsonl (one flushed line per sweep and per level,
written OUTSIDE the timed region), driver_end.json (status). run_one.py assembles result.json from these files.

Timed region = exactly `engine.sweep(optimize=True, meas_E_trunc=False)` between two perf_counter_ns() calls.
"""
import argparse
import gc
import os
import resource
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.normpath(os.path.join(HERE, "..", "B2")), os.path.normpath(os.path.join(HERE, "..", "..", "harness"))]   # -I: script dir is not on sys.path
import common as C                                                                    # noqa: E402

ENV_VARS = ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_DYNAMIC", "NUMBA_NUM_THREADS", "TENPY_OPTIMIZE",
            "PYTHONHASHSEED", "PYTHONNOUSERSITE", "PYTHONDONTWRITEBYTECODE", "TMPDIR", "LASYTEN_CONFIG_FILE",
            "LASYTEN_SU_N_DATA_PATH", "B2_V2PATH", "LD_PRELOAD", "MKL_THREADING_LAYER", "MKL_CBWR", "KMP_AFFINITY",
            "PYTHONHOME", "PYTHONPATH", "MKL_VERBOSE", "HOME", "OMP_PROC_BIND", "OMP_PLACES", "KMP_BLOCKTIME", "KMP_SETTINGS"]
ADAPTERS = {"v1u": "adapter_v1u", "v2a": "adapter_v2u", "v2f": "adapter_v2u"}


class G0Abort(RuntimeError):
    """An enforced G0 condition broke during the run (dtype, adapted objects): status invalid, driver exit 3."""
    g0 = True


class GCWatch:
    """gc.callbacks: number and duration of collections (GC stays enabled, GUIDE R23)."""

    def __init__(self):
        self.n = 0
        self.t_ns = 0
        self._t0 = None
        gc.callbacks.append(self._cb)

    def _cb(self, phase, info):
        if phase == "start":
            self._t0 = time.perf_counter_ns()
        elif self._t0 is not None:
            self.t_ns += time.perf_counter_ns() - self._t0
            self.n += 1
            self._t0 = None

    def take(self):
        r = {"n": self.n, "t_ns": self.t_ns}
        self.n, self.t_ns = 0, 0
        return r


def ctx_switches():
    """(involuntary, voluntary) context switches summed over all OS threads of this process (OpenMP / MKL workers at N > 1, not only the main thread)."""
    nv = v = 0
    try:
        for t in os.listdir("/proc/self/task"):
            st = C.proc_status(f"self/task/{t}")
            nv += int(st.get("nonvoluntary_ctxt_switches", 0))
            v += int(st.get("voluntary_ctxt_switches", 0))
    except OSError:
        st = C.proc_status("self")
        return int(st.get("nonvoluntary_ctxt_switches", 0)), int(st.get("voluntary_ctxt_switches", 0))
    return nv, v


def thread_cpu():
    """utime+stime (s) of every OS thread of this process: detects work outside the main thread."""
    out = {}
    tck = os.sysconf("SC_CLK_TCK")
    for tid in os.listdir("/proc/self/task"):
        st = C.read_text(f"/proc/self/task/{tid}/stat")
        if st:
            rest = st.rsplit(")", 1)[1].split()
            comm = st[st.index("(") + 1: st.rindex(")")]
            out[tid] = {"comm": comm, "cpu_s": (int(rest[11]) + int(rest[12])) / tck}
    return out


def threadpools():
    try:
        import threadpoolctl
        return [{k: p.get(k) for k in ("user_api", "internal_api", "version", "num_threads", "threading_layer", "filepath")}
                for p in threadpoolctl.threadpool_info()]
    except Exception as exc:  # noqa: BLE001
        return [{"error": repr(exc)}]


def process_checks(expect_cpus, n_threads=1):
    pools = threadpools()
    aff = sorted(os.sched_getaffinity(0))
    torch_threads = None
    if "torch" in sys.modules:
        try:
            torch_threads = int(sys.modules["torch"].get_num_threads())
        except Exception:  # noqa: BLE001
            torch_threads = "error"
    fails = []
    if expect_cpus is not None and aff != expect_cpus:
        fails.append(f"affinity {aff} != {expect_cpus}")
    bad_pools = [f"{p.get('internal_api')}/{p.get('user_api')}={p.get('num_threads')}" for p in pools if "num_threads" in p and p.get("num_threads") != n_threads]
    if bad_pools:
        fails.append(f"threadpool(s) not at N = {n_threads} threads: {bad_pools}")
    if not any(p.get("internal_api") == "mkl" for p in pools):
        fails.append("MKL is not the BLAS (threadpoolctl)")
    if torch_threads not in (None, n_threads):
        fails.append(f"torch threads {torch_threads} != N = {n_threads}")
    env_bad = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS") if os.environ.get(k) != str(n_threads)}
    if env_bad:
        fails.append(f"thread environment variables not N = {n_threads}: {env_bad}")
    layers = sorted({str(p.get("threading_layer")) for p in pools if p.get("internal_api") == "mkl"})
    return {"N": n_threads, "affinity": aff, "threadpool_info": pools, "torch_threads": torch_threads, "mkl_threading_layers": layers,
            "os_threads": len(os.listdir("/proc/self/task")), "failures": fails}


def target_profile(L, d, D):
    return [min(D, d ** b, d ** (L - b)) for b in range(1, L)]


def build_chi_list(ladder, sched):
    chi_list, levels, s = {}, [], 0
    for k, D in enumerate(ladder):
        n_warm = sched["n_warm_first"] if k == 0 else sched["n_warm"]
        chi_list[s] = D
        levels.append({"D": D, "start_sweep": s, "n_warm": n_warm, "n_meas": sched["n_meas"]})
        s += n_warm + sched["n_meas"]
    return chi_list, levels, s


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    return None if n == 0 else (xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2]))


def engine_options(params, chi_list, D0, n_total):
    e = params["engine"]
    opts = {k: v for k, v in e.items() if k not in ("trunc_params", "lanczos_params")}
    opts["lanczos_params"] = dict(e["lanczos_params"])
    opts["trunc_params"] = dict(e["trunc_params"], chi_max=D0)
    opts["chi_list"] = dict(chi_list)
    return opts                      # no max_sweeps: run() is never called (it would be an unused option)


def run_miniature(ad, S, couplings, cfg, params):
    """Process warm-up (R22): same S and options, small L, untimed for the result (only t_warmup recorded)."""
    L = cfg["L"]
    M = ad.make_model(L, S, couplings)
    psi = ad.product_state(M, neel_indices(ad, M, L))
    chi_list = {int(k): v for k, v in cfg["chi_list"].items()}
    opts = engine_options(params, chi_list, min(chi_list.values()), cfg["n_sweeps"])
    eng = ad.make_engine(psi, M, opts)
    eng.pre_run_initialize()
    for _ in range(cfg["n_sweeps"]):
        eng.sweep(optimize=True, meas_E_trunc=False)
    return ad.chi(psi)


def neel_indices(ad, M, L):
    idx = []
    for i, site in enumerate(ad.sites(M)[:L]):
        sz = ad.sz_diag(site)
        idx.append(int(max(range(len(sz)), key=lambda j: sz[j])) if i % 2 == 0 else int(min(range(len(sz)), key=lambda j: sz[j])))
    return idx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", choices=sorted(ADAPTERS), required=True, help="arm: v1u | v2a | v2f")
    ap.add_argument("--N", type=int, default=1, help="number of threads (process_checks verify every pool == N and the affinity)")
    ap.add_argument("--S", type=float, required=True)
    ap.add_argument("--profile", choices=["bench", "dry", "g1"], default="bench",
                    help="bench: params L/ladders/schedule; dry: params['dry'] (L<=10, tiny); g1: exactness run (--L --D --n-sweeps)")
    ap.add_argument("--ladder", default="common", help="ladder name in params['ladders'] (common|v1ext) or explicit '16,32'")
    ap.add_argument("--L", type=int, help="g1 only")
    ap.add_argument("--D", type=int, help="g1 only")
    ap.add_argument("--n-sweeps", type=int, help="g1 only")
    ap.add_argument("--params", default=os.path.join(HERE, "params_round4.json"))
    ap.add_argument("--out", required=True, help="run directory (exists, empty apart from run_one files)")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--expect-cpus", default="3", help="comma list of the benchmark CPUs (exact affinity), or 'any'")
    ap.add_argument("--deadline-unix", type=float, default=None, help="skip a level whose projected end is later")
    ap.add_argument("--mem-limit-gib", type=float, default=18.0, help="skip a level whose predicted peak exceeds this")
    a = ap.parse_args()

    t_proc0 = time.perf_counter_ns()
    out = a.out
    C.assert_not_home(out, "driver output")
    prog = os.path.join(out, "progress.jsonl")
    params = C.read_json(a.params)
    expect = None if a.expect_cpus == "any" else [int(x) for x in a.expect_cpus.split(",")]
    meta = {"run_id": a.run_id, "argv": sys.argv, "N_threads": a.N, "arm": a.code, "proc_start_utc": C.utc_now(), "pid": os.getpid(),
            "python": {"executable": sys.executable, "version": sys.version, "prefix": sys.prefix,
                       "flags": {"isolated": sys.flags.isolated, "dont_write_bytecode": sys.flags.dont_write_bytecode,
                                 "hash_randomization": sys.flags.hash_randomization, "no_user_site": sys.flags.no_user_site}},
            "env_vars": {k: os.environ.get(k) for k in ENV_VARS},
            "params_file": a.params, "params_sha256": C.sha256_file(a.params), "params": params}
    if os.environ.get("LASYTEN_CONFIG_FILE") and os.path.exists(os.environ["LASYTEN_CONFIG_FILE"]):
        meta["lasyten_config"] = {"file": os.environ["LASYTEN_CONFIG_FILE"], "sha256": C.sha256_file(os.environ["LASYTEN_CONFIG_FILE"]),
                                  "content": C.read_text(os.environ["LASYTEN_CONFIG_FILE"])}
    status, flags, end = "failed", [], {}
    try:
        import numpy as np                                                         # noqa: F401  (part of t_import)
        mod = __import__(ADAPTERS[a.code])
        ad = mod.Adapter()
        ad.configure(params, a.code)
        t_imp = ad.import_code()
        meta["timings"] = {"t_import_code_ns": t_imp, "t_import_total_ns": time.perf_counter_ns() - t_proc0}
        meta["code"] = ad.code_info()
        meta["process_checks_after_import"] = process_checks(expect, a.N)

        # ---- problem set-up from the profile
        S = a.S
        d = int(round(2 * S + 1))
        couplings = params["model"]["couplings"]
        sched = dict(params["schedule"])
        comp = dict(params["components"])
        mini = params["warmup_miniature"]
        if a.profile == "bench":
            L = params["model"]["L"]
            ladder = params["ladders"][a.ladder][str(S)] if a.ladder in params["ladders"] else [int(x) for x in a.ladder.split(",")]
        elif a.profile == "dry":
            dry = params["dry"]
            L = dry["L"]
            ladder = dry["ladders"][str(S)] if a.ladder in params["ladders"] else [int(x) for x in a.ladder.split(",")]
            sched.update(dry["schedule"])
            comp.update(dry["components"])
            mini = dry["warmup_miniature"]
        else:  # g1
            L, ladder, mini = a.L, [a.D], None
            sched = {"n_warm_first": 0, "n_warm": 0, "n_meas": a.n_sweeps}
            comp = None
        if L > 10 and a.profile != "bench":
            raise SystemExit("dry/g1 profiles are limited to L <= 10")
        chi_list, levels_plan, n_total = build_chi_list(ladder, sched)
        meta["problem"] = {"profile": a.profile, "L": L, "S": S, "d": d, "ladder_name": a.ladder, "ladder": ladder,
                           "schedule": sched, "components": comp, "warmup_miniature": mini, "chi_list": chi_list,
                           "levels_plan": levels_plan, "n_sweeps_total": n_total}
        skip_exp = (params.get("skip_cost_exponent") or {}).get(a.code, ad.cost_exponent)       # r4-15: per-code step exponent of the time-budget skip check
        meta["problem"]["skip_cost_exponent"] = skip_exp                                       # recorded in driver_meta.json and result.json (problem)

        # ---- process warm-up miniature (R22)
        t0 = time.perf_counter_ns()
        if mini:
            meta["warmup_chi"] = run_miniature(ad, S, couplings, mini, params)
        meta["timings"]["t_warmup_ns"] = time.perf_counter_ns() - t0
        meta["process_checks_after_warmup"] = process_checks(expect, a.N)

        # ---- model, G0
        t0 = time.perf_counter_ns()
        M = ad.make_model(L, S, couplings)
        meta["timings"]["t_model_ns"] = time.perf_counter_ns() - t0
        mpo = ad.mpo_info(M)
        t0 = time.perf_counter_ns()
        idx = neel_indices(ad, M, L)
        psi = ad.product_state(M, idx)
        meta["timings"]["t_init_ns"] = time.perf_counter_ns() - t0
        u1_fail = []
        try:
            cal = ad.calibrate_sign(psi, L, (int(round(2 * S)), -int(round(2 * S))))          # sector-content sign from the Neel state (G0u)
        except Exception as exc:  # noqa: BLE001
            cal = {"error": repr(exc)}
            u1_fail.append(f"sector-content calibration on the Neel state failed: {exc!r}")
        e_neel, e_neel_im = ad.energy(M, psi)
        e_expect = -(L - 1) * S * S
        opts = engine_options(params, chi_list, ladder[0], n_total)
        t0 = time.perf_counter_ns()
        eng = ad.make_engine(psi, M, opts)
        eng.pre_run_initialize()
        meta["timings"]["t_engine_init_ns"] = time.perf_counter_ns() - t0
        adapt = ad.adaptations(eng, M)
        cinfo = ad.contraction_info(eng)
        g0_fail = []
        if any(c != 5 for c in mpo["chi"][1:-1]):
            g0_fail.append(f"bulk MPO chi {mpo['chi']}")
        if abs(e_neel - e_expect) > 1e-12:
            g0_fail.append(f"Neel energy {e_neel} != {e_expect}")
        g0_arm = None
        if hasattr(ad, "g0_enforced"):         # arm with enforced adaptations (v2m, v2mm): the adapter verifies them
            g0_arm, arm_fail = ad.g0_enforced(eng, M, mpo, cinfo, psi)
            g0_fail += [f"arm check: {f}" for f in arm_fail]
        elif adapt["v2_adaptations"] != "none" or not all(v for k, v in adapt.items() if k.endswith("_is_shipped") or k == "mpo_is_model_mpo"):
            g0_fail.append(f"not as shipped: {adapt}")
        u1_facts, u1f = ad.u1_checks(M, psi, mpo, L)            # G0u: resolved symmetry / backend class / MPO w and leg charges / total charge 0
        u1_fail += u1f
        g0_fail += [f"G0u: {f}" for f in u1_fail]
        for pc in ("process_checks_after_import", "process_checks_after_warmup"):
            g0_fail += [f"{pc}: {f}" for f in meta[pc]["failures"]]
        meta["G0"] = {"enforced": {"bulk_mpo_chi_5": not any(c != 5 for c in mpo["chi"][1:-1]), "neel_energy": e_neel,
                                   "neel_energy_imag": e_neel_im, "neel_energy_expected": e_expect, "adaptations": adapt,
                                   "arm_checks": g0_arm, "u1": u1_facts, "sector_calibration": cal, "N_threads": a.N},
                      "recorded": {"mpo": mpo, "mps_dtype_initial": ad.mps_dtype(psi), "contraction": cinfo,
                                   "sectors_initial": ad.sector_content(psi) if not cal.get("error") else None},
                      "failures": g0_fail, "pass": not g0_fail}
        meta["neel_indices"] = idx
        meta["engine_options_requested"] = opts
        meta["engine_options_echo"] = {k: (dict(v) if hasattr(v, "keys") else v) for k, v in getattr(eng.options, "options", {}).items()} \
            if hasattr(eng, "options") else None
        meta["v2_adaptations"] = adapt["v2_adaptations"]
        C.write_json_once(os.path.join(out, "driver_meta.json"), meta)
        if g0_fail and expect is not None:
            status = "invalid"
            raise RuntimeError(f"G0 failed: {g0_fail}")
        if g0_fail:
            flags.append("G0-fail-dry")

        # ---- ladder (timed region = eng.sweep only)
        gcw = GCWatch()
        us = eng.update_stats
        sweep_idx = 0
        prev = None
        for lv in levels_plan:
            D = lv["D"]
            peak = ad.predict_peak_bytes(L, d, D)
            if peak > a.mem_limit_gib * 2 ** 30:
                C.append_jsonl(prog, {"type": "skip", "D": D, "reason": "mem_predict", "predicted_peak_gib": peak / 2 ** 30})
                flags.append("skipped_mem_predict")
                break
            if prev is not None and a.deadline_unix is not None:
                proj = (lv["n_warm"] + lv["n_meas"]) * prev["t_med_s"] * (D / prev["D"]) ** skip_exp * 1.25 + 30
                if time.time() + proj > a.deadline_unix:
                    C.append_jsonl(prog, {"type": "skip", "D": D, "reason": "time_budget", "projected_s": proj, "skip_cost_exponent": skip_exp,
                                          "left_s": a.deadline_unix - time.time()})
                    flags.append("skipped_time_budget")
                    break
            T = target_profile(L, d, D)
            meas_t = []
            for k in range(lv["n_warm"] + lv["n_meas"]):
                measured = k >= lv["n_warm"]
                chi_before = ad.chi(psi)
                n0 = len(us["N_lanczos"])
                nv0, v0 = ctx_switches()
                gcw.take()
                tw0 = time.time() - eng.time0
                t0 = time.perf_counter_ns()
                err = eng.sweep(optimize=True, meas_E_trunc=False)
                t1 = time.perf_counter_ns()
                # ---- outside the timed region
                gcs = gcw.take()
                nv1, v1 = ctx_switches()
                tu = list(us["time"][n0:])
                t_upd = [round(b - a_, 6) for a_, b in zip([tw0] + tu[:-1], tu)]
                rec = {"type": "sweep", "D": D, "idx": sweep_idx, "k_in_level": k, "measured": measured, "t_sweep_ns": t1 - t0,
                       "utc_end": C.utc_now(), "chi_before": chi_before, "chi": ad.chi(psi),
                       "chi_max_param": eng.trunc_params["chi_max"] if hasattr(eng.trunc_params, "__getitem__") else None,
                       "E_last_update": float(us["E_total"][-1].real) if hasattr(us["E_total"][-1], "real") else float(us["E_total"][-1]),
                       "max_trunc_err": float(getattr(err, "eps", err)) if err is not None else None,
                       "n_matvec": [int(x) for x in us["N_lanczos"][n0:]], "i0": [int(x) for x in us["i0"][n0:]],
                       "t_update_s": t_upd, "gc": gcs, "rss_kb": C.proc_kb("self", "VmRSS"), "hwm_kb": C.proc_kb("self", "VmHWM"),
                       "nvcsw": nv1 - nv0, "vcsw": v1 - v0, "sectors": ad.sector_content(psi)}
                C.append_jsonl(prog, rec)
                if hasattr(ad, "level_check") and sweep_idx == 0:       # early abort: the very first sweep must keep float64 / adapted objects
                    lc, bad = ad.level_check(eng, M, psi, None)
                    C.append_jsonl(prog, {"type": "g0_check", "where": "after first sweep", "facts": lc, "failures": bad})
                    if bad:
                        raise G0Abort(f"G0 after the first sweep: {bad}")
                if measured:
                    meas_t.append((t1 - t0) / 1e9)
                sweep_idx += 1
            # ---- untimed level block
            t0 = time.perf_counter_ns()
            E, Eim = ad.energy(M, psi)
            chi_now = ad.chi(psi)
            blk = {"type": "level", "D": D, "n_warm": lv["n_warm"], "n_meas": lv["n_meas"], "target_profile": T,
                   "chi": chi_now, "E_expect": E, "E_expect_imag": Eim, "Sz_tot": ad.sz_tot(psi), "mps_dtype": ad.mps_dtype(psi),
                   "S_center": ad.entropies(psi)[L // 2 - 1]}
            if comp:
                blk["schmidt_kept"] = {str(b): ad.schmidt(psi, b) for b in comp["schmidt_bonds"] if 0 < b < L}
                ts, thdt = ad.matvec_bench(eng, L // 2 - 1, comp["matvec_reps"])
                blk["components"] = {"i0": L // 2 - 1, "t_matvec_ns": ts, "theta_dtype": thdt}
                if hasattr(ad, "component_extras"):                     # v2mm: untimed matvec equivalence to the v2m matvec
                    blk["components"].update(ad.component_extras())
                blk["contraction"] = ad.contraction_info(eng)
            bad = []
            if hasattr(ad, "level_check"):                              # G0 after every level (enforced for v2m): MPO + MPS float64, adapted objects
                blk["g0_level"], bad = ad.level_check(eng, M, psi, blk)
                blk["g0_level"]["failures"] = bad
            blk["thread_cpu"] = thread_cpu()
            blk["sectors"] = ad.sector_content(psi)
            blk["total_charge"] = ad.total_charge(psi)           # exact (G4); Sz_tot is the expectation value (stale-S, see gate.py g4)
            blk["os_threads"] = len(os.listdir("/proc/self/task"))
            blk["t_level_block_ns"] = time.perf_counter_ns() - t0
            blk["t_meas_median_s"] = median(meas_t)
            C.append_jsonl(prog, blk)
            if bad:
                raise G0Abort(f"G0 after level D={D}: {bad}")
            prev = {"D": D, "t_med_s": median(meas_t) or 0.0}
        meta_end = process_checks(expect, a.N)                    # thread check again after the ladder (pools, affinity, torch)
        end["process_checks_end"] = meta_end
        if meta_end["failures"] and expect is not None:
            flags.append("thread_check_end_failed")
        status = "ok"
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001
        end["exception"] = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-4000:]
        if status != "invalid":
            status = "invalid" if getattr(exc, "g0", False) else "failed"
    finally:
        end.update({"status": status, "flags": flags, "proc_end_utc": C.utc_now(),
                    "t_total_ns": time.perf_counter_ns() - t_proc0,
                    "ru_maxrss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "os_threads_end": len(os.listdir("/proc/self/task"))})
        C.write_json_once(os.path.join(out, "driver_end.json"), end)
    sys.exit({"ok": 0, "invalid": 3}.get(status, 4))


if __name__ == "__main__":
    main()
