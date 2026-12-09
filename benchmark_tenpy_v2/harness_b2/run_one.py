"""run_one.py: one benchmark run of B2 (rounds 1-3) = idle gate -> driver (pinned, clean env) under a 1 Hz monitor -> result.json.

Plans: local plan EXEC_PLAN_round1_optionA.md sections 6, 8, 9.4; EXEC_PLAN_round2_v2matched.md, EXEC_PLAN_round3_mirror.md. Normally called by campaign.py; usable alone, e.g. a dry run:
  python -I -B harness/run_one.py --code v2m --S 0.5 --profile dry --campaign-id DRY-x --results-dir <dir> --gate-mode record --gate-window 2

Monitor (1 Hz, this process on CPU 0): CPU 3/11/total busy, CPU 3 frequency, package temperature, swap activity,
RSS of the driver tree, MemAvailable; top foreign processes every 10 s. Kills the driver's process group on
timeout (SIGTERM, SIGKILL after 60 s), RSS > --mem-kill-gib or MemAvailable < --mem-floor-gib (SIGTERM, SIGKILL after 10 s).
Run dir on local scratch ($BENCH_SCRATCH); copied to --results-dir/<run_id>/ at the end (never under home).
"""
import argparse
import os
import shutil
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE]
import common as C    # noqa: E402
import machine as Mh  # noqa: E402

SCHEMA = "b2nosym-result/2"


def build_env(cfg, code, rundir):
    env = dict(cfg["process_env"])
    tmp = os.path.join(rundir, "tmp")
    home = os.path.join(rundir, "home-sandbox")
    os.makedirs(tmp, exist_ok=True)
    os.makedirs(home, exist_ok=True)
    env.update({"TMPDIR": tmp, "TMP": tmp, "TEMP": tmp, "HOME": home, "XDG_CACHE_HOME": tmp, "MPLCONFIGDIR": tmp,
                "TORCH_HOME": tmp, "LASYTEN_CONFIG_FILE": os.path.join(REPO, cfg["lasyten_config"]),
                "LASYTEN_SU_N_DATA_PATH": os.path.join(tmp, "no-su-n-data")})
    if cfg["codes"][code]["v2path"]:
        env["B2_V2PATH"] = ":".join(cfg["codes"][code]["v2path"])
    return env


class Terminated(Exception):
    """SIGTERM from campaign.py (itself stopped by the owner): kill the driver group, keep what was measured."""


def _on_term(signum, frame):
    raise Terminated(f"signal {signum}")


def parse_thresholds(items):
    """['swap_pages_max=64', ...] -> {'swap_pages_max': 64.0}; keys must exist in machine.DEFAULT_THRESHOLDS."""
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        if k not in Mh.DEFAULT_THRESHOLDS:
            raise SystemExit(f"unknown gate threshold {k!r}; known: {sorted(Mh.DEFAULT_THRESHOLDS)}")
        out[k] = float(v)
    return out


def gate_with_wait(mode, window, max_wait, retry_every=60.0, thresholds=None, results_path=None):
    """enforce: retry until pass or max_wait, then run anyway with flag gate_warn. record: one window, never blocks."""
    t0 = time.time()
    attempts = 0
    while True:
        g = Mh.idle_gate(window, thresholds, results_path=results_path)
        attempts += 1
        if g["pass"] or mode == "record" or time.time() - t0 + retry_every + window > max_wait:
            g["attempts"] = attempts
            g["waited_s"] = round(time.time() - t0, 1)
            g["mode"] = mode
            return g
        time.sleep(retry_every)


def kill_group(proc, grace):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:       # uninterruptible sleep (e.g. a stalled NFS read): do not hang the campaign
            print(f"WARNING: driver pid {proc.pid} did not die within 60 s of SIGKILL", file=sys.stderr, flush=True)


def monitor(proc, a, cfg, samples_path):
    """1 Hz loop until the driver exits. Returns (reason, summary)."""
    bench, sib = cfg["bench_cpu"], cfg["sibling_cpu"]
    t_start = time.time()
    thr0 = {c: C.throttle_count(c) for c in (bench, sib)}
    sw0 = C.vmstat()
    prev_t, prev_p = C.cpu_times(), C.process_table()
    peak_rss = 0
    reason = None
    n = 0
    acc = {"cpu_bench": 0.0, "cpu_sib": 0.0, "foreign": 0.0, "n": 0, "freq": [], "temp": []}
    buf = []
    while proc.poll() is None:
        time.sleep(1.0)
        n += 1
        now_t = C.cpu_times()
        tree = C.proc_tree(proc.pid)
        rss = sum((C.proc_kb(p, "VmRSS") or 0) for p in tree)
        peak_rss = max(peak_rss, rss)
        mem_av = C.meminfo().get("MemAvailable", 0)
        s = {"t": round(time.time() - t_start, 2), "cpu_bench": round(C.busy_fraction(prev_t, now_t, f"cpu{bench}"), 3),
             "cpu_sib": round(C.busy_fraction(prev_t, now_t, f"cpu{sib}"), 3),
             "busy_all": round(C.busy_fraction(prev_t, now_t, "cpu") * Mh.NCPU, 3),
             "freq_khz": C.cpu_freq_khz(bench), "temp_c": C.coretemp_package_c(), "rss_kb": rss, "mem_avail_kb": mem_av}
        s["foreign_busy"] = round(max(0.0, s["busy_all"] - s["cpu_bench"] - 0.02), 3)   # 0.02 ~ this monitor
        if n % 10 == 0:
            now_p = C.process_table()
            excl = set(tree) | set(C.proc_tree(os.getpid()))
            top = sorted(((now_p[p][3] - prev_p[p][3], now_p[p][1], p) for p in now_p if p in prev_p and p not in excl), reverse=True)[:5]
            s["top_foreign"] = [{"pid": p, "comm": c, "cpu": round(j / Mh.CLK_TCK / 10, 3)} for j, c, p in top if j > 0]
            prev_p = now_p
        prev_t = now_t
        buf.append(s)
        acc["cpu_bench"] += s["cpu_bench"]; acc["cpu_sib"] += s["cpu_sib"]; acc["foreign"] += s["foreign_busy"]; acc["n"] += 1
        if s["freq_khz"]:
            acc["freq"].append(s["freq_khz"])
        if s["temp_c"] is not None:
            acc["temp"].append(s["temp_c"])
        if len(buf) >= 60:
            for x in buf:
                C.append_jsonl(samples_path, x)
            buf = []
        if time.time() - t_start > a.timeout_s:
            reason = "timeout"
            kill_group(proc, 60)
        elif rss > a.mem_kill_gib * 2 ** 20:
            reason = "killed_mem_rss"
            kill_group(proc, 10)
        elif mem_av < a.mem_floor_gib * 2 ** 20:
            reason = "killed_mem_available"
            kill_group(proc, 10)
    for x in buf:
        C.append_jsonl(samples_path, x)
    k = max(acc["n"], 1)
    sw1 = C.vmstat()
    thr1 = {c: C.throttle_count(c) for c in (bench, sib)}
    summ = {"n_samples": acc["n"], "mean_cpu_bench_busy": round(acc["cpu_bench"] / k, 4), "mean_cpu_sibling_busy": round(acc["cpu_sib"] / k, 4),
            "mean_foreign_busy_cpus": round(acc["foreign"] / k, 4),
            "freq_khz_cpu_bench": {"min": min(acc["freq"]), "max": max(acc["freq"]), "mean": sum(acc["freq"]) // len(acc["freq"])} if acc["freq"] else None,
            "temp_c": {"min": min(acc["temp"]), "max": max(acc["temp"])} if acc["temp"] else None,
            "swap_delta": {k_: sw1.get(k_, 0) - sw0.get(k_, 0) for k_ in sw1},
            "throttle_delta": {str(c): (None if thr0[c] is None or thr1[c] is None else thr1[c] - thr0[c]) for c in thr0},
            "peak_rss_tree_kb": peak_rss, "wall_s": round(time.time() - t_start, 2)}
    return reason, summ


def acceptance(summ, levels, wall_s, preempt_per_s=1.0):
    """-> (flags, preemption rate per second in the measured sweeps). preempt_per_s: round-1 default 1.0 (fired on 20/20 runs);
    round 2 takes 20.0 from the config (acceptance.preemption_per_s)."""
    flags = []
    if summ["mean_cpu_sibling_busy"] > 0.05:
        flags.append("noisy:sibling_busy")
    if summ["mean_foreign_busy_cpus"] > 1.0:
        flags.append("noisy:foreign_busy")
    if any(v != 0 for v in summ["swap_delta"].values()):
        flags.append("noisy:swap_activity")
    if any(v for v in summ["throttle_delta"].values() if v):
        flags.append("noisy:throttle")
    sweeps = [s for lv in levels for s in lv.get("sweeps", []) if s.get("measured")]
    t = sum(s["t_sweep_ns"] for s in sweeps) / 1e9
    nv = sum(s.get("nvcsw", 0) for s in sweeps)
    rate = nv / t if t > 0 else None
    if rate is not None and rate > preempt_per_s:
        flags.append("noisy:preemption")
    return flags, rate


def plateau(levels):
    """Mark each complete level plateau True/False (EXEC_PLAN section 4)."""
    for lv in levels:
        if not lv.get("complete"):
            lv["plateau"] = False
            continue
        T = lv["target_profile"]
        D = lv["D"]
        meas = [s for s in lv["sweeps"] if s["measured"]]
        central = [i for i, t in enumerate(T) if t == D]
        ok = bool(meas) and all(s["chi_before"] == s["chi"] for s in meas) and all(s["chi"] == meas[0]["chi"] for s in meas)
        ok = ok and all(meas[0]["chi"][i] == D for i in central)
        lv["plateau"] = ok
        lv["edge_below_target"] = [i + 1 for i, (c, t) in enumerate(zip(meas[0]["chi"], T)) if c < t] if meas else None
        lv["t_meas_s"] = [s["t_sweep_ns"] / 1e9 for s in meas]
    return levels


def publish(rundir, results, run_id):
    """Copy the run dir to <results>/<run_id> ATOMICALLY (copy to .partial, then rename): a hard kill in between leaves no
    half-copied run dir that a campaign resume could mistake for a finished run. A .partial dir is ignored by resume."""
    dest, part = os.path.join(results, run_id), os.path.join(results, run_id + ".partial")
    shutil.rmtree(part, ignore_errors=True)
    shutil.copytree(rundir, part)
    os.rename(part, dest)
    return dest


def finish_skipped(a, rundir, results, run_id, ident, status, why):
    """No driver was started: write a minimal result.json, copy the run dir, exit 2."""
    C.write_json_once(os.path.join(rundir, "result.json"), {
        "schema": SCHEMA, "identity": dict(ident, status=status, flags=[], driver_rc=None),
        "time": {"host": os.uname().nodename, "proc_start_utc": None, "proc_end_utc": None, "timeout_s": a.timeout_s},
        "machine": {"gate_pre": C.read_json(os.path.join(rundir, "gate_pre.json")), "sampler_summary": {"wall_s": 0.0}},
        "levels": [], "notes": why})
    for sub in ("tmp", "home-sandbox"):
        shutil.rmtree(os.path.join(rundir, sub), ignore_errors=True)
    publish(rundir, results, run_id)
    print(f"{run_id} status={status} ({why})")
    sys.exit(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", choices=["v1", "v2", "v2m", "v2mm"], required=True)
    ap.add_argument("--S", type=float, required=True)
    ap.add_argument("--profile", choices=["bench", "dry", "g1"], default="bench")
    ap.add_argument("--ladder", default="common")
    ap.add_argument("--arm", default=None, help="label: common | v1ext | g1 | dry (default from ladder/profile)")
    ap.add_argument("--L", type=int); ap.add_argument("--D", type=int); ap.add_argument("--n-sweeps", type=int)
    ap.add_argument("--config", default=os.path.join(REPO, "benchmarks", "B2", "round3_config.json"))
    ap.add_argument("--params", default=os.path.join(REPO, "benchmarks", "B2", "params_round3.json"))
    ap.add_argument("--campaign-id", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--round", type=int, default=0); ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--spec-key", default=None, help="stable key of the matrix entry (campaign resume matches runs by it)")
    ap.add_argument("--attempt", type=int, default=1)
    ap.add_argument("--timeout-s", type=float, default=900)
    ap.add_argument("--mem-kill-gib", type=float, default=None); ap.add_argument("--mem-floor-gib", type=float, default=None)
    ap.add_argument("--workdir", default=None); ap.add_argument("--results-dir", required=True)
    ap.add_argument("--gate-mode", choices=["enforce", "record"], default="enforce")
    ap.add_argument("--gate-window", type=float, default=30.0); ap.add_argument("--gate-max-wait-s", type=float, default=1800.0)
    ap.add_argument("--no-pin", action="store_true", help="dry runs only: no taskset, affinity not enforced")
    ap.add_argument("--harness-state", default=None, help="JSON file written by campaign.py (git SHA etc.)")
    ap.add_argument("--not-after-unix", type=float, default=None,
                    help="after the idle gate: do not start the driver if now + timeout is later (status skipped_not_after)")
    ap.add_argument("--gate-threshold", action="append", default=[], metavar="KEY=VALUE",
                    help="override one idle-gate threshold (machine.DEFAULT_THRESHOLDS), e.g. swap_pages_max=64; recorded in gate_pre.json")
    a = ap.parse_args()
    gate_th = parse_thresholds(a.gate_threshold)
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGHUP, _on_term)

    cfg = C.read_config(a.config)
    a.mem_kill_gib = a.mem_kill_gib or cfg["mem_kill_gib"]
    a.mem_floor_gib = a.mem_floor_gib or cfg["mem_floor_gib"]
    workdir = C.assert_not_home(a.workdir or cfg["workdir"], "workdir")
    results = C.assert_not_home(a.results_dir, "results dir")
    run_id = a.run_id or C.new_id("R-B2")
    rundir = os.path.join(workdir, run_id)
    os.makedirs(rundir)
    os.makedirs(results, exist_ok=True)
    if not a.no_pin:
        os.sched_setaffinity(0, {cfg["harness_cpu"]})
    arm = a.arm or (a.profile if a.profile != "bench" else a.ladder)
    ident = {"run_id": run_id, "benchmark": "B2", "plan": cfg["plan"], "guide": cfg["guide"], "campaign": a.campaign_id,
             "tier": cfg["tier"] if a.profile == "bench" else f"{cfg['tier']}-{a.profile}", "pin": cfg["pin_id"],
             "round": a.round, "slot": a.slot, "spec_key": a.spec_key, "attempt": a.attempt, "arm": arm, "code": a.code, "S": a.S}
    C.write_json_once(os.path.join(rundir, "run_spec.json"), {"identity": ident, "argv": sys.argv, "utc": C.utc_now()})

    # ---- pre gate
    try:
        gpre = gate_with_wait(a.gate_mode, a.gate_window, a.gate_max_wait_s, thresholds=gate_th, results_path=cfg.get('disk', {}).get('results_path'))
    except Terminated:
        gpre = {"pass": False, "failures": ["terminated during the idle gate"]}
        C.write_json_once(os.path.join(rundir, "gate_pre.json"), gpre)
        finish_skipped(a, rundir, results, run_id, ident, "interrupted", "SIGTERM during the idle gate")
    C.write_json_once(os.path.join(rundir, "gate_pre.json"), gpre)
    flags = [] if gpre["pass"] else ["gate_warn"]
    if a.not_after_unix is not None and time.time() + a.timeout_s > a.not_after_unix:
        finish_skipped(a, rundir, results, run_id, ident, "skipped_not_after",
                       f"after the idle gate ({gpre.get('waited_s')} s) now + timeout {a.timeout_s} s is past --not-after")

    # ---- driver
    env = build_env(cfg, a.code, rundir)
    py = cfg["codes"][a.code]["python"]
    drv = os.path.join(REPO, "benchmarks", "B2", "driver.py")
    t_start = time.time()
    dargs = [py, "-I", "-B", drv, "--code", a.code, "--S", str(a.S), "--profile", a.profile, "--ladder", a.ladder,
             "--params", a.params, "--out", rundir, "--run-id", run_id, "--deadline-unix", str(t_start + a.timeout_s - 60),
             "--mem-limit-gib", str(cfg["driver_mem_limit_gib"]), "--expect-cpus", "any" if a.no_pin else str(cfg["bench_cpu"])]
    if a.profile == "g1":
        dargs += ["--L", str(a.L), "--D", str(a.D), "--n-sweeps", str(a.n_sweeps)]
    cmd = dargs if a.no_pin else ["taskset", "-c", str(cfg["bench_cpu"])] + dargs
    proc_start = C.utc_now()
    with open(os.path.join(rundir, "stdout.log"), "w") as fo, open(os.path.join(rundir, "stderr.log"), "w") as fe:
        proc = subprocess.Popen(cmd, stdout=fo, stderr=fe, env=env, cwd=os.path.join(rundir, "tmp"), start_new_session=True)
        try:
            reason, summ = monitor(proc, a, cfg, os.path.join(rundir, "sampler.jsonl"))
        except Terminated:
            kill_group(proc, 10)                 # never leave an orphan driver on CPU 3
            reason, summ = "interrupted", {"n_samples": 0, "mean_cpu_bench_busy": 0.0, "mean_cpu_sibling_busy": 0.0,
                                           "mean_foreign_busy_cpus": 0.0, "swap_delta": {}, "throttle_delta": {},
                                           "peak_rss_tree_kb": None, "wall_s": round(time.time() - t_start, 2),
                                           "note": "SIGTERM: driver group killed, sampler summary not computed"}
        except BaseException:
            kill_group(proc, 10)
            raise
    signal.signal(signal.SIGTERM, signal.SIG_IGN)   # finish writing result.json even if a second SIGTERM arrives
    rc = proc.returncode
    proc_end = C.utc_now()

    # ---- post gate (short, record only)
    gpost = Mh.idle_gate(min(a.gate_window, 10.0), results_path=cfg.get('disk', {}).get('results_path'))
    C.write_json_once(os.path.join(rundir, "gate_post.json"), gpost)

    # ---- assemble result.json
    meta = C.read_json(os.path.join(rundir, "driver_meta.json")) if os.path.exists(os.path.join(rundir, "driver_meta.json")) else {}
    end = C.read_json(os.path.join(rundir, "driver_end.json")) if os.path.exists(os.path.join(rundir, "driver_end.json")) else {}
    levels = plateau(C.assemble_levels(C.read_jsonl(os.path.join(rundir, "progress.jsonl"))))
    status = reason or end.get("status") or ("failed" if rc else "ok")
    flags += end.get("flags", [])
    acc_flags, preempt_rate = acceptance(summ, levels, summ["wall_s"], cfg.get("acceptance", {}).get("preemption_per_s", 1.0))
    flags += acc_flags
    if a.profile != "g1" and any(lv.get("complete") and not lv.get("plateau") for lv in levels):
        flags.append("not-plateau")
    timed = [s for lv in levels for s in lv.get("sweeps", [])]
    g4_tol = (meta.get("params") or {}).get("g4", {}).get("Sz_tot_abs", 1e-8)
    g4 = [{"D": lv["D"], "Sz_tot": lv.get("Sz_tot"), "pass": lv.get("Sz_tot") is not None and abs(lv["Sz_tot"]) <= g4_tol}
          for lv in levels if lv.get("complete")]
    # G4 is record-only (per-level pass in gates.G4, no run flag): without symmetry, truncation does not conserve Sz exactly,
    # so |Sz_tot| > 1e-8 is expected at small D (dry runs: up to 1e-2 at S = 1, identical in v1 and v2).
    hs = C.read_json(a.harness_state) if a.harness_state else {"git": C.git_state(REPO)}
    res = {
        "schema": SCHEMA,
        "identity": dict(ident, status=status, flags=sorted(set(flags)), driver_rc=rc),
        "time": {"host": os.uname().nodename, "proc_start_utc": proc_start, "proc_end_utc": proc_end,
                 "timed_first_sweep_end_utc": timed[0]["utc_end"] if timed else None,
                 "timed_last_sweep_end_utc": timed[-1]["utc_end"] if timed else None, "timeout_s": a.timeout_s},
        "code": dict(meta.get("code", {}), v2_adaptations=meta.get("v2_adaptations"),
                     contraction=meta.get("G0", {}).get("recorded", {}).get("contraction"),
                     lasyten_config=meta.get("lasyten_config")),
        "v2_adaptations": meta.get("v2_adaptations"),
        "problem": dict(meta.get("problem", {}), params_sha256=meta.get("params_sha256"), params=meta.get("params"),
                        initial_state="neel", neel_indices=meta.get("neel_indices"),
                        engine_options_requested=meta.get("engine_options_requested"),
                        engine_options_echo=meta.get("engine_options_echo")),
        "environment": {"env_id": cfg["codes"][a.code]["env_id"], "python": meta.get("python"), "env_vars": meta.get("env_vars"),
                        "command": cmd, "process_checks_after_import": meta.get("process_checks_after_import"),
                        "process_checks_after_warmup": meta.get("process_checks_after_warmup"), "concurrent": False},
        "harness": hs,
        "machine": {"gate_pre": gpre, "gate_post": gpost, "sampler_summary": summ, "ru_maxrss_kb": end.get("ru_maxrss_kb"),
                    "preemption_per_s": preempt_rate, "preemption_threshold_per_s": cfg.get("acceptance", {}).get("preemption_per_s", 1.0)},
        "timings": dict(meta.get("timings", {}), t_total_ns=end.get("t_total_ns")),
        "levels": levels,
        "gates": {"G0": meta.get("G0"), "G4": g4},
        "driver_exception": end.get("exception"),
        "notes": "",
    }
    C.write_json_once(os.path.join(rundir, "result.json"), res)
    shutil.rmtree(os.path.join(rundir, "tmp"), ignore_errors=True)
    shutil.rmtree(os.path.join(rundir, "home-sandbox"), ignore_errors=True)
    dest = publish(rundir, results, run_id)
    print(f"{run_id} status={status} flags={sorted(set(flags))} wall={summ['wall_s']}s -> {dest}")
    sys.exit(0 if status == "ok" else 2)


if __name__ == "__main__":
    main()
