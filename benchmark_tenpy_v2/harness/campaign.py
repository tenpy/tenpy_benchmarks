"""campaign.py: run a benchmark matrix strictly sequentially, with gates, shield, logs, CAMPAIGN.md and RESUME after any interruption.
Round 4 (this file's defaults): B3.r4U1 stage 1 (`--matrix benchmarks/B3/matrix_round4_s1.json`, N = 1) and B6.r4U1T stage 2 (`matrix_round4_s2.json`, N in
{1,4,8,16}); arms v1u / v2a / v2f; gates G1 (v1u-v2a, v2a-v2f, all vs ED), G2u (v1u-v2a, v1u-v2f), EQ (v2a-v2f) per (round, S, N) block, GT (N > 1 vs the N = 1
run of the same arm and round) per round; per run the CPU set, harness CPU, idle-gate CPUs, shield and thread environment come from the config thread set of
N; spec_key includes N. Rounds 1-3 are run with `harness_b2/`; the text below is the round-3 description, still valid for
resume/supervise/exit codes. The round-4 runbook is not part of this repository.

Round 3 text: B2 matrix (round 1: option A; round 2: B2.r2M v1 vs v2-matched; round 3: B2.r3Mirror v1 vs v2m vs v2mm) strictly
sequentially, with gates, shield, logs, CAMPAIGN.md, and (rounds 2-3) RESUME after any interruption.

Plans: EXEC_PLAN_round1_optionA.md sections 6-10; EXEC_PLAN_round2_v2matched.md sections 5-8 (matrix, robustness, runbook);
EXEC_PLAN_round3_mirror.md (three arms: every (round, S) block runs v1, v2m, v2mm adjacently; gates G2 v1-v2m, G2 v1-v2mm, EQ v2m-v2mm).
Normal start (round 3 defaults; DETACHED, harness pinned to CPU 0; the exact command is in the exec plan runbook):
  systemd-run --user --unit=b2r3m-campaign --collect --working-directory=<checkout> -p StandardOutput=file:<log> \
      -p StandardError=file:<log> -p KillMode=process -p OOMPolicy=continue /usr/bin/taskset -c 0 <py> -I -B harness/campaign.py \
      --phase all --supervise --gate-threshold swap_pages_max=64 --not-after <UTC>
Resume (skips finished runs, re-runs the interrupted one, same matrix and order, records the interruption in CAMPAIGN.md):
  ... harness/campaign.py --resume <campaign dir> [--supervise] [--not-after <UTC>]
Dry run (tiny, record-only gates, no shield, no pinning; seconds per run):   <py> -I -B harness/campaign.py --dry --phase all

Phases: preflight = G1 exactness pairs (abort main on failure, also when a preflight run is not ok); main = rounds (per (round, S) block
all codes of the matrix: G2 v1-vX for every v2 arm X and EQ v2m-v2mm once the block is complete) + extra runs + reruns (spread / hard-flag
rule; the SET of all codes of an S is rerun once, with its own gates; the decision is ALWAYS logged, also "0 reruns").
Each run = harness/run_one.py subprocess (idle gate, monitor, result.json).

Resume model: every run has a stable `spec_key` (matrix position). A run dir with a valid result.json whose status is final
(ok, timeout, killed_*, invalid; failed is retried once) is reused; anything else (interrupted, skipped_*, no result.json,
`*.partial`) is run again as a new attempt. Reruns and gates are re-derived from the data, so the replay is deterministic.
State files in the campaign dir: campaign_state.json (segments, events), runs.jsonl (start/end of every attempt),
shield_state.json (persisted CPU masks; restored by the next segment or by `python harness/machine.py restore-shield <file>`).
Exit codes: 0 done, 3 start checks failed, 4 G1/preflight failed, 5 stopped by a signal (resumable), 6 results disk not
writable (resumable), 7 another campaign holds the marker, 9 internal crash (resumable).
"""
import argparse
import datetime as dt
import errno
import glob
import json
import os
import signal
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE]
import common as C    # noqa: E402
import machine as Mh  # noqa: E402

B2 = os.path.join(REPO, "benchmarks", "B2")      # kept for the round 1-3 name; the gate script of a round is cfg['bench_dir']/gate.py
FINAL = ("ok", "timeout", "killed_mem_rss", "killed_mem_available", "invalid", "failed")
RETRY = ("failed", "harness_error")          # one automatic retry (cfg retry_failed); G0 failures (invalid) are deterministic: no retry
HARD_FLAGS_DEFAULT = ("noisy:sibling_busy", "noisy:foreign_busy", "gate_warn")


class StopCampaign(Exception):
    """Signal (SIGTERM/SIGHUP/SIGINT) or unrecoverable condition: finish cleanly, resumable."""

    def __init__(self, msg, rc):
        super().__init__(msg)
        self.rc = rc


def pid_is_campaign(pid):
    cmd = C.read_text(f"/proc/{pid}/cmdline", "") or ""
    return "campaign.py" in cmd


def pids_with(substr, also=None):
    """Own processes whose cmdline contains `substr` (and `also`), except this one."""
    out = []
    for p in os.listdir("/proc"):
        if p.isdigit() and int(p) != os.getpid():
            try:
                if os.stat(f"/proc/{p}").st_uid != os.getuid():
                    continue
            except OSError:
                continue
            cmd = (C.read_text(f"/proc/{p}/cmdline", "") or "").replace("\0", " ")
            if substr in cmd and (also is None or also in cmd):
                out.append(int(p))
    return out


def make_cid(cfg, a):
    kind = "DRY" if a.dry else "C"
    return a.campaign_id or f"{kind}-{C.utc_stamp()}-{cfg.get('campaign_tag', 'b3r4U1')}-{a.phase}"


def results_root(cfg, a):
    root = cfg["results_root"] if not a.dry else cfg.get("results_root_dry", os.path.join(os.path.dirname(cfg["results_root"]), "dryrun"))
    return a.results_root or root


def load_cfg(a):
    """Config with the stage overlay selected by the matrix ('stage': 's1' | 's2')."""
    return C.load_config(a.config, C.read_json(a.matrix).get("stage"))


class Campaign:
    def __init__(self, a):
        self.a = a
        self.resume = bool(a.resume)
        if self.resume:
            self.dir = os.path.abspath(a.resume.rstrip("/"))
            st = C.read_json(os.path.join(self.dir, "campaign_state.json"))
            self.state = st
            saved = st["args"]
            for k in ("phase", "dry", "no_pin", "config", "params", "matrix", "shield", "gate_mode", "gate_window",
                      "gate_max_wait_s", "gate_threshold", "campaign_id", "results_root"):
                setattr(a, k, saved[k])
            a.not_after = a.not_after or saved.get("not_after")
            self.cid = st["cid"]
        self.cfg = load_cfg(a)
        self.matrix = C.read_json(a.matrix)
        self.params = C.read_json(a.params)
        self.cid = self.cid if self.resume else make_cid(self.cfg, a)
        if not self.resume:
            self.dir = C.assert_not_home(os.path.join(results_root(self.cfg, a), self.cid), "campaign dir")
            os.makedirs(os.path.join(self.dir, "gates"))
            self.state = {"cid": self.cid, "args": {k: getattr(a, k) for k in (
                "phase", "dry", "no_pin", "config", "params", "matrix", "shield", "gate_mode", "gate_window", "gate_max_wait_s",
                "gate_threshold", "campaign_id", "results_root", "not_after")}, "segments": [], "events": []}
            self.state["args"]["campaign_id"] = self.cid
        else:
            C.assert_not_home(self.dir, "campaign dir")
        self.log_path = os.path.join(self.dir, "campaign.log")
        self.runs_log = os.path.join(self.dir, "runs.jsonl")
        self.state_path = os.path.join(self.dir, "campaign_state.json")
        self.shield_state = os.path.join(self.dir, "shield_state.json")
        self.runs = []          # final attempt per spec: {spec, run_id, status, flags, wall_s, dir}
        self.gates = []
        self.shield_mode = "off" if a.dry else a.shield
        self.shield = Mh.Shield("off", state_file=self.shield_state)       # replaced per thread count N (apply_shield_for)
        self.shield_key = None
        self.arms = list(self.cfg.get("arm_order", ["v1", "v2m", "v2mm"]))
        self.base = self.cfg.get("base_arm", "v1")                         # the arm all others are gated against (v1u)
        self.eq_pair = tuple(self.cfg.get("eq_pair", ("v2m", "v2mm")))     # EQ: the two v2 backends (v2a, v2f)
        self.inhibitor = None
        self.not_after = None
        if a.not_after:
            self.not_after = dt.datetime.strptime(a.not_after, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()
        self.marker = self.cfg.get("marker_file_dry" if a.dry else "marker_file", os.path.join(os.environ.get("BENCH_WORK", "."), "b3r4", "MEASUREMENT_ACTIVE"))
        if a.dry and "marker_file_dry" not in self.cfg:
            self.marker += ".dry"
        self.gate_mode = "record" if a.dry else a.gate_mode
        self.gate_window = 2.0 if a.dry else a.gate_window
        self.retry_failed = int(self.cfg.get("retry_failed", 0))
        self.v2codes = [c for c in self.arms if c != self.base]               # all non-base arms of this config (v2a, v2f)
        self.v2code = self.v2codes[0]                                         # reference v2 arm (env/lock info)
        self.seg = len(self.state["segments"]) + 1
        self.stop_signal = None

    # ------------------------------------------------------------------ logging, state, events
    def log(self, msg):
        line = f"{C.utc_now()} {msg}"
        print(line, flush=True)
        with open(self.log_path, "a") as f:
            f.write(line + "\n")

    def save_state(self):
        C.write_json(self.state_path, self.state)

    def event(self, kind, detail):
        self.state["events"].append({"utc": C.utc_now(), "segment": self.seg, "kind": kind, "detail": detail})
        self.save_state()
        self.log(f"EVENT {kind}: {detail}")

    # ------------------------------------------------------------------ start checks (R8, R9) and snapshot
    def used_codes(self):
        codes = {s["code"] for s in self.matrix["preflight"]}
        for rnd in self.matrix["rounds"]:
            codes |= {e[0] for e in rnd}
        codes |= {e["code"] for e in self.matrix.get("extra", [])}
        return sorted(codes)

    def state_check(self):
        cfg = self.cfg
        hs = {"git": C.git_state(REPO), "repo": REPO}
        checks, fail = {}, []
        for code in self.used_codes():
            for path, sha in cfg["codes"][code].get("git_checks", {}).items():
                g = C.git_state(path)
                checks[path] = {"head": g["head"], "expected": sha, "dirty": g["dirty"]}
                if g["head"] != sha or g["dirty"]:
                    fail.append(f"{path}: head {g['head'][:12]} dirty {g['dirty']} (expected {sha[:12]}, clean)")
            if not os.path.exists(cfg["codes"][code]["python"]):
                fail.append(f"{code} python missing")
        files = {"pin": cfg["pin_file"], "params": os.path.relpath(self.a.params, REPO), "matrix": os.path.relpath(self.a.matrix, REPO),
                 "config": os.path.relpath(self.a.config, REPO), "lasyten_config": cfg["lasyten_config"],
                 "lock_v1": cfg["codes"][self.base]["lock"], "lock_v2": cfg["codes"][self.v2code]["lock"]}
        shas = {k: C.sha256_file(os.path.join(REPO, v)) for k, v in files.items()}
        if hs["git"]["dirty"] and not (self.a.dry or self.a.allow_dirty):
            fail.append("harness checkout is dirty (commit first; campaigns run from a clean checkout)")
        hs.update({"code_checks": checks, "files": files, "sha256": shas, "failures": fail})
        return hs

    def deviations_text(self):
        dev = C.read_text(os.path.join(REPO, self.cfg.get("deviations", "campaigns/DEVIATIONS_round4_U1.md")), "(missing)").strip()
        if self.a.gate_threshold:       # CLI threshold overrides go into the deviation section automatically
            dev += ("\n\n**Idle-gate threshold overrides of this campaign (from the command line, applied to every run; also in every "
                    "`gate_pre.json`):** " + ", ".join(f"`{t}`" for t in self.a.gate_threshold) + f". Defaults: "
                    + ", ".join(f"`{k}={v}`" for k, v in sorted(Mh.DEFAULT_THRESHOLDS.items())) + ".")
        return dev

    def events_text(self):
        ev = [e for e in self.state["events"]]
        if not ev:
            return "No interruptions: the campaign ran in one segment."
        rows = ["| UTC | segment | event | detail |", "|---|---|---|---|"]
        for e in ev:
            rows.append(f"| {e['utc']} | {e['segment']} | {e['kind']} | {str(e['detail']).replace('|', '/')} |")
        return "\n".join(rows)

    def write_campaign_md(self, hs, hw, phase_end=None):
        t = C.read_text(os.path.join(REPO, self.cfg.get("template", "campaigns/TEMPLATE_round4_s1.md")))
        v2 = self.v2code
        cmds = " || ".join(f"seg{s['n']}: {s['command']}" for s in self.state["segments"]) or " ".join(sys.argv)
        rep = {
            "CAMPAIGN_ID": self.cid, "PHASE": self.a.phase, "TIER": "dev" if not self.a.dry else "dev-dry",
            "PIN_ID": self.cfg["pin_id"], "PIN_FILE": self.cfg["pin_file"], "PIN_SHA": hs["sha256"]["pin"],
            "HARNESS_PATH": REPO, "HARNESS_SHA": hs["git"]["head"], "HARNESS_BRANCH": hs["git"]["branch"],
            "HARNESS_CLEAN": str(not hs["git"]["dirty"]), "PARAMS_SHA": hs["sha256"]["params"], "MATRIX_SHA": hs["sha256"]["matrix"],
            "CONFIG_SHA": hs["sha256"]["config"], "ENV_V1": self.cfg["codes"][self.base]["env_id"], "ENV_V2": self.cfg["codes"][v2]["env_id"],
            "STAGE": str(self.cfg.get("_stage")), "PLAN_ID": self.cfg.get("plan", "?"),
            "N_SET": ", ".join(sorted({str(e[2]) if len(e) > 2 else "1" for rnd in self.matrix["rounds"] for e in rnd}, key=int)),
            "SHIELD_NOTE": "per thread count N (config thread_sets: N = 1 / 4 / 8 keep the benchmark CPUs and kept-free siblings clear, N = 16 shield off)" if not self.a.dry else "off (dry)",
            "LOCK_V1_SHA": hs["sha256"]["lock_v1"], "LOCK_V2_SHA": hs["sha256"]["lock_v2"],
            "CODE_CHECKS": "; ".join(f"`{os.path.basename(p)}` {v['head'][:12]} clean={not v['dirty']}" for p, v in hs["code_checks"].items()),
            "START_UTC": self.state["segments"][0]["start_utc"] if self.state["segments"] else self.start_utc,
            "STARTED_BY": os.environ.get("USER", "?"), "PID": str(os.getpid()),
            "COMMAND": cmds, "NOT_AFTER": self.a.not_after or "-", "RESULTS_DIR": self.dir,
            "SHIELD": self.shield_mode, "GATE_MODE": self.gate_mode, "GATE_WINDOW": str(self.gate_window),
            "DEVIATIONS": self.deviations_text(),
            "HW_SUMMARY": f"load {hw['loadavg']}, MemAvailable {hw['meminfo_kB'].get('MemAvailable', 0) // 1024} MiB, "
                          f"governor {hw['governor_cpu3']}, no_turbo {hw['no_turbo']}, {hw['microcode']}, temp {hw['coretemp_package_c']} C",
            "AGENTS_START": ", ".join(sorted({p['comm'] for p in self.agents_start})) or "none", "MARKER": self.marker,
            "RUN_TABLE": self.run_table(), "GATE_TABLE": self.gate_table(), "EVENTS": self.events_text(),
            "END_SUMMARY": phase_end or "(running)",
        }
        for k, v in rep.items():
            t = t.replace("{{" + k + "}}", str(v))
        tmp = os.path.join(self.dir, "CAMPAIGN.md.tmp")
        with open(tmp, "w") as f:
            f.write(t)
        os.replace(tmp, os.path.join(self.dir, "CAMPAIGN.md"))

    def refresh_md(self):
        try:
            self.write_campaign_md(self.hs, self.hw)
        except Exception as exc:  # noqa: BLE001  (a documentation refresh must never stop the campaign)
            self.log(f"WARNING: CAMPAIGN.md refresh failed: {exc!r}")

    def run_table(self):
        recs = {}
        for r in C.read_jsonl(self.runs_log):
            recs.setdefault(r.get("run_id"), {}).update(r)
        if not recs:
            return "(none yet)"
        rows = ["| # | run_id | spec_key | att. | seg. | status | flags | wall s |", "|---|---|---|---|---|---|---|---|"]
        for i, (rid, r) in enumerate(sorted(recs.items()), 1):
            st = r.get("status")
            if not st:                  # no end record: the campaign died; run_one may still have finished (orphan) or was reaped
                try:
                    res = C.read_json(os.path.join(self.dir, rid, "result.json"))
                    st = f"{res['identity']['status']} (no end record: written by run_one after the campaign died or when it was stopped)"
                    r["flags"] = res["identity"]["flags"]
                    r["wall_s"] = res["machine"]["sampler_summary"].get("wall_s")
                except (OSError, ValueError, KeyError):
                    st = "interrupted (no end record, no result.json)"
            rows.append(f"| {i} | `{rid}` | {r.get('spec_key', '-')} | {r.get('attempt', 1)} | {r.get('segment', '-')} | {st} | "
                        f"{', '.join(r.get('flags') or []) or '-'} | {r.get('wall_s', '-')} |")
        return "\n".join(rows)

    def gate_table(self):
        if not self.gates:
            return "(none yet)"
        rows = ["| gate | runs | pass | details |", "|---|---|---|---|"]
        for g in self.gates:
            rows.append(f"| {g['gate']} | {g['runs']} | {g['pass']} | {g['detail']} |")
        return "\n".join(rows)

    # ------------------------------------------------------------------ housekeeping: marker, orphans, disk
    def claim_marker(self):
        os.makedirs(os.path.dirname(self.marker), exist_ok=True)
        if os.path.exists(self.marker):
            txt = C.read_text(self.marker, "") or ""
            pid = None
            for tok in txt.split():
                if tok.startswith("pid="):
                    try:
                        pid = int(tok[4:])
                    except ValueError:
                        pass
            if pid and os.path.exists(f"/proc/{pid}") and pid_is_campaign(pid) and pid != os.getpid():
                raise StopCampaign(f"another campaign (pid {pid}) holds {self.marker}", 7)
            self.event("stale_marker", f"removed stale marker of a dead campaign: {txt.splitlines()[0] if txt else '(empty)'}")
            os.remove(self.marker)
        with open(self.marker, "w") as f:
            f.write(f"{self.cid} pid={os.getpid()} start={C.utc_now()} not_after={self.a.not_after} segment={self.seg}\n"
                    "Benchmark measurement in progress on the benchmark host: agents must not run commands until this file is gone.\n")

    def reap_orphans(self):
        """After a hard kill of campaign.py the run_one.py / driver.py of the running run (own session) live on: stop them."""
        wd = self.cfg.get("workdir_dry" if self.a.dry else "workdir", os.environ.get("BENCH_SCRATCH", "/scratch"))      # a dry resume must never touch the real campaign's driver
        pats = [("harness/run_one.py", self.cid), (self.cfg.get("bench_dir", "benchmarks/B3") + "/driver.py", wd + "/")]
        victims = []
        for sub, also in pats:
            victims += [p for p in pids_with(sub, also) if p not in victims]
        if not victims:
            return
        self.event("orphans", f"stopping leftover processes of the killed segment: {victims}")
        for p in victims:
            try:
                os.kill(p, signal.SIGTERM)
            except OSError:
                pass
        t0 = time.time()
        while time.time() - t0 < 120 and any(os.path.exists(f"/proc/{p}") for p in victims):
            time.sleep(1)
        for p in victims:
            if os.path.exists(f"/proc/{p}"):
                try:
                    os.kill(p, signal.SIGKILL)
                except OSError:
                    pass
        time.sleep(1)

    def disk_ok(self):
        """Write probe (1 MiB, fsync) on the results dir and the local scratch dir: NFS quota errors do not show in statvfs."""
        probes = [self.dir, self.cfg.get("workdir_dry" if self.a.dry else "workdir", os.environ.get("BENCH_SCRATCH", "/scratch"))]
        for d in probes:
            try:
                os.makedirs(d, exist_ok=True)
                p = os.path.join(d, ".b2-write-probe")
                with open(p, "wb") as f:
                    f.write(b"x" * (1 << 20))
                    f.flush()
                    os.fsync(f.fileno())
                os.remove(p)
            except OSError as exc:
                return False, f"{d}: {errno.errorcode.get(exc.errno, exc.errno)} {exc.strerror}"
        return True, "ok"

    def wait_disk(self):
        t0 = time.time()
        while True:
            ok, why = self.disk_ok()
            if ok:
                return
            self.log(f"DISK not writable ({why}); waiting (campaign pauses, up to 30 min, then aborts resumable)")
            if time.time() - t0 > 1800:
                raise StopCampaign(f"disk not writable for 30 min: {why}", 6)
            self.check_stop()
            time.sleep(60)

    def check_stop(self):
        if self.stop_signal is not None:
            raise StopCampaign(f"signal {self.stop_signal}", 5)

    # ------------------------------------------------------------------ attempts on disk
    def disk_attempts(self, key):
        """Published run dirs (valid result.json) of this spec_key, oldest first."""
        out = []
        for d in sorted(glob.glob(os.path.join(self.dir, self.cfg.get("run_prefix", "R-B3") + "-*"))):
            if d.endswith(".partial") or not os.path.isdir(d):
                continue
            rp = os.path.join(d, "result.json")
            try:
                res = C.read_json(rp)
                ident = res["identity"]
            except (OSError, ValueError, KeyError):
                continue
            if ident.get("spec_key") == key:
                out.append({"run_id": ident["run_id"], "status": ident["status"], "flags": ident["flags"], "dir": d,
                            "wall_s": res["machine"]["sampler_summary"].get("wall_s"), "attempt": ident.get("attempt", 1)})
        return out

    @staticmethod
    def spec_key(spec):
        """Stable key of a matrix entry (resume matches runs by it); round 4: includes the thread count N."""
        N = spec.get("N", 1)
        if spec.get("rerun_of_key"):
            return f"rerun/{spec['arm']}/S{spec['S']}/N{N}/{spec['code']}"
        if spec["arm"] == "g1":
            return f"g1/{spec['code']}/S{spec['S']}/N{N}"
        return f"{spec['arm']}/r{spec.get('round', 0)}/s{spec.get('slot', 0)}/{spec['code']}/S{spec['S']}/N{N}"

    # ------------------------------------------------------------------ CPU sets and shield per thread count
    def tset(self, n):
        return C.thread_set(self.cfg, n, dry=self.a.dry)

    def apply_shield_for(self, n):
        """Round 4: the shield depends on N (cfg thread_sets[N].shield_keep_free; N = 16: off). Changing N restores the previous masks first."""
        ts = self.tset(n)
        mode = "off" if (self.shield_mode == "off" or ts.get("shield") == "off") else self.shield_mode
        key = (mode, tuple(sorted(ts.get("shield_keep_free", []))))
        if key == self.shield_key:
            return
        if self.shield_key is not None:
            self.log(f"shield restore (N changes to {n}) {self.shield.restore()}")
        self.shield = Mh.Shield(mode, keep_free=tuple(key[1]), state_file=self.shield_state)
        self.shield_key = key
        rep = self.shield.apply()
        self.log(f"shield for N = {n}: mode {mode}, keep free {list(key[1])} -> {rep}")
        self.event("shield", f"N = {n}: mode {mode}, keep free {list(key[1])}, moved {rep.get('moved')} skipped {rep.get('skipped')} errors {rep.get('errors')}")

    # ------------------------------------------------------------------ runs and gates
    def run(self, spec):
        """Run (or reuse) one matrix entry. Returns the record of the final attempt, or None if skipped."""
        key = self.spec_key(spec)
        spec = dict(spec, key=key)
        attempts = self.disk_attempts(key)
        n_fail = sum(a["status"] in RETRY for a in attempts)
        while True:
            self.check_stop()
            last = attempts[-1] if attempts else None
            if last and last["status"] in FINAL and not (last["status"] in RETRY and n_fail <= self.retry_failed):
                self.log(f"REUSE {last['run_id']} {key} status={last['status']}")
                r = dict(last, spec=spec)
                self.runs.append(r)
                return r
            r = self.run_new(spec, attempts_n=len(attempts) + 1)
            if r is None:
                return None
            attempts.append(r)
            if r["status"] in RETRY:
                n_fail += 1
                if n_fail <= self.retry_failed:
                    self.log(f"RETRY {key}: attempt failed with {r['status']}")
                    continue
            if r["status"] in FINAL or r["status"] in RETRY:
                # retries used up: record and go on (a harness_error twice must not end an unattended campaign with rc 5,
                # which the supervisor treats as a deliberate stop); the run never enters the analysis (no ok result.json)
                self.runs.append(r)
                return r
            # interrupted / skipped: not final, not counted
            if r["status"].startswith("skipped"):
                self.runs.append(r)
                return None
            raise StopCampaign(f"run {r['run_id']} ended with status {r['status']}", 5)

    def run_new(self, spec, attempts_n):
        a = self.a
        timeout = spec["timeout_s"]
        if self.not_after and time.time() + timeout > self.not_after:
            self.log(f"SKIP {spec['key']} (not-after {a.not_after})")
            self.runs.append({"spec": spec, "run_id": "-", "status": "skipped_not_after", "flags": []})
            return None
        self.wait_disk()
        N = int(spec.get("N", 1))
        ts = self.tset(N)
        self.apply_shield_for(N)                                    # CPU masks of the owner's processes for this N (round 4)
        if not a.dry:
            os.sched_setaffinity(0, {ts["harness_cpu"]})            # campaign + sampler CPU of this N (N >= 8: CPU 8)
        run_id = C.new_id(self.cfg.get("run_prefix", "R-B3"))
        cmd = [sys.executable, "-I", "-B", os.path.join(HERE, "run_one.py"), "--code", spec["code"], "--S", str(spec["S"]), "--N", str(N),
               "--stage", str(self.cfg.get("_stage")),
               "--profile", spec.get("profile", "bench"), "--ladder", spec.get("ladder", "common"), "--arm", spec["arm"],
               "--campaign-id", self.cid, "--run-id", run_id, "--round", str(spec.get("round", 0)), "--slot", str(spec.get("slot", 0)),
               "--spec-key", spec["key"], "--attempt", str(attempts_n),
               "--timeout-s", str(timeout), "--results-dir", self.dir, "--config", a.config, "--params", a.params,
               "--gate-mode", self.gate_mode, "--gate-window", str(self.gate_window), "--gate-max-wait-s", str(a.gate_max_wait_s),
               "--harness-state", self.state_file]
        if self.not_after:
            cmd += ["--not-after-unix", str(self.not_after)]
        for th in a.gate_threshold:
            cmd += ["--gate-threshold", th]
        if spec.get("profile") == "g1":
            cmd += ["--L", str(spec["L"]), "--D", str(spec["D"]), "--n-sweeps", str(spec["n_sweeps"])]
        if a.dry:
            cmd += ["--workdir", self.cfg.get("workdir_dry", os.path.join(os.environ.get("BENCH_SCRATCH", "/scratch"), "dry")), "--dry"]
        if a.dry and a.no_pin:
            cmd += ["--no-pin"]
        self.log(f"START {run_id} {spec['key']} attempt {attempts_n} {json.dumps({k: v for k, v in spec.items() if k != 'key'})}")
        C.append_jsonl(self.runs_log, {"event": "start", "run_id": run_id, "spec_key": spec["key"], "attempt": attempts_n,
                                       "segment": self.seg, "utc": C.utc_now()})
        # Popen, not subprocess.run: on SIGTERM run() would SIGKILL run_one and orphan the driver (own session) on CPU 3.
        # Here run_one gets SIGTERM, kills the driver's process group and still writes result.json (status interrupted).
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            out, err = p.communicate()
        except (KeyboardInterrupt, StopCampaign):
            p.terminate()
            try:
                out, err = p.communicate(timeout=70)
            except subprocess.TimeoutExpired:
                p.kill()
                out, err = p.communicate()
            self._record(spec, run_id, attempts_n, p.returncode, out, err)
            raise
        return self._record(spec, run_id, attempts_n, p.returncode, out, err)

    def _record(self, spec, run_id, attempt, returncode, out, err):
        res_path = os.path.join(self.dir, run_id, "result.json")
        if os.path.exists(res_path):
            res = C.read_json(res_path)
            st, fl = res["identity"]["status"], res["identity"]["flags"]
            wall = res["machine"]["sampler_summary"]["wall_s"]
        else:
            st, fl, wall = "harness_error", [], None
            with open(os.path.join(self.dir, f"{run_id}.harness-error.log"), "w") as f:
                f.write(f"rc={returncode}\n" + (out or "") + "\n" + (err or ""))
        self.log(f"END   {run_id} {spec['key']} status={st} flags={fl} wall={wall}")
        C.append_jsonl(self.runs_log, {"event": "end", "run_id": run_id, "status": st, "flags": fl, "wall_s": wall, "rc": returncode,
                                       "utc": C.utc_now()})
        self.refresh_md()
        return {"spec": spec, "run_id": run_id, "status": st, "flags": fl, "wall_s": wall, "dir": os.path.join(self.dir, run_id),
                "attempt": attempt}

    def gate(self, kind, r1, r2, floor=None):
        """kind g1|g2u|eq|gt; r1 = first run of the pair (g1/g2u: v1u or v2a, eq: v2a, gt: the N = 1 run), r2 = the other run; floor = run dir of a second
        same-code process of r1 (recorded as same_code_floor). Reuses an existing gate file of the same pair (resume)."""
        if not (r1 and r2 and os.path.exists(os.path.join(r1["dir"], "result.json")) and os.path.exists(os.path.join(r2["dir"], "result.json"))):
            self.gates.append({"gate": kind.upper(), "runs": "-", "pass": False, "detail": "missing run"})
            return False
        out = os.path.join(self.dir, "gates", f"{kind}-{r1['run_id']}-{r2['run_id']}.json")
        if not os.path.exists(out):
            cmd = [sys.executable, "-I", "-B", os.path.join(REPO, self.cfg.get("bench_dir", "benchmarks/B3"), "gate.py"), kind, "--v1", r1["dir"],
                   "--v2", r2["dir"], "--params", self.a.params, "--out", out]
            if floor and kind != "g1":
                cmd += ["--floor", floor]
            p = subprocess.run(cmd, capture_output=True, text=True)
            fresh = True
        else:
            p, fresh = None, False
        res = C.read_json(out) if os.path.exists(out) else {"pass": False, "failures": [(p.stderr if p else "")[-300:]]}
        detail = "; ".join(res.get("failures", [])) or ", ".join(
            x for x in (f"energy soft at D={res['soft']}" if res.get("soft") else "",
                        f"matvec totals differ within the band at D={res['matvec_soft']}" if res.get("matvec_soft") else "",
                        f"work proxy soft (> 1 %) at D={res['work_soft']}" if res.get("work_soft") else "",
                        f"chi: full-space bond lacks the extreme sectors (soft, round-off weight) at D={res['chi_fullspace_soft']}" if res.get("chi_fullspace_soft") else "",
                        "levels missing with recorded reason: " + ", ".join(f"D={m_['D']} in {m_['run']} ({m_['reason']})" for m_ in res["levels_missing"]) if res.get("levels_missing") else "",
                        "" if res.get("n_matvec_identical", True) else f"matvec counts differ from sweep {res.get('n_matvec_first_diff_sweep')} (info)") if x) or "ok"
        self.gates.append({"gate": kind.upper(), "runs": f"{r1['run_id']} / {r2['run_id']}", "pass": res["pass"], "detail": detail})
        self.log(f"GATE {kind.upper()} {r1['run_id']} {r2['run_id']} pass={res['pass']} {detail}" + ("" if fresh else " (reused)"))
        return res["pass"]

    # ------------------------------------------------------------------ matrix
    def specs_main(self):
        """Round 4: matrix entries are [arm, S, N] (N optional, default 1); timeouts per (arm, S); dry: the first round only."""
        m, a = self.matrix, self.a
        rounds = m["rounds"][: m["dry"]["rounds"]] if a.dry else m["rounds"]
        out = []
        for ri, rnd in enumerate(rounds, 1):
            for si, ent in enumerate(rnd, 1):
                code, S = ent[0], ent[1]
                N = ent[2] if len(ent) > 2 else 1
                # r4-12: `ladder_by_code` = {code: {S: explicit "16,32,..." ladder}} overrides the matrix ladder of one (code, S), e.g. v2f S = 1 capped at 128
                ladder = (m.get("ladder_by_code", {}).get(code, {}) or {}).get(str(S), m.get("ladder", "common"))
                spec = {"arm": "common", "code": code, "S": S, "N": N, "ladder": ladder, "round": ri, "slot": si,
                        "timeout_s": m["common_timeout_s"][code][str(S)]}
                if a.dry:
                    spec.update(profile="dry", timeout_s=m["dry"]["timeout_s"], ladder=m.get("ladder", "common"))     # dry: the params['dry'] ladder
                out.append(spec)
        for k, e in enumerate(m.get("extra", []), 1):
            spec = dict(e, round=len(rounds) + 1, slot=k)
            if a.dry:
                spec.update(profile="dry", timeout_s=m["dry"]["timeout_s"], ladder=m.get("ladder", "common"))
            out.append(spec)
        return out

    def level_medians(self, rec):
        """{D: median of the measured sweep times (s)} of a finished run, plateau levels only."""
        res = C.read_json(os.path.join(rec["dir"], "result.json"))
        out = {}
        for lv in res["levels"]:
            ts = sorted(lv.get("t_meas_s") or [])
            if lv.get("complete") and lv.get("plateau") and ts:
                out[lv["D"]] = ts[len(ts) // 2] if len(ts) % 2 else 0.5 * (ts[len(ts) // 2 - 1] + ts[len(ts) // 2])
        return out

    def select_reruns(self):
        """(round 2), grouped by (S, N) in round 4: choose reruns by spread, not by the (uninformative) preemption flag. Per group (S, N):
        largest between-process spread (max-min)/median over the plateau levels of the common runs per arm, or any run with a hard flag. At most `max_sets`
        groups (largest first); a rerun SET = all arms of that group, adjacent, in reversed order of the last round.
        -> (selected [((S, N), reason, score)], diag [per-group facts for the decision log], threshold, max sets)."""
        pol = self.cfg.get("rerun_policy", {})
        thr, hard = pol.get("spread_rel", 0.10), set(pol.get("hard_flags", HARD_FLAGS_DEFAULT))
        common = [r for r in self.runs if r["spec"]["arm"] == "common" and r["status"] == "ok" and r["spec"].get("round", 0) < 90]
        cands, diag = [], []
        for g in sorted({(r["spec"]["S"], r["spec"].get("N", 1)) for r in common}):
            spread, where, flagged, nproc = 0.0, None, [], {}
            for code in sorted({r["spec"]["code"] for r in common if (r["spec"]["S"], r["spec"].get("N", 1)) == g}):
                recs = [r for r in common if (r["spec"]["S"], r["spec"].get("N", 1)) == g and r["spec"]["code"] == code]
                nproc[code] = len(recs)
                flagged += [f"{r['run_id']}:{sorted(hard & set(r['flags']))}" for r in recs if hard & set(r["flags"])]
                meds = [self.level_medians(r) for r in recs]
                for D in sorted(set.intersection(*[set(m) for m in meds])) if len(meds) > 1 else []:
                    v = sorted(m[D] for m in meds)
                    med = v[len(v) // 2]
                    sp = (v[-1] - v[0]) / med if med > 0 else 0.0
                    if sp > spread:
                        spread, where = sp, f"{code} D={D}"
            hit = bool(flagged) or spread > thr
            diag.append({"S": g[0], "N": g[1], "max_spread": spread, "where": where, "hard_flag_runs": flagged, "n_processes_per_code": nproc, "over_threshold": hit})
            if hit:
                cands.append((g, ("hard flag " + ",".join(flagged)) if flagged else f"spread {spread:.1%} at {where}", spread + (10 if flagged else 0)))
        cands.sort(key=lambda c: -c[2])
        n = self.matrix["reruns"].get("max_sets", self.matrix["reruns"].get("max_pairs", 0))
        if self.a.dry and self.matrix["dry"].get("rerun_force_pairs") and not cands and common:
            g = sorted({(r["spec"]["S"], r["spec"].get("N", 1)) for r in common})[0]
            cands = [(g, "dry: forced rerun set to exercise the rerun path and its gates", 0.0)]
        return cands[:n], diag, thr, n

    def do_reruns(self):
        sel, diag, thr, nmax = self.select_reruns()
        # Decision log (internal review): always written, also when nothing is rerun
        per_s = "; ".join(f"S={d['S']} N={d['N']}: max spread {d['max_spread']:.1%} at {d['where'] or '-'} (n per code {d['n_processes_per_code']}), "
                          f"hard-flag runs {d['hard_flag_runs'] or 'none'}, {'OVER' if d['over_threshold'] else 'under'} threshold" for d in diag) or "no ok common runs"
        self.event("rerun_check", f"spread threshold {thr:.0%}, hard flags {sorted(self.cfg.get('rerun_policy', {}).get('hard_flags', HARD_FLAGS_DEFAULT))}, "
                                  f"max sets {nmax}. {per_s}. Decision: " +
                   (f"rerun {len(sel)} set(s): " + "; ".join(f"S={g[0]} N={g[1]} ({why})" for g, why, _ in sel) if sel else "0 reruns"))
        for (S, N), why, sp in sel:
            self.log(f"RERUN set S={S} N={N}: {why}")
            grp = [r for r in self.runs if r["spec"]["arm"] == "common" and r["spec"]["S"] == S and r["spec"].get("N", 1) == N and r["spec"].get("round", 0) < 90]
            default = [c for c in self.arms if any(r["spec"]["code"] == c for r in grp)]      # arms present in this group (D2048 add-on: S=1 and N=8/16 groups have no v2f)
            last_round = max(r["spec"]["round"] for r in grp)
            last = [r["spec"]["code"] for r in sorted((r for r in grp if r["spec"].get("round") == last_round), key=lambda r: r["spec"].get("slot", 0))]
            codes = list(reversed(last)) if sorted(last) == sorted(default) else list(reversed(default))   # reversed order of the last round
            recs = {}
            for slot, code in enumerate(codes, 1):
                base = next(r["spec"] for r in grp if r["spec"]["code"] == code)
                spec = {"arm": "common", "code": code, "S": S, "N": N, "ladder": base.get("ladder", "common"), "round": 99, "slot": slot,
                        "timeout_s": base["timeout_s"], "rerun_of_key": f"S{S}N{N}", "rerun_reason": why}
                if self.a.dry:
                    spec.update(profile="dry")
                recs[code] = self.run(spec)
            self.gate_group(recs, what=f"rerun set S={S} N={N}")

    def floor_dir(self, rec, upto=None):
        """Run dir of an EARLIER ok process of the same arm, S and N (the same-code noise floor of a G2u comparison), or None."""
        if rec is None:
            return None
        sp = rec["spec"]
        for r in self.runs:
            if r is rec or r.get("status") != "ok":
                continue
            s2 = r["spec"]
            if (s2["arm"] == "common" and s2["code"] == sp["code"] and s2["S"] == sp["S"] and s2.get("N", 1) == sp.get("N", 1)
                    and s2.get("round", 0) < sp.get("round", 0) and s2.get("round", 0) < 90):
                return r["dir"]
        return None

    def gate_group(self, recs, what="block"):
        """Gates of a finished (round, S, N) block or rerun set: G2u base-X for every other arm X, EQ between the two v2 backends (eq_pair).
        Only runs with status ok are gated; a pair whose partner is not ok is logged as not gated, the other pairs of the block are still gated
        (script check b2r3/04). Same-code floor: an earlier process of the base arm / of X at the same S, N (round >= 2) is recorded in the gate file."""
        ok = {c: r for c, r in recs.items() if r is not None and r.get("status") == "ok"}
        notok = sorted(f"{c}:{(r or {}).get('status', 'none')}" for c, r in recs.items() if c not in ok)
        if notok:
            self.log(f"GATES {what}: runs not ok {notok}; their pairs are not gated (no G2u/EQ file)")
        if self.base in ok:
            for c in self.v2codes:
                if c in ok:
                    self.gate("g2u", ok[self.base], ok[c], floor=self.floor_dir(ok[self.base]))
        a_, b_ = self.eq_pair
        if a_ in ok and b_ in ok:
            self.gate("eq", ok[a_], ok[b_], floor=self.floor_dir(ok[a_]))

    def gate_round_gt(self, rnd_recs, rnd):
        """Stage 2: after every complete round, each run with N > 1 is compared with the N = 1 run of the same arm and round (gate GT)."""
        by = {}
        for r in rnd_recs:
            sp = r["spec"]
            by[(sp["code"], sp["S"], sp.get("N", 1))] = r
        for (code, S, N), r in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
            if N == 1:
                continue
            ref = by.get((code, S, 1))
            if ref is None:
                continue
            if ref.get("status") != "ok" or r.get("status") != "ok":
                self.log(f"GATES round {rnd} GT {code} S={S} N={N}: runs not ok (N=1 {ref.get('status')}, N={N} {r.get('status')}); not gated")
                continue
            self.gate("gt", ref, r)

    # ------------------------------------------------------------------ main
    def snapshot_files(self):
        """Fresh start: write-once snapshots. Resume: keep them, add *.resume<k>.json for the new segment."""
        if not self.resume:
            C.write_json_once(self.state_file, self.hs)
            C.write_json_once(os.path.join(self.dir, "hardware_start.json"), self.hw)
            C.write_json_once(os.path.join(self.dir, "agents_start.json"), self.agents_start)
            return
        k = self.seg - 1
        for name in ("campaign_summary.json", "hardware_end.json", "agents_end.json"):
            p = os.path.join(self.dir, name)
            if os.path.exists(p):
                os.replace(p, os.path.join(self.dir, name.replace(".json", f".seg{k}.json")))
        C.write_json_once(os.path.join(self.dir, f"harness_state.resume{k}.json"), self.hs)
        C.write_json_once(os.path.join(self.dir, f"hardware_resume{k}.json"), self.hw)
        C.write_json_once(os.path.join(self.dir, f"agents_resume{k}.json"), self.agents_start)

    def check_resume_identity(self):
        """The resumed campaign must be the same experiment: same harness commit and the same pin/params/matrix/config/locks."""
        old = C.read_json(self.state_file)
        bad = []
        if old["git"]["head"] != self.hs["git"]["head"]:
            bad.append(f"harness HEAD {old['git']['head'][:12]} -> {self.hs['git']['head'][:12]}")
        for k, v in old["sha256"].items():
            if self.hs["sha256"].get(k) != v:
                bad.append(f"sha256 of {k} changed")
        if bad and not self.a.allow_sha_change:
            return [f"resume refused (not the same experiment): {bad}; --allow-sha-change overrides and is recorded"]
        if bad:
            self.event("sha_change_allowed", str(bad))
        return []

    def execute(self):
        a = self.a
        self.start_utc = C.utc_now()
        self.state_file = os.path.join(self.dir, "harness_state.json")
        self.hs = self.state_check()
        self.hw = C.hardware_snapshot()
        self.agents_start = Mh.agent_processes()
        end_note, rc = "completed", 0
        seg = {"n": self.seg, "start_utc": self.start_utc, "pid": os.getpid(), "command": " ".join(sys.argv), "end_utc": None, "end": None}
        if self.resume:
            prev = self.state["segments"][-1] if self.state["segments"] else None
            if prev and prev.get("end_utc") is None:
                alive = prev["pid"] if os.path.exists(f"/proc/{prev['pid']}") and pid_is_campaign(prev["pid"]) else None
                if alive:
                    print(f"campaign segment {prev['n']} (pid {alive}) is still running: refusing to resume")
                    return 7
                prev["end_utc"], prev["end"] = None, "NO END RECORD (killed by SIGKILL/OOM, power loss or reboot)"
                self.event("abnormal_end", f"segment {prev['n']} (pid {prev['pid']}, started {prev['start_utc']}) ended without an end record")
            fails = self.check_resume_identity() + self.hs["failures"]
        else:
            fails = list(self.hs["failures"])
        self.state["segments"].append(seg)
        self.save_state()
        if not self.resume:
            self.snapshot_files()
        self.log(f"campaign {self.cid} segment {self.seg} resume={self.resume} phase={a.phase} dry={a.dry} "
                 f"harness={self.hs['git']['head'][:12]} dirty={self.hs['git']['dirty']} dir={self.dir}")
        if fails:
            self.log(f"ABORT start checks: {fails}")
            seg.update(end_utc=C.utc_now(), end=f"ABORTED at start: {fails}")
            self.save_state()
            self.write_campaign_md(self.hs, self.hw, f"ABORTED at start: {fails}")
            return 3
        if self.resume:
            self.snapshot_files()
        try:
            self.claim_marker()
        except StopCampaign as exc:
            self.log(f"ABORT: {exc}")
            seg.update(end_utc=C.utc_now(), end=f"ABORTED: {exc}")
            self.save_state()
            return exc.rc
        if self.resume:
            self.reap_orphans()
            n, note = self.shield.load_state()
            self.event("resume", f"resumed from {self.dir}; finished runs are reused, interrupted ones re-run; shield state: {note}")
            if n:
                self.log(f"shield restore (leftover of the previous segment) {self.shield.restore()}")
        self.write_campaign_md(self.hs, self.hw)

        def on_sig(signum, frame):
            self.stop_signal = signum
            raise StopCampaign(f"signal {signum}", 5)
        signal.signal(signal.SIGTERM, on_sig)
        signal.signal(signal.SIGHUP, on_sig)
        signal.signal(signal.SIGINT, on_sig)
        try:
            if not a.dry:
                self.inhibitor = Mh.SleepInhibitor(f"B2 campaign {self.cid} running")
                self.log(f"sleep/idle inhibitor: {self.inhibitor.start()}")
            self.log("shield: applied per thread count N before each run (config thread_sets)")
            ok_pre = True
            if a.phase in ("preflight", "all"):
                pre = self.matrix["preflight"]
                done = {}
                for spec in pre:
                    done[(spec["code"], spec["S"])] = self.run(dict(spec, round=0, slot=len(done) + 1))
                ok_pre = all(r is not None and r["status"] == "ok" for r in done.values())
                for S in sorted({s["S"] for s in pre}):
                    # G1: base arm vs every other arm (v1u-v2a, v1u-v2f) and the two v2 backends (v2a-v2f); every arm also vs ED
                    pairs = [(self.base, c) for c in self.v2codes] + [self.eq_pair]
                    for c1, c2 in pairs:
                        if any(s["code"] == c1 and s["S"] == S for s in pre) and any(s["code"] == c2 and s["S"] == S for s in pre):
                            ok_pre &= self.gate("g1", done.get((c1, S)), done.get((c2, S)))
            if a.phase in ("main", "all"):
                if not ok_pre and not a.dry:
                    end_note, rc = "ABORTED: G1 / preflight failed, main phase not started", 4
                else:
                    specs = self.specs_main()
                    size, groups, rsize, rruns = {}, {}, {}, {}
                    for sp in specs:
                        if sp["arm"] == "common":
                            k_ = (sp["round"], sp["S"], sp.get("N", 1))
                            size[k_] = size.get(k_, 0) + 1
                            rsize[sp["round"]] = rsize.get(sp["round"], 0) + 1
                    for spec in specs:
                        r = self.run(spec)
                        if spec["arm"] != "common":
                            continue
                        key = (spec["round"], spec["S"], spec.get("N", 1))
                        groups.setdefault(key, {})[spec["code"]] = r          # every attempted run counts, ok or not
                        if r is not None:
                            rruns.setdefault(spec["round"], []).append(r)
                        if len(groups[key]) == size[key]:      # block complete: G2u base-X per other arm, EQ (ok runs only)
                            self.gate_group(groups.pop(key), what=f"round {key[0]} S={key[1]} N={key[2]}")
                        if len(rruns.get(spec["round"], [])) == rsize[spec["round"]] and len({s_.get("N", 1) for s_ in (x["spec"] for x in rruns[spec["round"]])}) > 1:
                            self.gate_round_gt(rruns.pop(spec["round"]), spec["round"])      # stage 2: N > 1 vs N = 1 of the same arm and round
                    self.do_reruns()
        except StopCampaign as exc:
            end_note, rc = f"INTERRUPTED ({exc}); resumable", exc.rc
            self.log(end_note)
            self.state["events"].append({"utc": C.utc_now(), "segment": self.seg, "kind": "interrupted", "detail": str(exc)})
        except KeyboardInterrupt:
            end_note, rc = "INTERRUPTED (KeyboardInterrupt); resumable", 5
            self.log(end_note)
            self.state["events"].append({"utc": C.utc_now(), "segment": self.seg, "kind": "interrupted", "detail": "KeyboardInterrupt"})
        except Exception:  # noqa: BLE001  (a bug or odd failure must leave a resumable, restored machine)
            tb = traceback.format_exc()
            self.log("CRASH: " + tb)
            end_note, rc = "CRASHED (resumable): " + tb.strip().splitlines()[-1], 9
            self.state["events"].append({"utc": C.utc_now(), "segment": self.seg, "kind": "crash", "detail": tb.strip().splitlines()[-1]})
        finally:
            for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
                signal.signal(s, signal.SIG_IGN)      # a second signal must not cut the shield restore short
            self.log(f"shield restore {self.shield.restore()}")
            if self.inhibitor:
                self.inhibitor.stop()
            hw_end = C.hardware_snapshot()
            C.write_json_once(os.path.join(self.dir, "hardware_end.json"), hw_end)
            C.write_json_once(os.path.join(self.dir, "agents_end.json"), Mh.agent_processes())
            seg.update(end_utc=C.utc_now(), end=end_note)
            self.save_state()
            summary = {"campaign": self.cid, "segments": self.state["segments"], "start_utc": self.state["segments"][0]["start_utc"],
                       "end_utc": seg["end_utc"], "end": end_note,
                       "runs": [{k: v for k, v in r.items() if k != "dir"} for r in self.runs], "gates": self.gates,
                       "events": self.state["events"]}
            C.write_json_once(os.path.join(self.dir, "campaign_summary.json"), summary)
            self.write_campaign_md(self.hs, self.hw, f"{end_note} at {seg['end_utc']}; {len(self.runs)} runs in the final set; "
                                                      f"throttle counts start {self.hw['throttle_count']} end {hw_end['throttle_count']}")
            if os.path.exists(self.marker):
                os.remove(self.marker)
            self.log(f"done: {end_note}")
        return rc


def _strip(args, opt):
    """Remove `opt value` from an argv list."""
    out, skip = [], False
    for x in args:
        if skip:
            skip = False
        elif x == opt:
            skip = True
        else:
            out.append(x)
    return out


def supervise(argv, a, cfg):
    """Keep the campaign alive: run it as a child; if the child dies abnormally (killed by a signal, e.g. OOM kill, or crash rc 9)
    restart it with --resume (max 3 restarts, 60 s apart). A deliberate stop (SIGTERM to this process) is forwarded and ends it."""
    if a.resume:                    # the resumed campaign's own config / matrix (a stage-2 campaign must not be read with the stage-1 default)
        saved = C.read_json(os.path.join(a.resume, "campaign_state.json"))["args"]
        a.config, a.matrix, a.dry = saved["config"], saved["matrix"], saved["dry"]
    cfg = load_cfg(a)
    cid = make_cid(cfg, a) if not a.resume else C.read_json(os.path.join(a.resume, "campaign_state.json"))["cid"]
    cdir = os.path.abspath(a.resume) if a.resume else os.path.join(results_root(cfg, a), cid)
    base = [x for x in argv if x != "--supervise"]
    child_cmd = [sys.executable, "-I", "-B", os.path.abspath(__file__)] + base
    if not a.resume and "--campaign-id" not in base:
        child_cmd += ["--campaign-id", cid]
    state = {"child": None, "stop": False}

    def fwd(signum, frame):
        state["stop"] = True
        if state["child"] and state["child"].poll() is None:
            state["child"].send_signal(signal.SIGTERM)
    for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(s, fwd)
    restarts = 0
    while True:
        state["child"] = subprocess.Popen(child_cmd)
        rc = state["child"].wait()
        print(f"{C.utc_now()} supervisor: campaign child ended rc={rc}", flush=True)
        if state["stop"] or not (rc < 0 or rc == 9) or restarts >= 3:
            if rc < 0 or rc == 9:
                print(f"{C.utc_now()} supervisor: giving up (restarts {restarts}); resume by hand: campaign.py --resume {cdir}", flush=True)
            return 5 if state["stop"] and rc in (0, 5) else (rc if rc >= 0 else 9)
        restarts += 1
        t_wake = time.time() + float(os.environ.get("B2_SUPERVISE_PAUSE_S", "60"))
        while time.time() < t_wake and not state["stop"]:
            time.sleep(1)
        if state["stop"]:               # stopped during the pause: never start a new child (systemd would kill only us)
            print(f"{C.utc_now()} supervisor: stop requested during the restart pause; not restarting (resumable)", flush=True)
            return 5
        if not os.path.exists(os.path.join(cdir, "campaign_state.json")):
            print(f"{C.utc_now()} supervisor: child died before the campaign dir existed; not restarting", flush=True)
            return 9
        print(f"{C.utc_now()} supervisor: restart {restarts}/3 with --resume", flush=True)
        child_cmd = [sys.executable, "-I", "-B", os.path.abspath(__file__)] + _strip(base, "--campaign-id") + ["--resume", cdir]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["preflight", "main", "all"], default="all")
    ap.add_argument("--dry", action="store_true", help="tiny profile (L<=10), record-only gates (2 s), no shield, 1 round")
    ap.add_argument("--no-pin", action="store_true", help="with --dry only: no taskset")
    ap.add_argument("--campaign-id", default=None)
    ap.add_argument("--resume", default=None, metavar="CAMPAIGN_DIR", help="continue an interrupted campaign (same matrix, order, settings)")
    ap.add_argument("--supervise", action="store_true", help="restart the campaign with --resume if it dies abnormally (max 3 times)")
    ap.add_argument("--results-root", default=None, help="override config results_root (must not be under home)")
    B3 = os.path.join(REPO, "benchmarks", "B3")
    ap.add_argument("--config", default=os.path.join(B3, "round4_config.json"))
    ap.add_argument("--params", default=os.path.join(B3, "params_round4.json"))
    ap.add_argument("--matrix", default=os.path.join(B3, "matrix_round4_s1.json"), help="matrix_round4_s1.json (stage 1) or matrix_round4_s2.json (stage 2)")
    ap.add_argument("--shield", choices=["on", "dry", "off"], default="on")
    ap.add_argument("--gate-mode", choices=["enforce", "record"], default="enforce")
    ap.add_argument("--gate-window", type=float, default=30.0)
    ap.add_argument("--gate-max-wait-s", type=float, default=1800.0)
    ap.add_argument("--not-after", default=None, help="UTC 'YYYY-MM-DDTHH:MM:SSZ': no run starts whose timeout would end later")
    ap.add_argument("--gate-threshold", action="append", default=[], metavar="KEY=VALUE",
                    help="override one idle-gate threshold for every run (e.g. swap_pages_max=64); default = plan values")
    ap.add_argument("--allow-dirty", action="store_true", help="development only; the campaign log records it")
    ap.add_argument("--allow-sha-change", action="store_true", help="resume although harness/params/matrix changed (recorded)")
    a = ap.parse_args()
    dry = a.dry or bool(a.resume and C.read_json(os.path.join(a.resume, "campaign_state.json"))["args"]["dry"])
    if not dry:
        os.sched_setaffinity(0, {0})        # start CPU 0; run_new re-pins the campaign to the harness CPU of each N (N >= 8: CPU 8)
    if a.supervise:
        sys.exit(supervise(sys.argv[1:], a, None))
    sys.exit(Campaign(a).execute())


if __name__ == "__main__":
    main()
