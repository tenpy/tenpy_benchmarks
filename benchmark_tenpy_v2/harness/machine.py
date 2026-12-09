"""harness/machine.py: idle gate, process checks, CPU shield and sleep inhibitor of the B2 harness (stdlib only).

Plans: EXEC_PLAN_round1_optionA.md section 6 (machine protocol on the benchmark host); round 2: EXEC_PLAN_round2_v2matched.md section 7.
- idle_gate(): one window over /proc (CPU 3/11 idle, machine busy, loadavg, deny-list and agent processes,
  MemAvailable, swap activity, local scratch free, results-disk free, package temperature) -> dict with 'pass' and 'failures'.
- Shield: re-pin the owner's own processes/threads away from the benchmark CPUs and restore the masks afterwards.
  Round 2: the masks are PERSISTED in a state file right after apply() (round 1 lost the in-memory masks after a hard kill);
  restore() works from that file, also from a later process (campaign resume, or `python machine.py restore-shield <file>`).
- SleepInhibitor: `systemd-inhibit` holder that lives exactly as long as the campaign process (released also after SIGKILL).
"""
import os
import re
import shutil
import subprocess
import sys
import time

try:
    from . import common as C          # package import (tests)
except ImportError:                    # script import; `-I` drops the script dir from sys.path, so add it
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import common as C

BENCH_CPU = 3
SIBLING_CPU = 11
HARNESS_CPU = 0
CLK_TCK = os.sysconf("SC_CLK_TCK")
NCPU = os.cpu_count()

# deny list: any of these above 2 % CPU during the window fails the gate
DENY_RE = re.compile(r"^(firefox|Isolated Web Co|Web Content|chrome|chromium|jupyter.*|code|julia|conda|mamba|micromamba|pip.*|"
                     r"cmake|ninja|make|cc1plus|cc1|ld|ld\.gold|nvcc|rsync|tar|zstd|gzip|xz|python.*)$")
# agent tooling: above 5 % CPU fails the gate (an agent session is issuing commands or thinking with tools)
AGENT_RE = re.compile(r"^(claude|orca-ide|orca|node|codex|opencode|omp|bun)$")

DEFAULT_THRESHOLDS = {
    "cpu_bench_idle_min": 0.98,      # CPU 3 idle fraction
    "cpu_sibling_idle_min": 0.95,    # CPU 11
    "machine_busy_max_cpus": 0.75,   # all 16 CPUs, CPU-equivalents, without our own tree
    "loadavg1_max": 1.0,
    "deny_proc_cpu_max": 0.02,
    "agent_proc_cpu_max": 0.05,
    "mem_available_min_gib": 12.0,
    "scratch_free_min_gib": 50.0,
    "coretemp_max_c": 60.0,
    "swap_pages_max": 0,             # pswpin + pswpout in the window (plan: 0); override with campaign.py --gate-threshold
    "results_free_min_gib": 5.0,     # free space on the results filesystem (statvfs; NFS quota is probed separately by campaign.py)
}


def _own_tree():
    return set(C.proc_tree(os.getpid())) | {os.getppid()}


def idle_gate(window_s=30.0, thresholds=None, exclude_pids=(), scratch=os.environ.get("BENCH_SCRATCH", "/scratch"), results_path=None, bench_cpus=(BENCH_CPU,),
              sibling_cpus=(SIBLING_CPU,)):
    """Measure one window and evaluate the thresholds. Never raises; returns a JSON-able dict.
    Round 4 (N threads): EVERY benchmark CPU must be >= cpu_bench_idle_min idle, every kept-free sibling >= cpu_sibling_idle_min (sibling_cpus = () for
    N >= 8: none are free); `cpu_bench_idle` / `cpu_sibling_idle` stay the minimum over the sets (older key names), `*_each` list every CPU."""
    th = dict(DEFAULT_THRESHOLDS, **(thresholds or {}))
    excl = set(exclude_pids) | _own_tree()
    t0, p0, s0, utc0 = C.cpu_times(), C.process_table(), C.vmstat(), C.utc_now()
    time.sleep(window_s)
    t1, p1, s1 = C.cpu_times(), C.process_table(), C.vmstat()
    dt = window_s
    procs = []
    own_busy = 0.0
    for pid, (uid, comm, cmd, j1) in p1.items():
        if pid not in p0:
            continue
        frac = (j1 - p0[pid][3]) / CLK_TCK / dt
        if pid in excl:
            own_busy += frac
            continue
        if frac > 0.005:
            procs.append({"pid": pid, "uid": uid, "comm": comm, "cpu": round(frac, 4), "cmd": cmd[:120]})
    procs.sort(key=lambda p: -p["cpu"])
    mi = C.meminfo()
    ds = {k: s1.get(k, 0) - s0.get(k, 0) for k in s1}
    try:
        scratch_free = shutil.disk_usage(scratch).free / 2**30
    except OSError:
        scratch_free = None
    results_free = None
    if results_path:
        try:
            results_free = shutil.disk_usage(results_path).free / 2**30
        except OSError:
            results_free = None
    r = {
        "utc_start": utc0, "utc_end": C.utc_now(), "window_s": window_s, "thresholds": th,
        "bench_cpus": list(bench_cpus), "sibling_cpus": list(sibling_cpus),
        "cpu_bench_idle_each": {str(c): round(1 - C.busy_fraction(t0, t1, f"cpu{c}"), 4) for c in bench_cpus},
        "cpu_sibling_idle_each": {str(c): round(1 - C.busy_fraction(t0, t1, f"cpu{c}"), 4) for c in sibling_cpus},
        "machine_busy_cpus": round(C.busy_fraction(t0, t1, "cpu") * NCPU - own_busy, 3),
        "own_tree_busy_cpus": round(own_busy, 3),
        "loadavg": C.loadavg(),
        "mem_available_gib": round(mi.get("MemAvailable", 0) / 2**20, 2),
        "swap_used_mib": round((mi.get("SwapTotal", 0) - mi.get("SwapFree", 0)) / 1024, 1),
        "swap_activity": ds,
        "scratch_free_gib": None if scratch_free is None else round(scratch_free, 1),
        "results_free_gib": None if results_free is None else round(results_free, 1),
        "coretemp_package_c": C.coretemp_package_c(),
        "top_procs": procs[:12],
    }
    r["cpu_bench_idle"] = min(r["cpu_bench_idle_each"].values()) if r["cpu_bench_idle_each"] else None
    r["cpu_sibling_idle"] = min(r["cpu_sibling_idle_each"].values()) if r["cpu_sibling_idle_each"] else None
    fails = []
    for c, v in r["cpu_bench_idle_each"].items():
        if v < th["cpu_bench_idle_min"]:
            fails.append(f"cpu{c} idle {v}")
    for c, v in r["cpu_sibling_idle_each"].items():
        if v < th["cpu_sibling_idle_min"]:
            fails.append(f"sibling cpu{c} idle {v}")
    if r["machine_busy_cpus"] > th["machine_busy_max_cpus"]:
        fails.append(f"machine busy {r['machine_busy_cpus']} CPUs")
    if r["loadavg"][0] >= th["loadavg1_max"]:
        fails.append(f"loadavg1 {r['loadavg'][0]}")
    for p in procs:
        if DENY_RE.match(p["comm"]) and p["cpu"] > th["deny_proc_cpu_max"]:
            fails.append(f"deny-list process {p['comm']}({p['pid']}) {p['cpu']}")
        if AGENT_RE.match(p["comm"]) and p["cpu"] > th["agent_proc_cpu_max"]:
            fails.append(f"agent process {p['comm']}({p['pid']}) {p['cpu']}")
    if r["mem_available_gib"] < th["mem_available_min_gib"]:
        fails.append(f"MemAvailable {r['mem_available_gib']} GiB")
    if sum(abs(v) for v in ds.values()) > th["swap_pages_max"]:
        fails.append(f"swap activity {ds}")
    if r["scratch_free_gib"] is not None and r["scratch_free_gib"] < th["scratch_free_min_gib"]:
        fails.append(f"scratch ({scratch}) free {r['scratch_free_gib']} GiB")
    if r["results_free_gib"] is not None and r["results_free_gib"] < th["results_free_min_gib"]:
        fails.append(f"results disk free {r['results_free_gib']} GiB")
    if r["coretemp_package_c"] is not None and r["coretemp_package_c"] >= th["coretemp_max_c"]:
        fails.append(f"coretemp {r['coretemp_package_c']} C")
    r["failures"] = fails
    r["pass"] = not fails
    return r


def agent_processes():
    """Agent tooling processes (any CPU): listed in the campaign log at start and end."""
    out = []
    for pid, (uid, comm, cmd, _j) in C.process_table().items():
        if AGENT_RE.match(comm):
            out.append({"pid": pid, "uid": uid, "comm": comm, "cmd": cmd[:120]})
    return out


# ------------------------------------------------------------------------------------------ shield
def boot_id():
    return (C.read_text("/proc/sys/kernel/random/boot_id", "") or "").strip()


class Shield:
    """Re-pin the owner's processes (same uid, all threads) off the benchmark CPU and its SMT sibling.

    The original masks are recorded in memory AND in `state_file` (written atomically right after apply()); restore() puts
    them back from memory or, in a new process, from the file. A thread is touched only if it still exists with the same
    start time and boot id (no TID reuse) and still has exactly the mask the shield set.
    mode: 'on' (apply), 'dry' (only list what would be moved), 'off'.
    """

    def __init__(self, mode="on", keep_free=(BENCH_CPU, SIBLING_CPU), state_file=None):
        self.mode = mode
        self.keep_free = set(keep_free)
        self.state_file = state_file
        self.saved = {}        # tid -> (original mask, mask we set, thread start time)
        self.report = {"mode": mode, "moved": 0, "skipped": 0, "errors": 0, "examples": []}

    # ---- persistence
    def save_state(self, restored_utc=None):
        if not self.state_file:
            return
        masks, table = {}, []
        for tid, (orig, new, start) in self.saved.items():
            ids = []
            for m in (orig, new):
                key = ",".join(map(str, m))
                masks.setdefault(key, len(masks))
                ids.append(masks[key])
            table.append([tid, ids[0], ids[1], start])
        C.write_json(self.state_file, {
            "schema": "b2-shield-state/1", "boot_id": boot_id(), "mode": self.mode, "keep_free": sorted(self.keep_free),
            "pid": os.getpid(), "applied_utc": self.report.get("applied_utc"), "restored_utc": restored_utc,
            "masks": {str(v): k for k, v in masks.items()}, "threads": table})

    def load_state(self, path=None):
        """Merge the threads recorded in the state file into self.saved. -> (n_loaded, note)."""
        path = path or self.state_file
        if not path or not os.path.exists(path):
            return 0, "no shield state file"
        try:
            st = C.read_json(path)
        except (OSError, ValueError) as exc:
            return 0, f"shield state file unreadable: {exc!r}"
        if st.get("boot_id") != boot_id():
            return 0, "shield state is from another boot: nothing to restore"
        masks = {int(k): [int(x) for x in v.split(",") if x] for k, v in st.get("masks", {}).items()}
        n = 0
        for tid, o, nw, start in st.get("threads", []):
            self.saved.setdefault(int(tid), (masks[o], masks[nw], start))
            n += 1
        return n, f"loaded {n} threads from {path} (applied {st.get('applied_utc')}, restored {st.get('restored_utc')})"

    # ---- apply / restore
    def apply(self, exclude_pids=(), only_pids=None):
        """only_pids: restrict to these pids (tests only)."""
        if self.mode == "off":
            return self.report
        uid = os.getuid()
        excl = set(exclude_pids) | _own_tree()
        allowed_all = set(range(NCPU)) - self.keep_free
        for pid_s in os.listdir("/proc"):
            if not pid_s.isdigit():
                continue
            pid = int(pid_s)
            try:
                if pid in excl or os.stat(f"/proc/{pid}").st_uid != uid or (only_pids is not None and pid not in only_pids):
                    continue
                tids = [int(t) for t in os.listdir(f"/proc/{pid}/task")]
            except OSError:
                continue
            for tid in tids:
                try:
                    mask = os.sched_getaffinity(tid)
                    if not (mask & self.keep_free):
                        self.report["skipped"] += 1
                        continue
                    new = (mask - self.keep_free) or allowed_all
                    if len(self.report["examples"]) < 10:
                        comm = (C.read_text(f"/proc/{pid}/comm", "") or "").strip()
                        self.report["examples"].append({"pid": pid, "tid": tid, "comm": comm, "from": sorted(mask), "to": sorted(new)})
                    if self.mode == "on":
                        start = _thread_start(pid, tid)
                        if start is None:            # thread ended between listing and now
                            continue
                        os.sched_setaffinity(tid, new)
                        self.saved[tid] = (sorted(mask), sorted(new), start)
                    self.report["moved"] += 1
                except OSError:
                    self.report["errors"] += 1
        self.report["applied_utc"] = C.utc_now()
        self.save_state()                            # persist BEFORE anything else can go wrong (hard kill, OOM kill)
        return self.report

    def restore(self):
        """Put back the recorded masks (memory first, plus whatever the state file still holds)."""
        self.load_state()
        restored = failed = changed = 0
        for tid, (mask, new, start) in list(self.saved.items()):
            try:
                if start is None or _thread_start(None, tid) != start:
                    failed += 1                  # thread ended (TID free or reused by another thread)
                elif sorted(os.sched_getaffinity(tid)) != new:
                    changed += 1                 # mask changed by someone else: leave it alone
                else:
                    os.sched_setaffinity(tid, set(mask))
                    restored += 1
            except OSError:
                failed += 1                      # thread ended meanwhile
            self.saved.pop(tid, None)
        self.report.update({"restored": restored, "restore_failed_gone": failed, "restore_skipped_mask_changed": changed,
                            "restored_utc": C.utc_now()})
        self.save_state(restored_utc=self.report["restored_utc"])
        return self.report


def _thread_start(pid, tid):
    """Start time (clock ticks since boot, /proc stat field 22) of thread `tid`; None if gone."""
    st = C.read_text(f"/proc/{pid}/task/{tid}/stat" if pid is not None else f"/proc/{tid}/stat")
    try:
        return int(st.rsplit(")", 1)[1].split()[19])
    except (AttributeError, IndexError, ValueError):
        return None


# ------------------------------------------------------------------------------------------ sleep inhibitor
class SleepInhibitor:
    """Hold a logind block inhibitor (sleep + idle) for as long as this process lives: `systemd-inhibit ... tail --pid=<us> -f
    /dev/null` exits when we die (also after SIGKILL), which releases the lock. Failure is not fatal (logged by the caller)."""

    def __init__(self, why):
        self.why = why
        self.proc = None
        self.note = "not started"

    def start(self):
        exe = shutil.which("systemd-inhibit")
        if not exe:
            self.note = "systemd-inhibit not found"
            return self.note
        try:
            self.proc = subprocess.Popen([exe, "--what=sleep:idle", "--who=b2-campaign", f"--why={self.why}", "--mode=block",
                                          "tail", f"--pid={os.getpid()}", "-f", "/dev/null"],
                                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                         start_new_session=True)
            time.sleep(0.5)
            self.note = "inhibitor running" if self.proc.poll() is None else f"systemd-inhibit exited rc={self.proc.returncode}"
        except OSError as exc:
            self.note = f"cannot start systemd-inhibit: {exc!r}"
        return self.note

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def main():
    """python -I -B harness/machine.py restore-shield <state file>   (manual cleanup after a hard kill)"""
    if len(sys.argv) == 3 and sys.argv[1] == "restore-shield":
        sh = Shield("on", state_file=sys.argv[2])
        n, note = sh.load_state()
        print(note)
        print(sh.restore() if n else "nothing to restore")
        return 0
    print(main.__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
