"""harness/common.py: shared helpers of the benchmark harness (stdlib only).

IDs, UTC stamps, write-once JSON, sha256, git state, /proc and /sys readers, hardware snapshot.
Used by run_one.py, campaign.py, machine.py (harness side, any python >= 3.8) and by the driver (imported by path).
Plans: kept outside this repository.
"""
import datetime as _dt
import hashlib
import json
import os
import platform
import secrets
import socket
import subprocess

FORBIDDEN_PREFIXES = tuple(sorted({os.path.realpath(os.path.expanduser("~")), os.path.realpath(os.environ.get("HOME", "~"))}))   # home (quota); harness code may live there, data never


def utc_now():
    """ISO-8601 UTC with seconds and 'Z'."""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_stamp():
    """Compact UTC stamp for IDs and file names: 20261203T220512Z."""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def new_id(prefix):
    """<prefix>-<UTC stamp>-<6 hex>, e.g. R-B2-20261203T220512Z-3fa91c (GUIDE R1)."""
    return f"{prefix}-{utc_stamp()}-{secrets.token_hex(3)}"


def assert_not_home(path, what="path"):
    """Refuse to write data under the home directory (quota, NFS). BENCH_ALLOW_HOME=1 disables the check (e.g. a laptop test run)."""
    p = os.path.realpath(path)
    for pre in (() if os.environ.get("BENCH_ALLOW_HOME") == "1" else FORBIDDEN_PREFIXES):
        if p == pre or p.startswith(pre + "/"):
            raise SystemExit(f"refusing to write {what} under home: {path} -> {p}")
    return p


def write_json_once(path, obj):
    """Write JSON; refuse to overwrite (results are write-once, GUIDE R26)."""
    if os.path.exists(path):
        raise FileExistsError(f"write-once file exists: {path}")
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=False, default=str)
        f.write("\n")
    os.replace(tmp, path)


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
        f.write("\n")
    os.replace(tmp, path)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def expand_vars(obj):
    """Expand ${VAR} in every string (keys and values) of a JSON structure from the process environment. The configs of this repository use
    ${BENCH_WORK} (work/results root), ${BENCH_ENV_V1} / ${BENCH_ENV_V2} (env prefixes; python = <prefix>/bin/python) and ${BENCH_SCRATCH}
    (local disk for run directories). A variable that is not set is an error (no silent fallback to a wrong path)."""
    if isinstance(obj, str):
        out = os.path.expandvars(obj)
        if "${" in out:
            raise SystemExit(f"config: environment variable not set in {obj!r}; set BENCH_WORK, BENCH_ENV_V1, BENCH_ENV_V2, BENCH_SCRATCH (see README.md)")
        return out
    if isinstance(obj, list):
        return [expand_vars(x) for x in obj]
    if isinstance(obj, dict):
        return {expand_vars(k): expand_vars(v) for k, v in obj.items()}
    return obj


def load_config(path, stage=None):
    """Config JSON; the keys of cfg['stages'][stage] (plan, campaign_tag, template, run_prefix, ...) overlay the top level (round 4: s1 / s2)."""
    cfg = expand_vars(read_json(path))
    cfg = dict(cfg, **((cfg.get("stages") or {}).get(stage or "", {})))
    cfg["_stage"] = stage
    return cfg


def thread_set(cfg, n, dry=False):
    """CPU set and machine protocol for N threads (cfg['thread_sets'], or cfg['dry_thread_sets'] for dry runs): dict with cpus, harness_cpu,
    sibling_cpus, check_siblings, shield ('on'|'off'), shield_keep_free."""
    sets = cfg["dry_thread_sets"] if dry else cfg["thread_sets"]
    if str(n) not in sets:
        raise SystemExit(f"no CPU set configured for N = {n} threads (known: {sorted(k for k in sets if k.isdigit())})")
    return dict(sets[str(n)], N=int(n))


def cpu_str(cpus):
    """[1, 2, 3, 4] -> '1,2,3,4' (taskset -c / driver --expect-cpus)."""
    return ",".join(str(c) for c in sorted(cpus))


def append_jsonl(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj, default=str) + "\n")
        f.flush()


def read_jsonl(path):
    out = []
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    out.append({"_unparsable": line[:200]})
    return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(args, timeout=60):
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip() if r.returncode == 0 else f"<rc={r.returncode}> {r.stderr.strip()[:300]}"
    except Exception as exc:  # noqa: BLE001  (snapshot helpers never raise)
        return f"<error {type(exc).__name__}: {exc}>"


def git_state(path):
    """HEAD and porcelain status without touching the index (--no-optional-locks)."""
    head = run_cmd(["git", "--no-optional-locks", "-C", path, "rev-parse", "HEAD"])
    status = run_cmd(["git", "--no-optional-locks", "-C", path, "status", "--porcelain"])
    branch = run_cmd(["git", "--no-optional-locks", "-C", path, "rev-parse", "--abbrev-ref", "HEAD"])
    return {"path": path, "head": head, "branch": branch, "dirty": bool(status), "status_porcelain": status[:2000]}


# ---------------------------------------------------------------- /proc and /sys readers (cheap, no psutil)
def read_text(path, default=None):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return default


def cpu_times():
    """{cpu: (busy_jiffies, total_jiffies)} for 'cpu' (all) and every 'cpuN'."""
    out = {}
    for line in (read_text("/proc/stat", "") or "").splitlines():
        if not line.startswith("cpu"):
            continue
        parts = line.split()
        vals = [int(x) for x in parts[1:]]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)        # idle + iowait
        total = sum(vals[:8])                                    # without guest (already in user)
        out[parts[0]] = (total - idle, total)
    return out


def busy_fraction(t0, t1, cpu):
    b0, a0 = t0[cpu]
    b1, a1 = t1[cpu]
    return (b1 - b0) / (a1 - a0) if a1 > a0 else 0.0


def meminfo():
    out = {}
    for line in (read_text("/proc/meminfo", "") or "").splitlines():
        k, _, v = line.partition(":")
        out[k] = int(v.split()[0]) if v.split() else 0           # kB
    return out


def vmstat(keys=("pswpin", "pswpout")):
    out = {}
    for line in (read_text("/proc/vmstat", "") or "").splitlines():
        k, _, v = line.partition(" ")
        if k in keys:
            out[k] = int(v)
    return out


def loadavg():
    return [float(x) for x in (read_text("/proc/loadavg", "0 0 0") or "0 0 0").split()[:3]]


def cpu_freq_khz(cpu):
    v = read_text(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq")
    return int(v) if v and v.strip().isdigit() else None


def throttle_count(cpu):
    v = read_text(f"/sys/devices/system/cpu/cpu{cpu}/thermal_throttle/core_throttle_count")
    return int(v) if v and v.strip().isdigit() else None


def coretemp_package_c():
    """Package temperature (deg C) from hwmon 'coretemp', None if not readable."""
    base = "/sys/class/hwmon"
    try:
        for h in sorted(os.listdir(base)):
            if (read_text(f"{base}/{h}/name", "") or "").strip() != "coretemp":
                continue
            for fn in sorted(os.listdir(f"{base}/{h}")):
                if fn.endswith("_label") and "Package" in (read_text(f"{base}/{h}/{fn}", "") or ""):
                    v = read_text(f"{base}/{h}/{fn.replace('_label', '_input')}")
                    return int(v) / 1000.0 if v else None
    except OSError:
        pass
    return None


def proc_status(pid):
    out = {}
    for line in (read_text(f"/proc/{pid}/status", "") or "").splitlines():
        k, _, v = line.partition(":")
        out[k] = v.strip()
    return out


def proc_kb(pid, key):
    v = proc_status(pid).get(key, "")
    return int(v.split()[0]) if v else None


def proc_tree(root_pid):
    """root pid and all descendants (via /proc/*/stat ppid)."""
    children = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        st = read_text(f"/proc/{d}/stat")
        if not st:
            continue
        try:
            ppid = int(st.rsplit(")", 1)[1].split()[1])
        except (IndexError, ValueError):
            continue
        children.setdefault(ppid, []).append(int(d))
    out, todo = [], [root_pid]
    while todo:
        p = todo.pop()
        out.append(p)
        todo.extend(children.get(p, []))
    return out


def process_table():
    """{pid: (uid, comm, cmdline[:200], utime+stime jiffies)} for all processes."""
    out = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        st = read_text(f"/proc/{d}/stat")
        if not st:
            continue
        try:
            comm = st[st.index("(") + 1: st.rindex(")")]
            rest = st.rsplit(")", 1)[1].split()
            jiff = int(rest[11]) + int(rest[12])
            uid = os.stat(f"/proc/{d}").st_uid
        except (ValueError, IndexError, OSError):
            continue
        cmd = (read_text(f"/proc/{d}/cmdline", "") or "").replace("\0", " ").strip()[:200]
        out[int(d)] = (uid, comm, cmd, jiff)
    return out


def hardware_snapshot():
    """Hardware/OS facts for the campaign log (R2, R7); read-only, no root needed."""
    cpu3 = "/sys/devices/system/cpu/cpu3/cpufreq"
    snap = {
        "utc": utc_now(),
        "hostname": socket.getfqdn(),
        "uname": " ".join(platform.uname()),
        "os_release": (read_text("/etc/os-release", "") or "").splitlines()[:2],
        "lscpu": run_cmd(["lscpu"]),
        "meminfo_kB": {k: v for k, v in meminfo().items() if k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree")},
        "governor_cpu3": (read_text(f"{cpu3}/scaling_governor", "") or "").strip(),
        "epp_cpu3": (read_text(f"{cpu3}/energy_performance_preference", "") or "").strip(),
        "max_freq_cpu3_khz": (read_text(f"{cpu3}/cpuinfo_max_freq", "") or "").strip(),
        "no_turbo": (read_text("/sys/devices/system/cpu/intel_pstate/no_turbo", "") or "").strip(),
        "smt_active": (read_text("/sys/devices/system/cpu/smt/active", "") or "").strip(),
        "thp": (read_text("/sys/kernel/mm/transparent_hugepage/enabled", "") or "").strip(),
        "microcode": next((l for l in (read_text("/proc/cpuinfo", "") or "").splitlines() if l.startswith("microcode")), ""),
        "throttle_count": {c: throttle_count(c) for c in (3, 11)},
        "throttle_count_all": {c: throttle_count(c) for c in range(os.cpu_count() or 0)},
        "cpu_freq_khz_all": {c: cpu_freq_khz(c) for c in range(os.cpu_count() or 0)},
        "smt_siblings": {c: (read_text(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list", "") or "").strip() for c in range(os.cpu_count() or 0)},
        "coretemp_package_c": coretemp_package_c(),
        "loadavg": loadavg(),
        "swap": vmstat(),
        "who": run_cmd(["who"]),
        "df": run_cmd(["df", "-h", os.environ.get("BENCH_SCRATCH", "/scratch"), os.environ.get("BENCH_WORK", ".")]),
        "top_cpu": run_cmd(["ps", "-eo", "pid,user,pcpu,pmem,comm", "--sort=-pcpu"])[:3000],
    }
    return snap


def assemble_levels(records):
    """progress.jsonl records -> list of levels, each the 'level' record plus its 'sweeps' (works for killed runs)."""
    levels, cur = [], {}
    for r in records:
        t = r.get("type")
        if t == "sweep":
            cur.setdefault(r["D"], []).append(r)
        elif t == "level":
            lv = dict(r)
            lv["sweeps"] = cur.pop(r["D"], [])
            lv["complete"] = True
            levels.append(lv)
        elif t == "skip":
            levels.append({"D": r["D"], "skipped": r, "sweeps": [], "complete": False})
    for D, sw in cur.items():                           # level cut by timeout/kill
        levels.append({"D": D, "sweeps": sw, "complete": False})
    return levels
