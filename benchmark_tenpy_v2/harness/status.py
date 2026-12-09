"""harness/status.py: read-only status of a running (or finished) round-4 campaign for periodic status checks (stdlib only, a few small file reads).

  nice -n 19 taskset -c <campaign CPU> <py> -I -B harness/status.py <campaign dir> [--light]

Prints: campaign id, marker (alive pid?), segment, run k/n (final attempts / planned specs), current run (spec key = arm/S/N, attempt, elapsed), its current
level and sweep (last line of its progress.jsonl in the work dir; skipped with --light: use --light while a run with N >= 8 is active and post from the last
read), counts per status and flags of finished runs, last gates, last EVENT lines, ETA = remaining runs x mean wall of the finished main runs (rough).
Reads only: campaign_state.json, runs.jsonl, campaign.log (tail), the marker file and (without --light) one progress.jsonl tail. Writes nothing.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import common as C   # noqa: E402


def tail(path, n):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 64 * 1024))
            return f.read().decode(errors="replace").splitlines()[-n:]
    except OSError:
        return []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("campaign_dir")
    ap.add_argument("--light", action="store_true", help="do not read the running run's progress.jsonl (use during N >= 8 runs)")
    a = ap.parse_args()
    cd = os.path.abspath(a.campaign_dir)
    st = C.read_json(os.path.join(cd, "campaign_state.json"))
    args = st["args"]
    cfg = C.load_config(args["config"], C.read_json(args["matrix"]).get("stage"))
    m = C.read_json(args["matrix"])
    dry = args["dry"]
    marker = cfg.get("marker_file_dry" if dry else "marker_file")
    mk = C.read_text(marker, "") or ""
    pid = next((int(t[4:]) for t in mk.split() if t.startswith("pid=") and t[4:].isdigit()), None)
    alive = bool(pid and os.path.exists(f"/proc/{pid}"))
    rounds = m["rounds"][: m["dry"]["rounds"]] if dry else m["rounds"]
    planned = (len(m["preflight"]) if args["phase"] in ("preflight", "all") else 0) + (sum(len(r) for r in rounds) + len(m.get("extra", []))
                                                                                         if args["phase"] in ("main", "all") else 0)
    recs = {}
    for r in C.read_jsonl(os.path.join(cd, "runs.jsonl")):
        recs.setdefault(r.get("run_id"), {}).update(r)
    done = [r for r in recs.values() if r.get("status") in ("ok", "timeout", "invalid", "failed", "killed_mem_rss", "killed_mem_available")]
    final_specs = {r["spec_key"] for r in done if r.get("spec_key")}
    running = [r for r in recs.values() if r.get("event") == "start" and "status" not in r and r.get("spec_key") not in final_specs] if alive else []
    walls = [r["wall_s"] for r in done if r.get("wall_s") and not str(r.get("spec_key", "")).startswith("g1/")]
    cnt = {}
    for r in done:
        cnt[r["status"]] = cnt.get(r["status"], 0) + 1
    flags = {}
    for r in done:
        for f in r.get("flags") or []:
            flags[f] = flags.get(f, 0) + 1
    print(f"campaign {st['cid']}  dir {cd}")
    print(f"marker: {'ALIVE pid ' + str(pid) if alive else ('stale/absent (pid ' + str(pid) + ' dead)' if pid else 'absent')}; segments {len(st['segments'])}; "
          f"last segment end: {st['segments'][-1].get('end') if st['segments'] else '-'}")
    print(f"runs: {len(final_specs)} finished specs of ~{planned} planned (reruns extra); statuses {cnt}; flags {flags or 'none'}")
    for r in running[-1:]:
        sk = r.get("spec_key", "?")
        el = time.time() - time.mktime(time.strptime(r["utc"], "%Y-%m-%dT%H:%M:%SZ")) + time.timezone if r.get("utc") else None
        line = f"current: {sk} attempt {r.get('attempt')} run {r.get('run_id')} elapsed {int(el)} s" if el is not None else f"current: {sk}"
        if not a.light:
            wd = cfg.get("workdir_dry" if dry else "workdir")
            for rec in reversed(tail(os.path.join(wd, str(r.get("run_id")), "progress.jsonl"), 3)):
                try:
                    p = json.loads(rec)
                except ValueError:
                    continue
                line += f"; last record: {p.get('type')} D={p.get('D')} sweep idx={p.get('idx')}"
                break
        print(line)
    if walls and planned > len(final_specs):
        print(f"ETA (rough): {(planned - len(final_specs)) * sum(walls) / len(walls) / 3600:.1f} h = remaining runs x mean main-run wall {sum(walls) / len(walls):.0f} s")
    for ln in [l for l in tail(os.path.join(cd, "campaign.log"), 400) if " GATE " in l][-4:]:
        print("gate:", ln[:200])
    for ln in [l for l in tail(os.path.join(cd, "campaign.log"), 400) if " EVENT " in l][-3:]:
        print("event:", ln[:200])
    print("log tail:")
    for ln in tail(os.path.join(cd, "campaign.log"), 3):
        print("  ", ln[:200])


if __name__ == "__main__":
    main()
