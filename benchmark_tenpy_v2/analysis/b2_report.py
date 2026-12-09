"""b2_report.py: tables and figures of a B2 campaign (round 1: EXEC_PLAN_round1_optionA.md section 10; round 2: EXEC_PLAN_round2_v2matched.md
section 8; round 3: EXEC_PLAN_round3_mirror.md, codes v1, v2m and v2mm = v2m + mirror order: the table adds the ratio v2mm/v1 and
v2mm/v2m, gate files g2-*.json and eq-*.json both define invalid levels). Round 2 (codes v1 and v2m = tenpy v2-matched) is detected from the run data: the table compares v1 with v2m, adds the
dtype, peak RSS, CPU 3 median clock per point and the n / rerun runs per point; only runs that are
`ok` or `timeout` and not `interrupted` enter, rerun pairs (round 99) count as additional processes and are listed in the sidecar.

  <tenpyv2bench python> -I -B analysis/b2_report.py --campaign-dir ${BENCH_WORK}/b2r2/results/dev/<campaign>

Reads every <run>/result.json and gates/*.json of the campaign; writes into <campaign>/analysis/<UTC stamp>/:
  F-<cid>-1.md / .csv   per (code, S, D): n processes, median/min/max of the per-process median plateau sweep time,
                        median matvec time at the central bond, v2/v1 slowdown with band, flags
  F-<cid>-2.png         t_sweep vs D (log-log), v1 and v2, S = 1/2 and S = 1 (v1ext points open markers)
  F-<cid>-3.png         slowdown t_v2 / t_v1 vs D with band
  F-<cid>-N.json        sidecar per figure/table: campaign, plan, pin, harness SHA, run IDs used, excluded runs and why
Only complete plateau levels of runs with status ok/timeout enter; noisy runs are kept and flagged (R24).
"""
import argparse
import csv
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.normpath(os.path.join(HERE, "..", "harness"))]
import common as C   # noqa: E402


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    return None if not n else (xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2]))


def g2_invalid(cdir):
    """(run_id, D) pairs of a failed G2 level: invalid in the analysis until explained (EXEC_PLAN section 7)."""
    import re
    bad = {}
    for f in glob.glob(os.path.join(cdir, "gates", "g2-*.json")) + glob.glob(os.path.join(cdir, "gates", "eq-*.json")):
        g = C.read_json(f)
        runs = [os.path.basename(os.path.normpath(g.get("inputs", {}).get(k) or "")) for k in ("v1", "v2")]
        for msg in g.get("failures", []):
            m = re.match(r"D=(\d+):", msg)
            for rid in runs:
                if m:
                    bad.setdefault((rid, int(m.group(1))), []).append(msg)
    return bad


def level_freq_ghz(cdir, r, lv):
    """Median CPU-3 clock (GHz) over the 1 Hz samples inside the measured sweeps of a level; None if < 3 samples (short sweeps)."""
    import datetime as dt
    try:
        t0 = dt.datetime.strptime(r["time"]["proc_start_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()
        sp = os.path.join(cdir, r["identity"]["run_id"], "sampler.jsonl")
        samp = [(t0 + x["t"], x["freq_khz"]) for x in C.read_jsonl(sp) if x.get("freq_khz")]
        wins = []
        for sw in lv["sweeps"]:
            if sw["measured"]:
                end = dt.datetime.strptime(sw["utc_end"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()
                wins.append((end - sw["t_sweep_ns"] / 1e9, end))
        fr = [f for t, f in samp if any(a <= t <= b for a, b in wins)]
        return median(fr) / 1e6 if len(fr) >= 3 else None
    except (OSError, KeyError, ValueError, TypeError):
        return None


def collect(cdir):
    pts, used, excluded = {}, [], []
    bad = g2_invalid(cdir)
    for f in sorted(glob.glob(os.path.join(cdir, "R-B2-*", "result.json"))):
        r = C.read_json(f)
        idt = r["identity"]
        if idt["arm"] not in ("common", "v1ext"):
            continue
        if idt["status"] not in ("ok", "timeout"):  # interrupted / failed / invalid / killed: never in the tables
            excluded.append({"run_id": idt["run_id"], "why": f"status {idt['status']}"})
            continue
        used.append(idt["run_id"])
        for lv in r["levels"]:
            if not lv.get("complete"):
                continue
            if not lv.get("plateau"):
                excluded.append({"run_id": idt["run_id"], "D": lv["D"], "why": "not-plateau"})
                continue
            if (idt["run_id"], int(lv["D"])) in bad:
                excluded.append({"run_id": idt["run_id"], "D": lv["D"], "why": "G2 fail: " + "; ".join(bad[(idt["run_id"], int(lv["D"]))])})
                continue
            key = (idt["arm"], idt["code"], float(idt["S"]), int(lv["D"]))
            mv = lv.get("components", {}).get("t_matvec_ns") or []
            i0 = lv.get("components", {}).get("i0")
            cen = [s["t_update_s"][k] for s in lv["sweeps"] if s["measured"] for k, i in enumerate(s["i0"]) if i == i0]
            pts.setdefault(key, []).append({"run_id": idt["run_id"], "t": median(lv["t_meas_s"]), "t_all": lv["t_meas_s"],
                                            "matvec_s": median(mv) / 1e9 if mv else None, "upd_center_s": median(cen),
                                            "flags": idt["flags"], "mps_dtype": lv.get("mps_dtype"), "E": lv.get("E_expect"),
                                            "round": idt.get("round"), "hwm_gb": max(s["hwm_kb"] for s in lv["sweeps"]) / 1048576.0,
                                            "freq_ghz": level_freq_ghz(cdir, r, lv), "adaptations": r.get("v2_adaptations")})
    return pts, used, excluded


def table(pts):
    rows = []
    for (arm, code, S, D), ps in sorted(pts.items()):
        ts = [p["t"] for p in ps]
        med = median(ts)
        rows.append({"arm": arm, "code": code, "S": S, "D": D, "n": len(ps), "t_med_s": med, "t_min_s": min(ts), "t_max_s": max(ts),
                     "spread": (max(ts) - min(ts)) / med if med else None,
                     "matvec_med_s": median([p["matvec_s"] for p in ps if p["matvec_s"] is not None]),
                     "upd_center_med_s": median([p["upd_center_s"] for p in ps if p["upd_center_s"] is not None]),
                     "mps_dtype": ps[0]["mps_dtype"], "noisy_runs": sum(any(f.startswith("noisy") for f in p["flags"]) for p in ps),
                     "peak_rss_gib_med": median([p["hwm_gb"] for p in ps]),
                     "freq_ghz_med": median([p["freq_ghz"] for p in ps if p["freq_ghz"] is not None]),
                     "n_rerun": sum(1 for p in ps if (p.get("round") or 0) >= 90),
                     "run_ids": [p["run_id"] for p in ps]})
    by = {(r["arm"], r["code"], r["S"], r["D"]): r for r in rows}
    for r in rows:
        if r["arm"] == "common" and r["code"] in ("v2", "v2m", "v2mm"):
            o = by.get(("common", "v1", r["S"], r["D"]))
            if o:
                r["ratio_v2_over_v1"] = r["t_med_s"] / o["t_med_s"]
                r["ratio_band"] = [r["t_min_s"] / o["t_max_s"], r["t_max_s"] / o["t_min_s"]]
        if r["arm"] == "common" and r["code"] == "v2mm":
            o = by.get(("common", "v2m", r["S"], r["D"]))
            if o:
                r["ratio_over_v2m"] = r["t_med_s"] / o["t_med_s"]
                r["ratio_over_v2m_band"] = [r["t_min_s"] / o["t_max_s"], r["t_max_s"] / o["t_min_s"]]
    return rows


def fmt(x, p=4):
    return "-" if x is None else (f"{x:.{p}g}" if isinstance(x, float) else str(x))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign-dir", required=True)
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    cdir = os.path.abspath(a.campaign_dir)
    cid = os.path.basename(cdir)
    out = C.assert_not_home(os.path.join(cdir, "analysis", C.utc_stamp()), "analysis output")
    os.makedirs(out)
    hs = C.read_json(os.path.join(cdir, "harness_state.json")) if os.path.exists(os.path.join(cdir, "harness_state.json")) else {}
    pts, used, excluded = collect(cdir)
    rows = table(pts)
    gates = [C.read_json(f) for f in sorted(glob.glob(os.path.join(cdir, "gates", "*.json")))]
    v2code = "v2mm" if any(k[1] == "v2mm" for k in pts) else ("v2m" if any(k[1] == "v2m" for k in pts) else "v2")
    v2codes = [c for c in ("v2", "v2m", "v2mm") if any(k[1] == c for k in pts)]
    adapt = sorted({str(p.get("adaptations")) for ps in pts.values() for p in ps if p["adaptations"] != "none"}) or ["none"]
    reruns = sorted({(p["run_id"], k[1], k[2]) for k, ps in pts.items() for p in ps if (p.get("round") or 0) >= 90})
    side = {"campaign": cid, "plan": {"v2mm": "B2.v2 + EXEC_PLAN_round3_mirror", "v2m": "B2.v2 + EXEC_PLAN_round2_v2matched"}.get(v2code, "B2.v2 + EXEC_PLAN_round1_optionA"),
            "v2_code": v2code, "v2_adaptations_in_data": adapt, "rerun_runs": [{"run_id": a, "code": b, "S": c} for a, b, c in reruns],
            "harness_sha": hs.get("git", {}).get("head"),
            "pin_sha256": hs.get("sha256", {}).get("pin"), "utc": C.utc_now(), "runs_used": used, "excluded": excluded,
            "gates": [{"gate": g.get("gate"), "pass": g.get("pass"), "failures": g.get("failures"), "soft": g.get("soft")} for g in gates]}
    # ---- F-1 table
    cols = ["arm", "code", "S", "D", "n", "n_rerun", "t_med_s", "t_min_s", "t_max_s", "spread", "matvec_med_s", "upd_center_med_s",
            "ratio_v2_over_v1", "ratio_band", "ratio_over_v2m", "ratio_over_v2m_band", "mps_dtype", "peak_rss_gib_med", "freq_ghz_med", "noisy_runs"]
    with open(os.path.join(out, f"F-{cid}-1.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols + ["run_ids"], extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    what = ("tenpy v2-matched (v2m: F1 explicit v1 contraction order, F2 float64 MPO) and v2mm (v2m + M1 mirror contraction order theta @ Rp, W1, W0, Lp) "
            "vs tenpy v1.1.1 float64 (float64 MPS, chi^3 matvec)" if v2code == "v2mm" else
            "tenpy v2-matched (F1 explicit v1 contraction order, F2 float64 MPO; float64 MPS, chi^3 matvec) vs tenpy v1.1.1 float64"
            if v2code == "v2m" else "tenpy v2 as shipped (complex128, full-operator matvec) vs tenpy v1.1.1 float64")
    md = [f"# F-{cid}-1: wall time per plateau sweep (s), median over processes of the per-process median of 3 measured sweeps", "",
          f"Open Heisenberg chain L = 40, no symmetry, two-site DMRG, k = 3 Lanczos, identical D per bond (G2). {what}. 1 thread on CPU 3. "
          "n = processes per point (n_rerun of them from the rerun pairs of round 99); GHz = median CPU-3 clock inside the measured sweeps "
          "(blank where the sweeps are shorter than 3 s); RSS = peak resident memory at the end of the level.", "",
          f"| arm | code | S | D | n (rerun) | t median | min | max | spread | matvec (center) | update (center) | v2x/v1 | band | v2mm/v2m | band | dtype | RSS GiB | GHz | noisy |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        band = r.get("ratio_band")
        b2 = r.get("ratio_over_v2m_band")
        md.append(f"| {r['arm']} | {r['code']} | {r['S']} | {r['D']} | {r['n']} ({r['n_rerun']}) | {fmt(r['t_med_s'])} | {fmt(r['t_min_s'])} | {fmt(r['t_max_s'])} | "
                  f"{fmt(r['spread'], 2)}{' (>10%)' if r['spread'] and r['spread'] > 0.10 else ''} | {fmt(r['matvec_med_s'])} | {fmt(r['upd_center_med_s'])} | "
                  f"{fmt(r.get('ratio_v2_over_v1'), 3)} | {'-' if not band else f'{band[0]:.3g}-{band[1]:.3g}'} | "
                  f"{fmt(r.get('ratio_over_v2m'), 3)} | {'-' if not b2 else f'{b2[0]:.3g}-{b2[1]:.3g}'} | {r['mps_dtype']} | "
                  f"{fmt(r['peak_rss_gib_med'], 3)} | {fmt(r['freq_ghz_med'], 3)} | {r['noisy_runs']} |")
    md += ["", f"Gates: {json.dumps(side['gates'])}", f"Excluded: {json.dumps(excluded)}"]
    with open(os.path.join(out, f"F-{cid}-1.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    C.write_json_once(os.path.join(out, f"F-{cid}-1.json"), dict(side, figure="F-1 table"))
    # ---- figures
    if not a.no_plots:
        os.environ["MPLCONFIGDIR"] = os.path.join(out, ".mplconfig")   # font cache never in home (runs with the owner's env)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        colors = {"v1": "#2a6fdb", "v2": "#d4602a", "v2m": "#d4602a", "v2mm": "#1a9850"}
        names = {"v1": "tenpy v1", "v2": "tenpy v2 as shipped", "v2m": "tenpy v2-matched", "v2mm": "tenpy v2-matched + mirror order"}
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, S in zip(axes, (0.5, 1.0)):
            for code in ["v1"] + v2codes:
                for arm, mk, fill in (("common", "o", True), ("v1ext", "s", False)):
                    rs = [r for r in rows if r["code"] == code and r["S"] == S and r["arm"] == arm]
                    if not rs:
                        continue
                    Ds = [r["D"] for r in rs]
                    ax.errorbar(Ds, [r["t_med_s"] for r in rs], yerr=[[r["t_med_s"] - r["t_min_s"] for r in rs], [r["t_max_s"] - r["t_med_s"] for r in rs]],
                                marker=mk, color=colors[code], mfc=colors[code] if fill else "white", ls="-" if arm == "common" else ":",
                                capsize=3, label=f"{names[code]}{' (extension, n=1)' if arm == 'v1ext' else ''}")
            ax.set_xscale("log", base=2); ax.set_yscale("log")
            ax.set_xlabel("bond dimension D"); ax.set_title(f"S = {'1/2' if S == 0.5 else '1'}, L = 40")
            ax.grid(True, which="both", alpha=0.3)
        axes[0].set_ylabel("wall time per plateau sweep (s)")
        axes[0].legend(fontsize=8)
        fig.suptitle(f"F-{cid}-2: tenpy v1.1.1 vs {', '.join(names[c][6:] for c in v2codes)} (no symmetry, 1 thread)", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"F-{cid}-2.png"), dpi=150)
        plt.close(fig)
        C.write_json_once(os.path.join(out, f"F-{cid}-2.json"), dict(side, figure="F-2 t_sweep vs D"))
        fig, ax = plt.subplots(figsize=(5, 4))
        for code, ls in [(c, "-" if c != "v2mm" else "--") for c in v2codes]:
            for S, mk in ((0.5, "o"), (1.0, "s")):
                rs = [r for r in rows if r["code"] == code and r["S"] == S and r.get("ratio_v2_over_v1")]
                if rs:
                    y = [r["ratio_v2_over_v1"] for r in rs]
                    ax.errorbar([r["D"] for r in rs], y, yerr=[[yy - r["ratio_band"][0] for yy, r in zip(y, rs)], [r["ratio_band"][1] - yy for yy, r in zip(y, rs)]],
                                marker=mk, ls=ls, color=colors[code], mfc=colors[code] if S == 0.5 else "white", capsize=3, label=f"{code}, S = {'1/2' if S == 0.5 else '1'}")
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.axhline(1, color="grey", lw=0.8)
        ax.set_xlabel("bond dimension D"); ax.set_ylabel("t_sweep(v2 arm) / t_sweep(v1)"); ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=7)
        ax.set_title(f"F-{cid}-3: time ratio v2 arm / tenpy v1", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"F-{cid}-3.png"), dpi=150)
        plt.close(fig)
        C.write_json_once(os.path.join(out, f"F-{cid}-3.json"), dict(side, figure="F-3 slowdown"))
        import shutil
        shutil.rmtree(os.environ["MPLCONFIGDIR"], ignore_errors=True)
    print(out)


if __name__ == "__main__":
    main()
