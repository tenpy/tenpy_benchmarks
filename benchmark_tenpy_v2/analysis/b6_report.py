#!/usr/bin/env python3
"""b6_report.py: tables, figures and manifest of the round-4 stage-2 campaign (B6.r4U1T: thread scaling of U(1) finite DMRG, S = 1/2, L = 40,
N = 1, 4, 8, 16 threads: tenpy v1 `v1u` vs tenpy v2 abelian `v2a` vs tenpy v2 fusion tree `v2f`), plot set PLOT-B6r4U1T-<UTC date>-1.

  # 1. derive the re-gating under DEVIATIONS r4-17 (read-only on the data; the stored gate files are not changed)
  python3 -I -B analysis/b6_report.py --campaign-dir ${BENCH_WORK}/b3r4/results/dev/C-<UTC>-b6r4U1T-all \
      --derive-regate campaigns/C-<UTC>-b6r4U1T-all/regate_r4-17.json
  # 2. tables, figures, manifest
  python3 -I -B analysis/b6_report.py --campaign-dir <same> --date YYYYMMDD --regate campaigns/C-<UTC>-b6r4U1T-all/regate_r4-17.json \
      [--out-dir ${BENCH_PLOTS}/round4_U1_thread_scaling] [--repo-copy analysis/plots] [--no-index]

Reads (read-only) <campaign>/R-B6-*/result.json (arm common, status ok / timeout, complete levels with the stored plateau flag of the round-4 harness, which already
has the r4-16 rule), <campaign>/R-B6-*/sampler.jsonl (clock per benchmark CPU, 1 Hz) and <campaign>/gates/*.json. Writes only into --out-dir / --repo-copy / INDEX.md.
Rules (all stated in the README written next to the figures):
  * time T(N, D) = median over the 3 processes (rounds) of the per-process median of the 3 measured plateau sweeps; bars = min-max over processes;
  * speedup S = T(1) / T(N) with the N = 1 runs of THIS campaign (same night); marker = ratio of the medians, band = min / max over rounds of the same-round ratio;
  * raw efficiency E = S / N (N = number of OpenMP threads = logical CPUs; N = 16 uses both SMT threads of every core, so E per physical core is twice E at N = 16);
  * clock-normalized speedup S_c = S * f(1) / f(N), E_c = S_c / N, where f = busy-weighted mean clock of the N benchmark CPUs over the sweeps of the level (sampler,
    1 Hz) = upper bound; the lower bound uses the clock of the hottest benchmark CPU (median over samples). Shown only where >= 10 samples fall in the level
    (D >= 256); the clock is a correction for the power limit / throttle, not a model of the code;
  * G2U / EQ / GT levels that are a failure after the r4-17 re-derivation are invalid in the analysis; r4-17 keeps G2U levels that fail only the matvec band
    when it classifies them as soft (Lanczos round-off); without --regate the stored gate files are used (such levels then drop);
  * ratios v2a/v1u, v2f/v1u, v2f/v2a at the same N: marker = ratio of the medians, band = min / max over rounds of the same-round ratio.
Needs python3 + numpy + matplotlib; set MPLCONFIGDIR and TMPDIR outside home; run with nice -n 19.
"""
import argparse
import csv
import datetime as dt
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import textwrap

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib.lines import Line2D                  # noqa: E402
from matplotlib.colors import TwoSlopeNorm           # noqa: E402
from matplotlib.ticker import ScalarFormatter, NullLocator, LogLocator   # noqa: E402

SCRIPT = os.path.basename(__file__)
PLAN = "B6.r4U1T"
DEFAULT_OUT = os.path.join(os.environ.get("BENCH_PLOTS", "benchmark_plots"), "round4_U1_thread_scaling")   # BENCH_PLOTS: plot output root (outside the repository; plots are not published)
COL = {"v1u": "#0072B2", "v2a": "#D55E00", "v2f": "#009E73"}          # Okabe-Ito, as stage 1
NAME = {"v1u": "tenpy v1, U(1) (v1u)", "v2a": "tenpy v2 abelian, U(1) (v2a)", "v2f": "tenpy v2 fusion tree, U(1) (v2f)"}
MK = {"v1u": "o", "v2a": "s", "v2f": "^"}
ARMS = ("v1u", "v2a", "v2f")
NS = (1, 4, 8, 16)
CPUSET = {1: "{3}", 4: "{1-4}", 8: "{0-7}", 16: "{0-15}"}
MIN_CLK_SAMPLES = 10        # pooled over the 3 rounds, samples inside the level span, for the clock-normalized values
LEN = 40

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "xtick.labelsize": 10.5, "ytick.labelsize": 10,
    "legend.fontsize": 9.5, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.grid": False, "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False,
})


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def median(xs):
    xs = sorted(x for x in xs if x is not None)
    n = len(xs)
    return None if not n else (xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2]))


def utc(s):
    return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()


# ---------------------------------------------------------------- gates and the r4-17 ruling
FAIL_MV = re.compile(r"D=(\d+): measured matvec totals (\d+) vs (\d+) \(rel ([0-9.]+) > ([0-9.]+)\)")


def matvec_updates(res_json, D):
    """per measured sweep the list of (i0, n_matvec) of the level D of a result.json"""
    lv = next(l for l in res_json["levels"] if l["D"] == D)
    return [list(zip(s["i0"], s["n_matvec"])) for s in lv["sweeps"] if s["measured"]], lv


def derive_regate(cdir):
    """DEVIATIONS r4-17: a matvec difference above the hard band is soft if (a) all differing updates are full-space updates (inner bond with
    min(d^b, d^(L-b)) <= D, i.e. a lossless SVD, where the Krylov space breaks down after 1 or 3 matvecs depending on round-off) OR the difference is <= the same-code range
    observed at that D in the campaign (largest relative difference of the measured matvec totals between two runs of the same arm, any N and round);
    (b) energy class ok; (c) work-proxy difference <= 1 %. All other failure messages stay failures. Returns {gate file: {...}}."""
    runs = {}
    for f in sorted(glob.glob(os.path.join(cdir, "R-B6-*", "result.json"))):
        r = json.load(open(f))
        runs[os.path.basename(os.path.dirname(f))] = r
    out = {}
    for f in sorted(glob.glob(os.path.join(cdir, "gates", "*.json"))):
        name = os.path.basename(f)
        g = json.load(open(f))
        if g.get("gate") not in ("G2u", "EQ", "GT"):
            continue
        lv_by_D = {l["D"]: l for l in g["levels"]}
        ins = g["inputs"]
        rid = [os.path.basename(ins[k].rstrip("/")) for k in ("v1", "v2")]
        new_fail, details = [], []
        for msg in g.get("failures", []):
            m = FAIL_MV.match(msg)
            if not m:
                new_fail.append(msg)
                continue
            D = int(m.group(1))
            gl = lv_by_D[D]
            ra, rb = runs[rid[0]], runs[rid[1]]
            ua, _ = matvec_updates(ra, D)
            ub, _ = matvec_updates(rb, D)
            d_spin = ra["problem"].get("d") or int(round(2 * ra["identity"]["S"] + 1))
            differ = sorted({i0 for sa, sb in zip(ua, ub) for (i0, na), (_, nb) in zip(sa, sb) if na != nb})
            nonfull = [i0 for i0 in differ if min(d_spin ** (i0 + 1), d_spin ** (LEN - i0 - 1)) > D]
            # same-code range at D: max pairwise rel diff of measured totals between runs of the same arm
            rng = {}
            for arm in {runs[x]["identity"]["code"] for x in rid}:
                tot = []
                for r in runs.values():
                    if r["identity"]["code"] == arm and r["identity"]["arm"] == "common":
                        lv = next((l for l in r["levels"] if l["D"] == D and l.get("complete")), None)
                        if lv:
                            tot.append(sum(sum(s["n_matvec"]) for s in lv["sweeps"] if s["measured"]))
                rng[arm] = {"n_runs": len(tot), "min": min(tot), "max": max(tot), "max_pair_rel": (max(tot) - min(tot)) / max(tot)}
            a_edge = bool(differ) and not nonfull
            a_range = gl["matvec_rel_diff"] <= max(v["max_pair_rel"] for v in rng.values())
            b_ok = gl["energy_class"] == "ok"
            c_ok = gl["work_rel_diff"] <= 0.01
            ok = (a_edge or a_range) and b_ok and c_ok
            details.append({"D": D, "message": msg, "soft_under_r4_17": ok, "a_edge_updates_only": a_edge, "a_within_same_code_range": a_range,
                            "b_energy_ok": b_ok, "c_work_le_1pct": c_ok, "matvec_rel_diff": gl["matvec_rel_diff"], "work_rel_diff": gl["work_rel_diff"],
                            "n_differing_updates": len(differ), "differing_i0": differ, "differing_i0_not_full_space": nonfull, "same_code_range": rng})
            if not ok:
                new_fail.append(msg)
        out[name] = {"gate": g["gate"], "old_pass": g["pass"], "new_pass": not new_fail, "new_failures": new_fail, "soft_D": [d["D"] for d in details if d["soft_under_r4_17"]],
                     "r4_17": details}
    return out


def invalid_levels(cdir, regate):
    """{(run_id, D): [messages]} of levels in a failed G2u / EQ / GT gate (after the re-derivation `regate` where it covers the gate)"""
    bad = {}
    for f in sorted(glob.glob(os.path.join(cdir, "gates", "*.json"))):
        name = os.path.basename(f)
        g = json.load(open(f))
        if g.get("gate") not in ("G2", "G2u", "EQ", "GT"):
            continue
        fails = regate[name]["new_failures"] if regate and name in regate else g.get("failures", [])
        ids = re.findall(r"R-B[23456]-\d{8}T\d{6}Z-[0-9a-f]{6}", name)
        for msg in fails:
            m = re.match(r"D=(\d+):", msg)
            for rid in ids:
                bad.setdefault((rid, int(m.group(1)) if m else -1), []).append(msg)
    return bad


# ---------------------------------------------------------------- data
def level_clock(samples, t0, lv, N):
    """(busy-weighted mean clock of the N benchmark CPUs [GHz], clock of the hottest benchmark CPU [GHz], n samples) over the sweeps of one level"""
    sw = lv["sweeps"]
    a = utc(sw[0]["utc_end"]) + 0.5 - sw[0]["t_sweep_ns"] / 1e9
    b = utc(sw[-1]["utc_end"]) + 0.5
    sel = [s for s in samples if a <= t0 + s["t"] <= b and sum(s["busy_each"]) >= 0.5]
    if not sel:
        return None, None, 0
    bw = [sum(x * f for x, f in zip(s["busy_each"], s["khz_each"])) / sum(s["busy_each"]) for s in sel]
    per_cpu = [median([s["khz_each"][k] for s in sel]) for k in range(len(sel[0]["khz_each"]))]
    return median(bw) / 1e6, max(per_cpu) / 1e6, len(sel)


def collect(cdir, regate=None):
    pts, used, excluded, info = {}, [], [], {}
    bad = invalid_levels(cdir, regate)
    for f in sorted(glob.glob(os.path.join(cdir, "R-B6-*", "result.json"))):
        r = json.load(open(f))
        idt = r["identity"]
        if idt["arm"] != "common" or idt["code"] not in ARMS:
            continue
        if idt["status"] not in ("ok", "timeout"):
            excluded.append((idt["run_id"], "status " + idt["status"]))
            continue
        used.append(f)
        info.update({"pin": idt["pin"], "tier": idt["tier"], "harness": r["harness"]["git"]["head"], "plan": idt["plan"], "dirty": r["harness"]["git"]["dirty"]})
        samples = [json.loads(l) for l in open(os.path.join(os.path.dirname(f), "sampler.jsonl"))]
        t0 = utc(r["time"]["proc_start_utc"])
        N = int(idt["N"])
        for lv in r["levels"]:
            if not lv.get("complete"):
                continue
            if not lv.get("plateau"):
                excluded.append((idt["run_id"], f"D={lv['D']} not plateau"))
                continue
            if (idt["run_id"], int(lv["D"])) in bad:
                excluded.append((idt["run_id"], f"D={lv['D']} failed a gate: {bad[(idt['run_id'], int(lv['D']))][0][:90]}"))
                continue
            meas = [s for s in lv["sweeps"] if s["measured"]]
            fbw, fhot, ns = level_clock(samples, t0, lv, N)
            pts.setdefault((idt["code"], N, int(lv["D"])), []).append({
                "run_id": idt["run_id"], "t": median(lv["t_meas_s"]), "round": idt["round"], "flags": idt["flags"], "sweep_times": lv["t_meas_s"],
                "n_matvec": sum(sum(s["n_matvec"]) for s in meas), "clock": fbw, "clock_hot": fhot, "n_clk": ns})
    return pts, used, excluded, info


def aggregate(pts):
    out = {}
    for key, ps in pts.items():
        v = [p["t"] for p in ps]
        a = {"code": key[0], "N": key[1], "D": key[2], "n": len(ps), "med": median(v), "lo": min(v), "hi": max(v), "vals": v,
             "by_round": {p["round"]: p["t"] for p in ps}, "run_ids": [p["run_id"] for p in ps],
             "flag_counts": {f: sum(f in p["flags"] for p in ps) for f in sorted({f for p in ps for f in p["flags"]})},
             "clock": median([p["clock"] for p in ps]), "clock_hot": median([p["clock_hot"] for p in ps]), "n_clk": sum(p["n_clk"] for p in ps),
             "clock_by_round": {p["round"]: p["clock"] for p in ps}, "n_matvec": median([p["n_matvec"] for p in ps])}
        a["spread"] = (a["hi"] - a["lo"]) / a["med"] if a["med"] else 0.0
        out[key] = a
    return out


def Ds_of(agg):
    return sorted({k[2] for k in agg})


def scaling(agg, code, D, N):
    """dict with speedup S = T(1)/T(N) (ratio of medians), band over rounds, efficiency raw and clock-normalized (upper = mean clock, lower = hottest CPU)"""
    a, b = agg.get((code, 1, D)), agg.get((code, N, D))
    if not a or not b:
        return None
    S = a["med"] / b["med"]
    rr = [a["by_round"][k] / b["by_round"][k] for k in b["by_round"] if k in a["by_round"]]
    out = {"S": S, "S_lo": min(rr), "S_hi": max(rr), "E": S / N, "E_lo": min(rr) / N, "E_hi": max(rr) / N}
    ok = a["clock"] and b["clock"] and a["n_clk"] >= MIN_CLK_SAMPLES and b["n_clk"] >= MIN_CLK_SAMPLES
    out["clk_ok"] = bool(ok)
    if ok:
        out.update({"Sc": S * a["clock"] / b["clock"], "Sc_low": S * a["clock_hot"] / b["clock_hot"]})
        out.update({"Ec": out["Sc"] / N, "Ec_low": out["Sc_low"] / N, "f1": a["clock"], "fN": b["clock"], "f1_hot": a["clock_hot"], "fN_hot": b["clock_hot"]})
    return out


def ratio_N(agg, num, den, D, N):
    a, b = agg.get((num, N, D)), agg.get((den, N, D))
    if not a or not b:
        return None
    rr = [a["by_round"][k] / b["by_round"][k] for k in a["by_round"] if k in b["by_round"]]
    return a["med"] / b["med"], min(rr), max(rr)


# ---------------------------------------------------------------- drawing helpers
def xaxis(ax, label=True):
    ax.set_xscale("log", base=2)
    ax.set_xticks(NS)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(0.78, 22)
    ax.grid(True, which="major", color="#bbbbbb", lw=0.7, alpha=0.7)
    ax.axvspan(11.3, 22, color="#e8e8e8", zorder=0)
    if label:
        ax.set_xlabel("threads N")


def logy(ax):
    ax.set_yscale("log")
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=20))


def nicelog(ax):
    """decimal tick labels (1, 2, 5, ... or finer when the range is small) on a log y axis; call after the limits are set"""
    lo, hi = ax.get_ylim()
    for mult in ((1, 2, 5), (1, 1.5, 2, 3, 5, 7), (1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4)):
        ticks = [m * 10.0 ** k for k in range(-4, 5) for m in mult if lo * 0.999 <= m * 10.0 ** k <= hi * 1.001]
        if len(ticks) >= 4:
            break
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def ser(ax, xs, med, lo, hi, color, marker, label=None, ls="-", vals=None, hollow=False):
    xs, med, lo, hi = (np.array(a, float) for a in (xs, med, lo, hi))
    ax.errorbar(xs, med, yerr=[np.maximum(med - lo, 0), np.maximum(hi - med, 0)], fmt="none", ecolor=color, elinewidth=1.3, capsize=3.5, capthick=1.3, zorder=3)
    ax.plot(xs, med, ls=ls, color=color, lw=1.7, zorder=3)
    if vals is not None:
        for x, vv in zip(xs, vals):
            jit = 1 + 0.04 * (np.arange(len(vv)) - (len(vv) - 1) / 2)
            ax.plot(x * jit, vv, ls="none", marker=".", ms=4, color=color, alpha=0.6, zorder=3.1)
    ax.plot(xs, med, ls="none", marker=marker, ms=7.5, mfc="white" if hollow else color, mec=color, mew=1.7, zorder=3.2, label=label)


def stamp(fig, figid, set_id, ids, notes):
    figw, figh = fig.get_size_inches()
    cpl = int(figw * 72 / (8.0 * 0.66)) - 2
    id_line = (f"{set_id} | {figid} | campaign {ids['cid']} | plan {PLAN} | harness SHA {ids['harness'][:7]} | pin {ids['pin']} | tier {ids['tier']} | "
               f"arms v1u / v2a / v2f = U(1), S = 1/2, L = 40, N = 1 / 4 / 8 / 16 threads, v2 matched (v1 order + float64 MPO)")
    id_lines = textwrap.wrap(id_line, cpl, break_long_words=False)
    cpn = int(figw * 72 / (8.2 * 0.56)) - 2
    nl = [w for n in notes for w in textwrap.wrap(n, cpn, break_long_words=False)]
    h_in = 0.10 + 0.155 * len(nl) + 0.17 * len(id_lines) + 0.20
    y = 0.07 / figh
    fig.add_artist(Line2D([0.01, 0.99], [(h_in - 0.03) / figh] * 2, color="#888888", lw=0.8, transform=fig.transFigure))
    for ln in reversed(id_lines):
        fig.text(0.012, y, ln, family="DejaVu Sans Mono", fontsize=8.0, fontweight="bold", color="#111111", va="bottom")
        y += 0.17 / figh
    y += 0.03 / figh
    for ln in reversed(nl):
        fig.text(0.012, y, ln, fontsize=8.2, color="#333333", va="bottom")
        y += 0.155 / figh
    return h_in / figh


def save(fig, outdir, set_id, name, made):
    base = os.path.join(outdir, f"{set_id}_{name}")
    fig.savefig(base + ".png", dpi=200)
    fig.savefig(base + ".svg", metadata={"Date": None, "Creator": SCRIPT})
    plt.close(fig)
    made.append((name, base + ".png", base + ".svg"))


def arm_legend(fig_or_ax, **kw):
    h = [Line2D([0], [0], color=COL[c], marker=MK[c], lw=1.7, ms=7.5, label=NAME[c]) for c in ARMS]
    return fig_or_ax.legend(handles=h, **kw)


def captions(ctx):
    base = ("L = 40 open Heisenberg chain, S = 1/2, U(1) charge 2*Sz in all arms, v2a / v2f = tenpy v2 + lasyten at the pin, matched (v1 contraction order, float64 MPO). "
            "Threads run only inside MKL BLAS calls (v1: block GEMMs, gesdd; v2: numpy block calls, one block at a time); lasyten and the Python block loops are serial; the "
            "idle OpenMP workers spin-wait (KMP_BLOCKTIME and binding at their defaults, i.e. what a user gets). CPU sets N = 1 {3}, 4 {1-4}, 8 {0-7}, 16 {0-15}.")
    n16 = ("N = 16 USES BOTH SMT THREADS OF EVERY CORE (all 16 logical CPUs, SHIELD OFF: nothing could be moved away; the sampler and the harness share CPU 8; "
           "noisy:preemption is informational here). N = 1 / 4 / 8: shield on. N = 8 occupies all 8 physical cores.")
    gate = (f"Gates: {ctx['gate_text']} DEVIATIONS r4-17 (written after seeing these data) keeps a G2U level that fails only the matvec band when it is classified as soft (Lanczos round-off at the chain edges); such levels are IN all medians shown "
            "(the sensitivity of the medians to dropping them is listed in the notes).")
    stat = (f"n = 3 processes per point (3 interleaved rounds, N order counterbalanced), one campaign, one machine (the clock can drop with N and is not corrected in "
            f"raw numbers). Largest spread between processes {100 * ctx['maxspread']:.1f} %.")
    return base, n16, gate, stat


# ---------------------------------------------------------------- figures
def panel_grid(Ds, ncols=4):
    nrows = int(np.ceil((len(Ds) + 1) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14.5, 3.5 * nrows + 0.6))
    axes = np.atleast_2d(axes)
    return fig, axes, axes.flatten()


def finish_legend_panel(axl, extra_lines):
    axl.axis("off")
    arm_legend(axl, loc="upper left", frameon=False, fontsize=9.5)
    axl.text(0.0, 0.40, "\n".join(extra_lines), fontsize=8.8, va="top", color="#333333", transform=axl.transAxes)


def fig_T(agg, outdir, set_id, ids, made, ctx):
    Ds = Ds_of(agg)
    fig, axes, flat = panel_grid(Ds)
    for ax, D in zip(flat, Ds):
        for c in ARMS:
            ks = [(N, agg[(c, N, D)]) for N in NS if (c, N, D) in agg]
            ser(ax, [N for N, _ in ks], [a["med"] for _, a in ks], [a["lo"] for _, a in ks], [a["hi"] for _, a in ks], COL[c], MK[c], vals=[a["vals"] for _, a in ks])
        xaxis(ax, label=ax in axes[-1] or ax is flat[len(Ds) - 1])
        logy(ax)
        ax.set_title(f"D = {D}")
        ax.text(16, ax.get_ylim()[0], "SMT", ha="center", va="bottom", fontsize=8, color="#666666")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo / 1.15, hi * 1.15)
        nicelog(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("T per sweep (s)")
    finish_legend_panel(flat[len(Ds)], ["Marker = median over the 3 processes of the per-process",
                                        "median of 3 measured sweeps; bars = min-max over",
                                        "processes; small dots = processes. Grey band: N = 16",
                                        "(SMT siblings in use, shield off).", "Each panel has its own y scale."])
    for ax in flat[len(Ds) + 1:]:
        ax.axis("off")
    base, n16, gate, stat = captions(ctx)
    fig.suptitle("Time per plateau sweep vs threads N, per bond dimension D (tenpy v1, v2 abelian, v2 fusion tree, U(1))", fontsize=13.5, y=0.995)
    ff = stamp(fig, "Fig 1: T vs N", set_id, ids, [n16, base, gate, stat])
    fig.tight_layout(rect=(0, ff, 1, 0.965))
    save(fig, outdir, set_id, "fig1_T_vs_N", made)


def fig_speedup(agg, outdir, set_id, ids, made, ctx):
    Ds = Ds_of(agg)
    fig, axes, flat = panel_grid(Ds)
    for ax, D in zip(flat, Ds):
        xx = np.array([0.78, 6.0])
        ax.plot(xx, xx, color="#777777", lw=1.0, ls=":", zorder=1)
        ax.axhline(1, color="#555555", lw=1.0, zorder=1)
        for c in ARMS:
            ks = [(N, scaling(agg, c, D, N)) for N in NS]
            ks = [(N, s) for N, s in ks if s]
            ser(ax, [N for N, _ in ks], [s["S"] for _, s in ks], [s["S_lo"] for _, s in ks], [s["S_hi"] for _, s in ks], COL[c], MK[c])
        xaxis(ax, label=ax is flat[len(Ds) - 1] or ax in axes[-1])
        logy(ax)
        ax.set_yticks([0.5, 1, 2, 4])
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(f"D = {D}")
        if D >= 512:
            for c in ARMS:
                for N in (4, 8, 16):
                    s = scaling(agg, c, D, N)
                    if s:
                        ax.annotate(f"{s['S']:.2f}", (N, s["S"]), xytext=(5, {"v1u": 5, "v2a": -2, "v2f": -12}[c]), textcoords="offset points", fontsize=7.8, color=COL[c], fontweight="bold")
    for ax in axes[:, 0]:
        ax.set_ylabel("speedup T(1)/T(N)")
    finish_legend_panel(flat[len(Ds)], ["Marker = ratio of the medians; bars = min-max over the",
                                        "3 rounds of the same-round ratio. Dotted: ideal S = N",
                                        "(leaves the frame above N = 6.5). Line S = 1: threads",
                                        "bring nothing. N = 1 = the N = 1 runs of this campaign.",
                                        "Grey band: N = 16 (SMT, shield off)."])
    for ax in flat[len(Ds) + 1:]:
        ax.axis("off")
    base, n16, gate, stat = captions(ctx)
    fig.suptitle("Thread speedup T(1) / T(N), per bond dimension D", fontsize=13.5, y=0.995)
    ff = stamp(fig, "Fig 2: speedup", set_id, ids, [n16, base, gate, stat])
    fig.tight_layout(rect=(0, ff, 1, 0.965))
    save(fig, outdir, set_id, "fig2_speedup", made)


def fig_eff(agg, outdir, set_id, ids, made, ctx):
    Ds = Ds_of(agg)
    fig, axes, flat = panel_grid(Ds)
    for ax, D in zip(flat, Ds):
        ax.axhline(1, color="#777777", lw=1.0, ls=":", zorder=1)
        for c in ARMS:
            ks = [(N, scaling(agg, c, D, N)) for N in NS]
            ks = [(N, s) for N, s in ks if s]
            ser(ax, [N for N, _ in ks], [s["E"] for _, s in ks], [s["E_lo"] for _, s in ks], [s["E_hi"] for _, s in ks], COL[c], MK[c])
        xaxis(ax, label=ax is flat[len(Ds) - 1] or ax in axes[-1])
        logy(ax)
        ax.set_ylim(0.02, 1.4)
        nicelog(ax)
        ax.set_title(f"D = {D}")
        if D >= 512:
            for c in ARMS:
                for N in (4, 8, 16):
                    s = scaling(agg, c, D, N)
                    if s:
                        ax.annotate(f"{s['E']:.2f}", (N, s["E"]), xytext=(5, {"v1u": 5, "v2a": -2, "v2f": -12}[c]), textcoords="offset points", fontsize=7.8, color=COL[c], fontweight="bold")
    for ax in axes[:, 0]:
        ax.set_ylabel("raw efficiency S/N")
    finish_legend_panel(flat[len(Ds)], ["RAW efficiency: no clock correction, so it includes",
                                        "the lower all-core clock (power limit). Dotted: E = 1.",
                                        "Marker = ratio of medians, bars = min-max over rounds.",
                                        "N = 16 counts logical CPUs (SMT threads): per physical",
                                        "core the efficiency is twice the value shown.",
                                        "Clock-normalized version: Fig 4."])
    for ax in flat[len(Ds) + 1:]:
        ax.axis("off")
    base, n16, gate, stat = captions(ctx)
    fig.suptitle("Raw parallel efficiency S / N, per bond dimension D", fontsize=13.5, y=0.995)
    ff = stamp(fig, "Fig 3: raw efficiency", set_id, ids, [n16, base, gate, stat])
    fig.tight_layout(rect=(0, ff, 1, 0.965))
    save(fig, outdir, set_id, "fig3_efficiency_raw", made)


def fig_clock(agg, outdir, set_id, ids, made, ctx):
    Dc = [D for D in Ds_of(agg) if D >= 256]
    fig, axes = plt.subplots(3, len(Dc), figsize=(4.6 * len(Dc) + 0.6, 11.6), squeeze=False)
    for j, D in enumerate(Dc):
        a0, a1, a2 = axes[:, j]
        for c in ARMS:
            ks = [(N, agg[(c, N, D)]) for N in NS if (c, N, D) in agg and agg[(c, N, D)]["clock"]]
            cl = [[v for v in a["clock_by_round"].values() if v] for _, a in ks]
            ser(a0, [N for N, _ in ks], [a["clock"] for _, a in ks], [min(v) for v in cl], [max(v) for v in cl], COL[c], MK[c])
            a0.plot([N for N, _ in ks], [a["clock_hot"] for _, a in ks], ls="none", marker="_", ms=14, mew=1.6, color=COL[c], alpha=0.8, zorder=2)
            sc = [(N, scaling(agg, c, D, N)) for N in NS if N > 1]
            sc = [(N, s) for N, s in sc if s and s["clk_ok"]]
            Nraw = [N for N, _ in sc]
            a1.plot(Nraw, [s["Sc"] for _, s in sc], color=COL[c], marker=MK[c], ms=7.5, lw=1.7)
            a1.fill_between(Nraw, [s["Sc_low"] for _, s in sc], [s["Sc"] for _, s in sc], color=COL[c], alpha=0.22, lw=0)
            a1.plot(Nraw, [s["S"] for _, s in sc], color=COL[c], marker=MK[c], ms=7.5, mfc="white", mew=1.7, lw=1.2, ls="--")
            a2.plot(Nraw, [s["Ec"] for _, s in sc], color=COL[c], marker=MK[c], ms=7.5, lw=1.7)
            a2.fill_between(Nraw, [s["Ec_low"] for _, s in sc], [s["Ec"] for _, s in sc], color=COL[c], alpha=0.22, lw=0)
            a2.plot(Nraw, [s["E"] for _, s in sc], color=COL[c], marker=MK[c], ms=7.5, mfc="white", mew=1.7, lw=1.2, ls="--")
        for ax in (a0, a1, a2):
            xaxis(ax, label=ax is a2)
            ax.set_title(f"D = {D}" if ax is a0 else "")
        logy(a1)
        a1.axhline(1, color="#555555", lw=1.0)
        a1.plot([0.78, 6.0], [0.78, 6.0], color="#777777", lw=1.0, ls=":")
        a1.set_yticks([0.5, 1, 2, 4])
        a1.yaxis.set_major_formatter(ScalarFormatter())
        a1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        logy(a2)
        a2.set_ylim(0.03, 1.1)
        nicelog(a2)
        if j == 0:
            a0.set_ylabel("clock (GHz)")
            a1.set_ylabel("speedup")
            a2.set_ylabel("efficiency")
    arm_legend(fig, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.968), frameon=True, fontsize=9)
    fig.text(0.5, 0.925, "open dashed = raw; filled solid = clock-normalized (band: mean clock = upper edge, hottest-CPU clock = lower edge)", ha="center", fontsize=9, color="#333333")
    base, n16, gate, stat = captions(ctx)
    clk = ("Clock f = busy-weighted mean clock of the N benchmark CPUs over the sweeps of the level (sampler, 1 Hz; the idle OpenMP threads spin-wait and count as busy), "
           "median over the 3 processes (top: marker, bars = min-max over processes; short dashes = clock of the hottest CPU). Clock-normalized S_c = S f(1) / f(N), E_c = S_c / N; "
           "FILLED markers use the mean clock (upper bound), the lower edge of the band uses the hottest-CPU clock, because at N = 4 the serial master thread probably runs at "
           "the hottest CPU's clock, so the mean over-corrects. Shown where >= 10 clock samples (pooled over the rounds) fall in the level; here D >= 256. Normalizing removes only the clock, not the serial share or the spin-wait.")
    fig.suptitle("Clock and clock-normalized speedup / efficiency (D = 256, 512, 1024)", fontsize=13.5, y=0.99)
    ff = stamp(fig, "Fig 4: clock-normalized", set_id, ids, [clk, n16, base, gate, stat])
    fig.tight_layout(rect=(0, ff, 1, 0.91))
    save(fig, outdir, set_id, "fig4_clock_normalized", made)


def fig_ratios(agg, outdir, set_id, ids, made, ctx, stats):
    Ds = Ds_of(agg)
    cols = plt.cm.viridis(np.linspace(0.0, 0.88, len(Ds)))
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.9))
    for ax, (num, den) in zip(axes, (("v2a", "v1u"), ("v2f", "v1u"), ("v2f", "v2a"))):
        for D, col in zip(Ds, cols):
            rs = [(N, ratio_N(agg, num, den, D, N)) for N in NS]
            rs = [(N, r) for N, r in rs if r]
            ser(ax, [N for N, _ in rs], [r[0] for _, r in rs], [r[1] for _, r in rs], [r[2] for _, r in rs], col, "o", label=f"D = {D}")
            stats[f"ratio_{num}_over_{den}_D{D}"] = [(N, r[0], r[1], r[2]) for N, r in rs]
            if D in (16, 1024):
                ax.annotate(f"{rs[-1][1][0]:.1f}", (16, rs[-1][1][0]), xytext=(6, -3 if D == 1024 else 3), textcoords="offset points", fontsize=8.5, color=col, fontweight="bold")
        xaxis(ax)
        logy(ax)
        ax.axhline(1, color="#555555", lw=1.0)
        ax.set_title(f"{num} / {den}")
        nicelog(ax)
        ax.set_ylabel("ratio of sweep times, same N" if ax is axes[0] else "")
    h5, l5 = axes[0].get_legend_handles_labels()
    fig.legend(h5, l5, loc="upper center", ncol=len(Ds), bbox_to_anchor=(0.5, 0.945), frameon=True, fontsize=9)
    base, n16, gate, stat = captions(ctx)
    r1 = ratio_N(agg, "v2a", "v1u", 1024, 1)[0], ratio_N(agg, "v2a", "v1u", 1024, 16)[0]
    r2 = ratio_N(agg, "v2f", "v1u", 1024, 1)[0], ratio_N(agg, "v2f", "v1u", 1024, 16)[0]
    note = (f"Marker = ratio of the medians over the processes at the same N; bars = min / max over the 3 rounds of the same-round ratio. At D = 1024: v2a/v1u {r1[0]:.2f} (N = 1) -> {r1[1]:.2f} "
            f"(N = 16), v2f/v1u {r2[0]:.1f} -> {r2[1]:.1f}: compare the N = 1 and N = 16 ratios (interpretation, e.g. Amdahl-type arguments, is not part of this script). "
            "Labels at N = 16 for D = 16 and D = 1024.")
    fig.suptitle("Slowdown of tenpy v2 relative to tenpy v1 and to each other, vs threads N (U(1), S = 1/2)", fontsize=13.5, y=0.985)
    ff = stamp(fig, "Fig 5: ratios vs N", set_id, ids, [note, n16, base, gate, stat])
    fig.tight_layout(rect=(0, ff, 1, 0.88))
    save(fig, outdir, set_id, "fig5_ratios_vs_N", made)


def fig_heat(agg, outdir, set_id, ids, made, ctx):
    Ds = Ds_of(agg)
    fig = plt.figure(figsize=(13.5, 8.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.05], wspace=0.35)
    axes = [fig.add_subplot(gs[0, k]) for k in range(3)]
    cax = fig.add_subplot(gs[0, 3])
    # colour range fixed for comparability between figure sets (diverging around 1); values outside are clipped to the end colours
    norm = TwoSlopeNorm(vcenter=1.0, vmin=0.45, vmax=2.6)
    for ax, c in zip(axes, ARMS):
        M = np.full((len(Ds), 3), np.nan)
        for i, D in enumerate(Ds):
            for j, N in enumerate((4, 8, 16)):
                s = scaling(agg, c, D, N)
                if s:
                    M[i, j] = s["S"]
        im = ax.imshow(M, cmap="RdBu", norm=norm, aspect="auto")
        for i, D in enumerate(Ds):
            for j, N in enumerate((4, 8, 16)):
                s = scaling(agg, c, D, N)
                if s:
                    ax.text(j, i, f"{s['S']:.2f}\n(E {s['E']:.2f})", ha="center", va="center", fontsize=9, color="black")
        ax.set_xticks(range(3))
        ax.set_xticklabels(["N = 4", "N = 8", "N = 16\n(SMT)"])
        ax.set_yticks(range(len(Ds)))
        ax.set_yticklabels([f"D = {D}" for D in Ds])
        ax.set_title(NAME[c], color=COL[c], fontsize=10.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("speedup T(1)/T(N): blue > 1, red < 1")
    base, n16, gate, stat = captions(ctx)
    note = ("Cell = speedup S = T(1)/T(N) (ratio of medians) and raw efficiency E = S/N. Colour: diverging around S = 1. "
            "Where the cell is red, using the threads costs time.")
    fig.suptitle("Speedup and raw efficiency table (S = 1/2, U(1))", fontsize=13.5, y=0.985)
    ff = stamp(fig, "Fig 6: speedup table", set_id, ids, [note, n16, base, gate, stat])
    fig.subplots_adjust(left=0.07, right=0.95, top=0.91, bottom=ff + 0.07)
    save(fig, outdir, set_id, "fig6_speedup_table", made)


# ---------------------------------------------------------------- outputs
def write_csv(path, agg):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["campaign_plan", "code", "N", "D", "n", "median_s", "min_s", "max_s", "spread", "speedup_T1_over_TN", "speedup_min_round", "speedup_max_round", "eff_raw",
                    "clock_busyweighted_mean_GHz", "clock_hottest_cpu_GHz", "n_clock_samples_pooled", "speedup_clocknorm_mean", "speedup_clocknorm_hot", "eff_clocknorm_mean",
                    "eff_clocknorm_hot", "median_n_matvec_measured", "flags", "run_ids"])
        for k in sorted(agg, key=lambda k: (k[0], k[2], k[1])):
            a = agg[k]
            s = scaling(agg, k[0], k[2], k[1]) if k[1] > 1 else {"S": 1.0, "S_lo": 1.0, "S_hi": 1.0, "E": 1.0, "clk_ok": False}

            def g(x, fmt="{:.5g}"):
                return "" if x is None else fmt.format(x)
            w.writerow([PLAN, a["code"], a["N"], a["D"], a["n"], f"{a['med']:.6g}", f"{a['lo']:.6g}", f"{a['hi']:.6g}", f"{a['spread']:.4f}", g(s and s["S"]), g(s and s["S_lo"]),
                        g(s and s["S_hi"]), g(s and s["E"]), g(a["clock"], "{:.3f}"), g(a["clock_hot"], "{:.3f}"), a["n_clk"],
                        g(s.get("Sc")), g(s.get("Sc_low")), g(s.get("Ec")), g(s.get("Ec_low")), a["n_matvec"],
                        ";".join(f"{x}={n}" for x, n in a["flag_counts"].items()), ";".join(a["run_ids"])])


def git_commit_of(path):
    try:
        return subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(path)), "log", "-1", "--format=%H", "--", os.path.abspath(path)],
                              capture_output=True, text=True, timeout=30).stdout.strip() or "uncommitted"
    except Exception:
        return "unknown"


def md_table(agg, fn, header, Ds):
    rows = ["| D | " + " | ".join(header) + " |", "|---|" + "---|" * len(header)]
    for D in Ds:
        rows.append(f"| {D} | " + " | ".join(fn(D)) + " |")
    return "\n".join(rows)


def tables(agg):
    Ds = Ds_of(agg)
    hdr_T = [f"{c} N={N}" for c in ARMS for N in NS]

    def fT(D):
        return [f"{agg[(c, N, D)]['med']:.4g}" + (f" ({100 * agg[(c, N, D)]['spread']:.1f} %)" if D == 1024 else "") for c in ARMS for N in NS]
    hdr_S = [f"{c} N={N}" for c in ARMS for N in NS[1:]]

    def fS(D):
        return [f"{scaling(agg, c, D, N)['S']:.2f} ({scaling(agg, c, D, N)['E']:.2f})" for c in ARMS for N in NS[1:]]

    def fSc(D):
        out = []
        for c in ARMS:
            for N in NS[1:]:
                s = scaling(agg, c, D, N)
                out.append(f"{s['Sc_low']:.2f}-{s['Sc']:.2f} ({s['Ec_low']:.2f}-{s['Ec']:.2f})" if s["clk_ok"] else "n/a")
        return out
    hdr_R = [f"{p}/{q} N={N}" for p, q in (("v2a", "v1u"), ("v2f", "v1u"), ("v2f", "v2a")) for N in NS]

    def fR(D):
        out = []
        for p, q in (("v2a", "v1u"), ("v2f", "v1u"), ("v2f", "v2a")):
            for N in NS:
                r = ratio_N(agg, p, q, D, N)
                out.append(f"{r[0]:.2f}" if r[0] < 10 else f"{r[0]:.1f}")
        return out

    def fClk(D):
        return [(f"{agg[(c, N, D)]['clock']:.2f}/{agg[(c, N, D)]['clock_hot']:.2f}" if agg[(c, N, D)]["n_clk"] >= MIN_CLK_SAMPLES else "n/a") for c in ARMS for N in NS]
    return (md_table(agg, fT, hdr_T, Ds), md_table(agg, fS, hdr_S, Ds), md_table(agg, fSc, hdr_S, Ds), md_table(agg, fR, hdr_R, Ds), md_table(agg, fClk, hdr_T, Ds))


def run_flags(pts):
    seen = {}
    for (c, N, D), ps in pts.items():
        for p in ps:
            seen[p["run_id"]] = (c, N, set(p["flags"]))
    out = {}
    for rid, (c, N, fl) in seen.items():
        d = out.setdefault((c, N), [0, {}])
        d[0] += 1
        for f in fl:
            d[1][f] = d[1].get(f, 0) + 1
    return out


def flag_sentence(pts):
    rf = run_flags(pts)
    allf = {}
    for (c, N), (n, d) in rf.items():
        for f, v in d.items():
            allf.setdefault(f, {}).setdefault(N, 0)
            allf[f][N] += v
    return "; ".join(f"{f}: " + ", ".join(f"N={N} in {v} runs" for N, v in sorted(d.items())) for f, d in sorted(allf.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign-dir", required=True)
    ap.add_argument("--date", default=None, help="YYYYMMDD of the plot set id")
    ap.add_argument("--regate", default=None, help="regate_r4-17.json (G2U / EQ / GT outcome re-derived under DEVIATIONS r4-17)")
    ap.add_argument("--derive-regate", default=None, help="write the r4-17 re-derivation to this file and stop")
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--repo-copy", default=None, help="also copy figures, csv, notes and README into <this dir>/<set id>/ (master copy in the repo)")
    ap.add_argument("--no-index", action="store_true")
    a = ap.parse_args()
    cdir = a.campaign_dir.rstrip("/")
    cid = os.path.basename(cdir)
    if a.derive_regate:
        rg = derive_regate(cdir)
        json.dump(rg, open(a.derive_regate, "w"), indent=1)
        print("wrote", a.derive_regate, "gates", len(rg), "changed", [k for k, v in rg.items() if v["old_pass"] != v["new_pass"]])
        return
    if not a.date:
        raise SystemExit("--date required")
    set_id = f"PLOT-B6r4U1T-{a.date}-1"
    os.makedirs(a.out_dir, exist_ok=True)
    regate = json.load(open(a.regate)) if a.regate else None
    pts, used, excluded, info = collect(cdir, regate=regate)
    if not pts:
        raise SystemExit("no usable points")
    agg = aggregate(pts)
    # sensitivity of the r4-17 ruling: same medians with the stored gates (the failed level dropped)
    pts_s, _, excl_s, _ = collect(cdir, regate=None)
    agg_s = aggregate(pts_s)
    sens = []
    for k, v in agg.items():
        w = agg_s.get(k)
        if w and w["vals"] != v["vals"]:
            sens.append((k, v["med"], w["med"], w["med"] / v["med"] - 1, v["n"], w["n"]))
    maxspread = max(v["spread"] for v in agg.values())
    gate_files = sorted(glob.glob(os.path.join(cdir, "gates", "*.json")))
    gates = [json.load(open(f)) for f in gate_files]
    cnt = {k: sum(1 for g in gates if g.get("gate") == k) for k in ("G1", "G2u", "EQ", "GT")}
    stored_fail = [os.path.basename(f) for f, g in zip(gate_files, gates) if g.get("pass") is False]
    ctx = {"maxspread": maxspread,
           "gate_text": f"G1 {cnt['G1']}, G2U {cnt['G2u']}, EQ {cnt['EQ']}, GT {cnt['GT']} files; {len(gates) - len(stored_fail)} of {len(gates)} stored as pass, {len(stored_fail)} stored as failed."}
    ids = {"cid": cid, "harness": info["harness"], "pin": info["pin"], "tier": info["tier"]}
    flagtxt = flag_sentence(pts)
    stats, made = {}, []
    fig_T(agg, a.out_dir, set_id, ids, made, ctx)
    fig_speedup(agg, a.out_dir, set_id, ids, made, ctx)
    fig_eff(agg, a.out_dir, set_id, ids, made, ctx)
    fig_clock(agg, a.out_dir, set_id, ids, made, ctx)
    fig_ratios(agg, a.out_dir, set_id, ids, made, ctx, stats)
    fig_heat(agg, a.out_dir, set_id, ids, made, ctx)
    csvp = os.path.join(a.out_dir, f"{set_id}_plotted_points.csv")
    write_csv(csvp, agg)
    for c in ARMS:
        for D in Ds_of(agg):
            for N in NS[1:]:
                s = scaling(agg, c, D, N)
                stats[f"scaling_{c}_D{D}_N{N}"] = {k: v for k, v in s.items()}
    tT, tS, tSc, tR, tClk = tables(agg)
    # ---- notes
    notes = [f"# {set_id}: notes (B6.r4U1T, stage 2, thread scaling, U(1), S = 1/2, L = 40)", "",
             f"Campaign `{cid}`, harness `{info['harness'][:12]}` (dirty = {info['dirty']}), pin `{info['pin']}`, tier `{info['tier']}`; runs used: {len(used)} (arm common), excluded runs / levels: {len(excluded)}.", "",
             "## What is measured", "",
             "Wall time per plateau sweep of finite two-site DMRG (open Heisenberg chain L = 40, S = 1/2, U(1) charge 2*Sz, k = 3, D fixed, ladder 16 ... 1024) with N = 1, 4, 8, 16 threads. "
             "Arms: `v1u` = tenpy 1.1.1 (np_conserved); `v2a` = tenpy v2 + lasyten, abelian backend; `v2f` = tenpy v2 + lasyten, fusion-tree backend; both v2 arms matched (v1 contraction order + float64 MPO). "
             "Threads run only inside MKL BLAS calls; lasyten and the Python block loops are serial; the idle OpenMP workers spin-wait (binding and KMP_BLOCKTIME unset). "
             "CPU sets N = 1 {3}, 4 {1-4}, 8 {0-7}, 16 {0-15}; shield on for N <= 8, **off at N = 16 (SMT siblings of every core in use)**. "
             "Time = median over 3 processes (rounds) of the per-process median of 3 measured sweeps; speedup S = T(1)/T(N) with the N = 1 runs of the same night.", "",
             "## T(N) in seconds (spread over processes at D = 1024 in brackets)", "", tT, "",
             "## Speedup S = T(1)/T(N), raw efficiency S/N in brackets", "", tS, "",
             "## Clock-normalized speedup (efficiency): lower bound (hottest-CPU clock) - upper bound (busy-weighted mean clock)", "",
             "S_c = S f(1)/f(N); n/a where fewer than 10 clock samples (pooled over the 3 rounds) fall in the level: short levels; the tables mark them. The band between the hottest-CPU clock and the mean clock can be wide when only the master thread is on the hot path. The mean over the N CPUs over-corrects in that case, "
             "so read the upper bound as an upper bound.", "", tSc, "",
             "## Clock (GHz): busy-weighted mean of the N benchmark CPUs / hottest benchmark CPU", "", tClk, "",
             "## Ratios to v1u and v2f/v2a at the same N", "", tR, "",
             "## Read this honestly", "",
             "* **N = 16 uses the SMT siblings of every core and the shield is off.** Compare it with N = 8 in the tables; spin-waiting OpenMP threads share cores with the serial Python / C++ thread there. "
             "Preemption counts (`noisy:preemption`) are informational at N >= 8.",
             f"* **Flags** (runs are kept when flagged, R24): {flagtxt}. Clock drops are possible (thermal limit at N = 1, power limit at N >= 4); the sampler records the clock of every benchmark CPU.",
             "* **Clock**: raw speedups and efficiencies include the lower all-core clock; the clock-normalized values remove it, as an upper bound (see above). Nothing else is corrected.",
             f"* **Gates**: {ctx['gate_text']} A G2U level with a matvec-total difference above the hard band may be stored as failed. "
             "**DEVIATIONS r4-17 (rule written after seeing the stage-2 data) keeps such a level** under the stated conditions (Lanczos round-off at the chain edges, energy and work-proxy criteria). "
             f"Effect if the level were dropped instead: {len(sens)} medians change, " + ("; ".join(f"{k[0]} N={k[1]} D={k[2]}: {100 * d:+.1f} % (n {nn} -> {nm})" for k, _, _, d, nn, nm in sens) if sens else "none") + ".",
             "* **Statistics**: n = 3 processes per point, one campaign, one machine, one model; the spread between processes is reported in the tables. No claim beyond this.",
             "* **Not tuned**: thread binding and KMP_BLOCKTIME at their defaults (what a user gets); a `KMP_BLOCKTIME=0` / `OMP_PROC_BIND` ablation was not run.", "",
             "## Gates (stored outcome | re-derived under r4-17), failures only", ""]
    any_row = False
    for f, g in zip(gate_files, gates):
        nm = os.path.basename(f)
        if g.get("gate") in ("G2u", "EQ", "GT") and (g.get("pass") is False or (regate and regate.get(nm, {}).get("old_pass") != regate.get(nm, {}).get("new_pass"))):
            n = regate.get(nm) if regate else None
            notes.append(f"* {g['gate']} `{nm.replace('.json', '')}`: stored **{'pass' if g['pass'] else 'FAIL'}**, r4-17 {'-' if not n else ('pass' if n['new_pass'] else '**FAIL**')}; "
                         f"stored messages: {'; '.join(g.get('failures', []))}")
            any_row = True
    if not any_row:
        notes.append("* none")
    notes += ["", "## Excluded runs / levels", ""] + ([f"* `{r}`: {why}" for r, why in excluded] or ["* none"])
    notes_p = os.path.join(a.out_dir, f"{set_id}_notes.md")
    open(notes_p, "w").write("\n".join(notes) + "\n")
    # ---- README manifest
    me = os.path.abspath(__file__)
    readme = [f"# {set_id}: plots of B6 round 4, stage 2 (B6.r4U1T: thread scaling of U(1) finite DMRG, tenpy v1 vs tenpy v2 abelian vs tenpy v2 fusion tree)", "",
              "Open Heisenberg chain L = 40, S = 1/2, two-site DMRG, k = 3 Lanczos, **U(1) (charge 2*Sz) in all arms**, N = 1, 4, 8, 16 threads (N = 16 = all logical CPUs, SMT, shield off), "
              "ladder D = 16 ... 1024, three interleaved rounds of three arms (36 runs). v2 arms matched (v1 contraction order + float64 MPO).", "",
              "| field | value |", "|---|---|", f"| plot set id | `{set_id}` |", f"| campaign id | `{cid}` |", f"| plan id | `{PLAN}` |",
              f"| harness SHA | `{info['harness'][:12]}` (`{info['harness']}`) |", f"| pin | `{info['pin']}` |", f"| tier | `{info['tier']}` |",
              f"| regate (r4-17) | `{a.regate}` (sha256 `{sha256(a.regate) if a.regate else '-'}`) |",
              f"| report script | `analysis/{SCRIPT}` (sha256 `{sha256(me)}`, commit `{git_commit_of(me)}`) |",
              f"| generated (UTC) | {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}, python {sys.version.split()[0]}, numpy {np.__version__}, matplotlib {matplotlib.__version__} |", "",
              "Every figure carries the identification footer (set id, figure id, campaign, plan, harness SHA, pin, tier) and states: N = 16 is SMT with the shield off; levels kept (if any) "
              "under r4-17. Figures: PNG (200 dpi) and SVG.", "", "## Figures", "", "| figure (PNG) | what it shows | sha256 PNG |", "|---|---|---|"]
    what = {"fig1": "T per plateau sweep vs N, one panel per D, three arms; median + min-max over processes.",
            "fig2": "Speedup T(1)/T(N) vs N per D, same-round bands, ideal S = N dotted.",
            "fig3": "Raw efficiency S/N vs N per D.",
            "fig4": "Clock of the benchmark CPUs and clock-normalized speedup / efficiency (D = 256, 512, 1024), band mean-clock (upper) to hottest-CPU clock (lower).",
            "fig5": "Ratios v2a/v1u, v2f/v1u, v2f/v2a vs N, one line per D, same-round bands.",
            "fig6": "Speedup / efficiency table (heat map) per arm, D and N."}
    for name, png, svg in made:
        readme.append(f"| `{os.path.basename(png)}` | {what[name[:4]]} | `{sha256(png)}` |")
    readme += ["", f"Plotted numbers: `{os.path.basename(csvp)}` (sha256 `{sha256(csvp)}`); notes with the key tables, flags, gates and exclusions: `{os.path.basename(notes_p)}`.", "",
               "## Sources (sha256 of every result.json used; the sampler.jsonl next to it supplies the clock)", "", "| run | sha256 |", "|---|---|"]
    for f in used:
        readme.append(f"| `{os.path.basename(os.path.dirname(f))}` | `{sha256(f)}` |")
    readme += ["", "## Rules and honesty", "",
               "* Plateau flag as stored in result.json (the round-4 harness has the r4-16 plateau rule); runs and levels that did not end ok / complete are listed in the notes.",
               "* Levels in a failed G2U / EQ / GT gate are invalid; with `--regate` the re-derived r4-17 outcome is used (soft failures are kept). Stored gate files and logs are not changed.",
               "* N = 16: both SMT threads of all 8 cores, shield off, sampler and harness on CPU 8 (shared); efficiency per logical CPU.",
               "* Clock-normalization: busy-weighted mean clock over the N CPUs (upper bound) and hottest-CPU clock (lower bound); only for D >= 256; the clock is not corrected anywhere else.",
               "* Nothing extrapolated is plotted; N = 12 was not measured (r4-7).",
               "* Regenerate (two steps): `python3 -I -B analysis/b6_report.py --campaign-dir <dir> --derive-regate campaigns/" + cid + "/regate_r4-17.json` then "
               "`nice -n 19 python3 -I -B analysis/b6_report.py --campaign-dir <dir> --date " + a.date + " --regate campaigns/" + cid + "/regate_r4-17.json` "
               "(`<dir>` = `${BENCH_WORK}/b3r4/results/dev/" + cid + "`; set MPLCONFIGDIR and TMPDIR outside home)."]
    open(os.path.join(a.out_dir, "README.md"), "w").write("\n".join(readme) + "\n")
    stats_p = os.path.join(a.out_dir, f"{set_id}_stats.json")
    json.dump({"set_id": set_id, "campaign": cid, "stats": stats, "excluded": excluded, "r4_17_sensitivity": [list(map(str, x)) for x in sens]}, open(stats_p, "w"), indent=1, default=str)
    if a.repo_copy:
        import shutil
        dst = os.path.join(a.repo_copy, set_id)
        os.makedirs(dst, exist_ok=True)
        for fn in os.listdir(a.out_dir):
            if fn.startswith(set_id) or fn == "README.md":
                shutil.copy2(os.path.join(a.out_dir, fn), dst)
    if not a.no_index:
        idx = os.path.join(os.path.dirname(a.out_dir.rstrip("/")), "INDEX.md")
        row = (f"| `{os.path.basename(a.out_dir.rstrip('/'))}/` | U(1) finite DMRG thread scaling: tenpy v1 (`v1u`) vs tenpy v2 abelian (`v2a`) vs tenpy v2 fusion tree (`v2f`), "
               f"Heisenberg chain S=1/2, L=40, ladder D=16..1024, N=1, 4, 8, 16 threads (N=16 = SMT siblings in use, shield off); T vs N, speedup, raw and clock-normalized efficiency, ratios | "
               f"{set_id} | {cid} |")
        txt = open(idx).read()
        if set_id not in txt:
            lines = txt.rstrip("\n").split("\n")
            last = max(i for i, ln in enumerate(lines) if ln.startswith("| `round"))
            lines.insert(last + 1, row)
            open(idx, "w").write("\n".join(lines) + "\n")
    print("wrote", set_id, "->", a.out_dir)


if __name__ == "__main__":
    main()
