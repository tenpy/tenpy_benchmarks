#!/usr/bin/env python3
"""b2r2_plots.py: figures of B2 round 2 (B2.r2M: tenpy v1 vs tenpy v2-matched) with the same figure types as round 1
(the round-1 plot script is not part of this repository), plus an optional comparison figure.

Plot set  PLOT-B2r2M-<UTC date>-1   (every figure carries the identification footer, every file name starts with the set id)

  python3 -I -B analysis/plots/b2r2_plots.py \
      --campaign-dir ${BENCH_WORK}/b2r2/results/dev/C-<UTC>-b2r2M-all \
      --date YYYYMMDD [--round1-dir <b2r1 campaign dir>] \
      [--out-dir ${BENCH_PLOTS}/round2_tenpy_v1_vs_v2_matched] [--no-index]

Figures: fig1 sweep time vs D | fig2 ratio v2m/v1 (+ central matvec/update ratios) | fig3 scaling exponents (fits, D^3 reference, recorded
contraction cost) | fig4 peak memory vs D | fig5 central-bond times and achieved chi | fig6 (needs --round1-dir) comparison v2 as shipped
(round 1, read-only) vs v2 matched vs v1: sweep time and ratio to v1 at the common D.
Reads (read-only): <campaign>/R-B2-*/result.json (arm common, status ok, complete plateau levels: the same filter as analysis/b2_report.py;
interrupted/failed runs never enter), <campaign>/harness_state.json. Writes into <out-dir> (default
${BENCH_PLOTS}/round2_tenpy_v1_vs_v2_matched/): figures (.png 200 dpi + .svg), plotted_points.csv, README.md
(manifest with sha256 of every source file and figure) and (default) one row in <out-dir>/../INDEX.md.
Needs only python3 + numpy + matplotlib. Set MPLCONFIGDIR and TMPDIR outside the home directory; run it with nice -n 19.
"""
import argparse
import csv
import datetime as dt
import glob
import hashlib
import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib.gridspec import GridSpec             # noqa: E402
from matplotlib.lines import Line2D                  # noqa: E402
from matplotlib.ticker import ScalarFormatter, NullLocator, LogLocator   # noqa: E402

SCRIPT = os.path.basename(__file__)
PLAN = "B2.r2M"
ADAPT = "F1:explicit_order_v1, F2:float64_mpo"
DEFAULT_OUT = os.path.join(os.environ.get("BENCH_PLOTS", "benchmark_plots"), "round2_tenpy_v1_vs_v2_matched")   # BENCH_PLOTS: plot output root (outside the repository; plots are not published)
C_V1, C_V2M, C_V2S = "#0072B2", "#D55E00", "#CC79A7"       # colorblind-safe (Okabe-Ito): v1, v2 matched, v2 as shipped
EXCL = {}   # (code, S, D) -> [per-process median sweep time of levels excluded because their round pair failed G2]
C_S = {0.5: "#009E73", 1.0: "#CC79A7"}

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12.5, "axes.labelsize": 11.5, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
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
    xs = sorted(xs)
    n = len(xs)
    return None if not n else (xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2]))


def lsq(Ds, ts):
    if len(Ds) < 2:
        return None
    p, _ = np.polyfit(np.log(Ds), np.log(ts), 1)
    return float(p)


def SL(S):
    return "S = 1/2" if S == 0.5 else "S = 1"


# ---------------------------------------------------------------- campaign data (same filter as analysis/b2_report.py)
def g2_invalid(cdir):
    """{(run_id, D)} of failed G2 levels (same rule as analysis/b2_report.py g2_invalid: invalid until explained)."""
    import re
    bad = set()
    for f in glob.glob(os.path.join(cdir, "gates", "g2-*.json")):
        g = json.load(open(f))
        runs = [os.path.basename(os.path.normpath(g.get("inputs", {}).get(k) or "")) for k in ("v1", "v2")]
        for msg in g.get("failures", []):
            m = re.match(r"D=(\d+):", msg)
            if m:
                bad |= {(rid, int(m.group(1))) for rid in runs}
    return bad


def collect(cdir, want_codes, adapt_required=None):
    pts, used, excluded, contr, ident = {}, [], [], {}, {}
    g2bad = g2_invalid(cdir)
    for f in sorted(glob.glob(os.path.join(cdir, "R-B2-*", "result.json"))):
        r = json.load(open(f))
        idt = r["identity"]
        if idt["arm"] != "common" or idt["code"] not in want_codes:
            continue
        if idt["status"] not in ("ok", "timeout"):
            excluded.append((idt["run_id"], "status " + idt["status"]))
            continue
        if adapt_required is not None:
            ad = r.get("v2_adaptations") or r["code"].get("v2_adaptations")
            if idt["code"] == "v2m" and ad != adapt_required:
                raise SystemExit(f"{idt['run_id']}: v2_adaptations {ad} != {adapt_required}")
            if idt["code"] == "v2m" and not r["gates"]["G0"]["pass"]:
                raise SystemExit(f"{idt['run_id']}: G0 not passed")
        used.append(f)
        ident.update({"pin": idt["pin"], "tier": idt["tier"], "harness": r["harness"]["git"]["head"]})
        con = r["gates"]["G0"]["recorded"]["contraction"]
        contr.setdefault(idt["code"], set()).add(con["cost"] + "  ||  " + con["order"].replace("\n", "/"))
        for lv in r["levels"]:
            if not lv.get("complete"):
                continue
            if not lv.get("plateau"):
                excluded.append((idt["run_id"], f"D={lv['D']} not plateau"))
                continue
            if (idt["run_id"], int(lv["D"])) in g2bad:
                excluded.append((idt["run_id"], f"D={lv['D']} failed G2"))
                if "v2m" in want_codes:
                    EXCL.setdefault((idt["code"], float(idt["S"]), int(lv["D"])), []).append(median(lv["t_meas_s"]))
                continue
            comp = lv.get("components", {})
            mv, i0 = comp.get("t_matvec_ns") or [], comp.get("i0")
            cen = [s["t_update_s"][k] for s in lv["sweeps"] if s["measured"] for k, i in enumerate(s["i0"]) if i == i0]
            key = (idt["code"], float(idt["S"]), int(lv["D"]))
            pts.setdefault(key, []).append({
                "run_id": idt["run_id"], "t": median(lv["t_meas_s"]), "matvec_s": median(mv) / 1e9 if mv else None,
                "upd_center_s": median(cen), "flags": idt["flags"], "round": idt["round"],
                "hwm_gb": max(s["hwm_kb"] for s in lv["sweeps"]) / 1048576.0, "chi": lv["chi"], "chi_max": max(lv["chi"]),
                "edge_below": lv.get("edge_below_target")})
    return pts, used, excluded, contr, ident


def aggregate(pts):
    out = {}
    for key, ps in pts.items():
        code, S, D = key

        def stat(name):
            v = [p[name] for p in ps if p[name] is not None]
            return {"med": median(v), "lo": min(v), "hi": max(v), "vals": v} if v else None
        flagged = [p for p in ps if any(f in ("noisy:swap_activity", "noisy:throttle") for f in p["flags"])]
        out[key] = {"code": code, "S": S, "D": D, "n": len(ps), "n_rerun": sum(1 for p in ps if p["round"] >= 90), "t": stat("t"),
                    "mv": stat("matvec_s"), "upd": stat("upd_center_s"), "mem": stat("hwm_gb"), "n_flag": len(flagged),
                    "flags": sorted({f for p in ps for f in p["flags"]}), "run_ids": [p["run_id"] for p in ps]}
        t = out[key]["t"]
        out[key]["spread"] = (t["hi"] - t["lo"]) / t["med"]
    return out


def series(agg, code, S):
    return sorted([v for k, v in agg.items() if k[0] == code and k[1] == S], key=lambda v: v["D"])


# ---------------------------------------------------------------- drawing helpers
def fmt_axes(ax, Ds, ylabel=None, xlabel="bond dimension D"):
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(Ds)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=20))
    ax.grid(True, which="major", color="#bbbbbb", lw=0.7, alpha=0.7)
    ax.grid(True, which="minor", axis="y", color="#dddddd", lw=0.4, alpha=0.6)
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.margins(x=0.06)


def draw_pts(ax, sr, field, color, marker, label, ls="-", hollow=False, ms=8, ring=True, dots=True, bars=True, lw=1.8, zorder=3):
    sr = [s for s in sr if s[field]]
    if not sr:
        return
    D = np.array([s["D"] for s in sr], float)
    med = np.array([s[field]["med"] for s in sr])
    lo = np.array([s[field]["lo"] for s in sr])
    hi = np.array([s[field]["hi"] for s in sr])
    if bars:
        ax.errorbar(D, med, yerr=[med - lo, hi - med], fmt="none", ecolor=color, elinewidth=1.4, capsize=4, capthick=1.4, zorder=zorder)
    ax.plot(D, med, ls=ls, color=color, lw=lw, zorder=zorder)
    if dots:
        for s in sr:
            v = s[field]["vals"]
            if len(v) > 1:
                jit = 1 + 0.025 * (np.arange(len(v)) - (len(v) - 1) / 2)
                ax.plot(s["D"] * jit, v, ls="none", marker=".", ms=4.5, color=color, alpha=0.65, zorder=zorder + 0.1)
    ax.plot(D, med, ls="none", marker=marker, ms=ms, mfc="white" if hollow else color, mec=color, mew=1.8, zorder=zorder + 0.2, label=label)
    if field == "t":
        for s in sr:
            ex = EXCL.get((s["code"], s["S"], s["D"]))
            if ex:
                ax.plot([s["D"] * (1 + 0.04 * (i + 1)) for i in range(len(ex))], ex, ls="none", marker="x", ms=8, mew=2.0, color="#B00020", zorder=zorder + 0.4)
                if s["code"] == "v2m":
                    ax.annotate(f"n = {s['n']} (v1 and v2m)", (s["D"], s["t"]["med"]), xytext=(-8, 12), textcoords="offset points", fontsize=8.8, color="#B00020",
                                ha="right", fontweight="bold", zorder=zorder + 0.5)
    if ring:
        fl = [s for s in sr if s["n_flag"] > 0]
        if fl:
            ax.plot([s["D"] for s in fl], [s[field]["med"] for s in fl], ls="none", marker="o", ms=ms + 5, mfc="none", mec="#222222",
                    mew=0.9, alpha=0.8, zorder=zorder - 0.5)


EXCL_HANDLE = Line2D([], [], ls="none", marker="x", ms=8, mew=2.0, color="#B00020",
                     label="red ×: process level excluded (its v1/v2m round pair failed G2); point has n = 2")
RING_HANDLE = Line2D([], [], ls="none", marker="o", ms=11, mfc="none", mec="#222222", mew=0.9,
                     label="ring: ≥1 process flagged noisy:swap_activity / throttle")


def ref_line(ax, D0, t0, p, Dmax, label=None, color="#555555", ls="--", lw=1.1, Dmin=None, dy=1.0, fs=9.5):
    Dl = np.array([Dmin or D0, Dmax], float)
    ax.plot(Dl, t0 * (Dl / D0) ** p, ls=ls, color=color, lw=lw, zorder=1)
    if label:
        ax.annotate(label, (Dmax, t0 * (Dmax / D0) ** p * dy), fontsize=fs, color=color, ha="left", va="center", xytext=(4, 0),
                    textcoords="offset points", zorder=5, annotation_clip=False)


def stamp(fig, figid, set_id, ids, notes):
    """identification footer (owner requirement): set id, figure id, campaign(s), plan, harness SHA, pin, tier, v2_adaptations."""
    figw, figh = fig.get_size_inches()
    cpl = int(figw * 72 / (8.0 * 0.60)) - 2
    id_line = (f"{set_id} | {figid} | campaign {ids['cid']} | plan {PLAN} | harness SHA {ids['harness'][:7]} | pin {ids['pin']} | tier {ids['tier']} | "
               f"v2_adaptations {ADAPT}" + (f" | round-1 data: {ids['cid1']} (read-only)" if ids.get("cid1") else ""))
    id_lines = textwrap.wrap(id_line, cpl, break_long_words=False)
    cpn = int(figw * 72 / (8.2 * 0.56)) - 2
    nl = []
    for n in notes:
        nl += textwrap.wrap(n, cpn, break_long_words=False)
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


def ratio_series(agg, S, num="v2m", den="v1"):
    a, b = {s["D"]: s for s in series(agg, num, S)}, {s["D"]: s for s in series(agg, den, S)}
    out = []
    for D in sorted(set(a) & set(b)):
        x, y = a[D], b[D]
        out.append((D, x["t"]["med"] / y["t"]["med"], x["t"]["lo"] / y["t"]["hi"], x["t"]["hi"] / y["t"]["lo"], x))
    return out


# ---------------------------------------------------------------- figures
def fig1(agg, outdir, set_id, ids, made, stats):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.0), sharey=True)
    for ax, S in zip(axes, (0.5, 1.0)):
        v1, v2 = series(agg, "v1", S), series(agg, "v2m", S)
        if not v1 or not v2:
            continue
        draw_pts(ax, v1, "t", C_V1, "o", f"tenpy v1 (n = {max(x['n'] for x in v1)} processes; 2 where marked)")
        draw_pts(ax, v2, "t", C_V2M, "o", f"tenpy v2-matched (n = {max(x['n'] for x in v2)} processes; 2 where marked)")
        Ds = sorted({s["D"] for s in v1 + v2})
        fmt_axes(ax, Ds, ylabel="wall time per plateau sweep  (s)" if S == 0.5 else None)
        ax.set_title(f"{SL(S)},  L = 40 open Heisenberg chain")
        ylo, yhi = ax.get_ylim()
        ax.set_ylim(ylo / 1.8, yhi * 1.6)
        o = {s["D"]: s for s in v1}
        for s in v2:
            if s["D"] in o:
                ax.annotate(f"×{s['t']['med'] / o[s['D']]['t']['med']:.2f}", (s["D"], s["t"]["med"]), xytext=(9, -14), textcoords="offset points",
                            fontsize=9.5, color=C_V2M, ha="left", fontweight="bold")
        if S == 0.5:
            h, l = ax.get_legend_handles_labels()
            fig.legend(h + [RING_HANDLE, EXCL_HANDLE], l + [RING_HANDLE.get_label(), EXCL_HANDLE.get_label()], loc="upper center", ncol=2, fontsize=9.3,
                       bbox_to_anchor=(0.5, 0.955), frameon=True)
    sp = max(a["spread"] for a in agg.values())
    note = ["Marker = median over processes of the per-process median of 3 measured plateau sweeps; bars = min–max over the n processes of the interleaved rounds "
            f"(reruns included, listed in the README); small dots = individual processes. Largest spread between processes {100 * sp:.1f} %. Labels ×N = v2-matched / v1 time at the same D.",
            "Single thread on CPU 3, no symmetry, two-site DMRG, k = 3 Lanczos, identical chi profiles in both codes (G2). tenpy v2-matched: F1 explicit v1 contraction order "
            "(chi^3 matvec) + F2 float64 MPO and MPS, so it does the same flops in the same dtype as v1 (G0 enforced). Not what v2 does as shipped (round 1, fig 6).",
            "Ring = at least one process of the point carries noisy:swap_activity or noisy:throttle.",
            "Red × = a process whose level was excluded from the medians because the G2 comparison of its round pair failed at that D (matvec totals differ by more than the 1 % band, "
            "see README 'Excluded levels'); the labelled points rest on n = 2 processes per code. Energies and chi profiles of those pairs agreed."]
    fig.suptitle("Time per plateau sweep vs bond dimension: tenpy v1 vs tenpy v2-matched (equal work)", fontsize=14, y=0.985)
    ff = stamp(fig, "Fig 1: sweep time vs D", set_id, ids, note)
    fig.tight_layout(rect=(0, ff, 1, 0.84))
    save(fig, outdir, set_id, "fig1_sweep_time_vs_D", made)


def fig2(agg, outdir, set_id, ids, made, stats):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    ax = axes[0]
    allD = set()
    for S in (0.5, 1.0):
        rs = ratio_series(agg, S)
        if not rs:
            continue
        D = np.array([r[0] for r in rs], float)
        r, lo, hi = (np.array([x[i] for x in rs]) for i in (1, 2, 3))
        ax.errorbar(D, r, yerr=[r - lo, hi - r], fmt="none", ecolor=C_S[S], elinewidth=1.4, capsize=4, capthick=1.4)
        ax.plot(D, r, "-o", color=C_S[S], lw=2, ms=8, label=SL(S) + f"  (n = {rs[0][4]['n']} v2m / {series(agg, 'v1', S)[0]['n']} v1)")
        fl = [x[0] for x in rs if x[4]["n_flag"] > 0]
        if fl:
            ax.plot(fl, [r[list(D).index(d)] for d in fl], ls="none", marker="o", ms=16, mfc="none", mec="#222222", mew=0.9, alpha=0.8)
        for d, rr in zip(D, r):
            ax.annotate(f"{rr:.2f}", (d, rr), xytext=(6, -14 if S == 0.5 else 8), textcoords="offset points", fontsize=9.5, color=C_S[S], fontweight="bold")
        allD |= set(D)
        stats[f"ratio_S{S}"] = [(int(d), float(rr), float(a), float(b)) for d, rr, a, b in zip(D, r, lo, hi)]
    ax.axhline(1, color="#555555", lw=1.0)
    ax.annotate("v2m = v1", (min(allD or [16]), 1), xytext=(0, 4), textcoords="offset points", fontsize=9.5, color="#555555")
    fmt_axes(ax, sorted(allD) or [16], ylabel="t_sweep(v2-matched) / t_sweep(v1)")
    ax.set_ylim(0.2, 3)
    ax.set_title("Sweep-time ratio v2-matched / v1 (L = 40)")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h + [RING_HANDLE], l + [RING_HANDLE.get_label()], loc="upper left", frameon=True, framealpha=0.95)
    ax = axes[1]
    for S in (0.5, 1.0):
        for fld, mk, ls, nm in (("mv", "s", "-", "one matvec at the central bond"), ("upd", "^", "--", "central-bond DMRG update")):
            a, b = {s["D"]: s for s in series(agg, "v2m", S)}, {s["D"]: s for s in series(agg, "v1", S)}
            Ds = sorted(set(a) & set(b))
            if not Ds:
                continue
            r = [a[D][fld]["med"] / b[D][fld]["med"] for D in Ds]
            ax.plot(Ds, r, ls=ls, marker=mk, color=C_S[S], lw=1.8, ms=7.5, label=f"{SL(S)}: {nm}")
            stats[f"ratio_{fld}_S{S}"] = [(int(d), float(x)) for d, x in zip(Ds, r)]
    ax.axhline(1, color="#555555", lw=1.0)
    fmt_axes(ax, sorted(allD) or [16], ylabel="time(v2-matched) / time(v1)")
    ax.set_ylim(0.2, 3)
    ax.set_title("Same ratio for the components at the central bond")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=9.2)
    note = ["Left: ratio of the median plateau-sweep times; bars = [min v2m / max v1, max v2m / min v1] over the processes. Right: ratio of the median time of one effective-H matvec "
            "at the central bond (untimed probe, 5 repetitions per level) and of the median central-bond update. A ratio of 1 means v2's tensor layer costs the same as v1's at equal work.",
            "Both codes use float64 and the order theta.Lp, .W0, .W1, .Rp. Remaining differences are the tensor layer (C++ lasyten + numpy blocks vs Python np_conserved), the Lanczos loop "
            "and bindings, and possibly CPU clock (reported in the analysis table F-1)."]
    fig.suptitle("Ratio of tenpy v2-matched to tenpy v1 (equal work)", fontsize=14, y=0.985)
    ff = stamp(fig, "Fig 2: ratio v2m/v1 vs D", set_id, ids, note)
    fig.tight_layout(rect=(0, ff, 1, 0.93))
    save(fig, outdir, set_id, "fig2_ratio_v2m_over_v1", made)


def fit_range(sr, dmin):
    sel = [s for s in sr if s["D"] >= dmin]
    return sel if len(sel) >= 2 else sr[-3:]


def fig3(agg, contr, outdir, set_id, ids, made, stats, fit_dmin):
    note = ["Panels (a), (b): CAMPAIGN data (marker = median of n processes, bars = min–max). Thick translucent lines = least-squares power law t ∝ D^p through the plotted medians of the "
            f"stated D range (D ≥ {fit_dmin}, else the last 3 points); dashed/dash-dotted/dotted = D³, D² and D⁴ guide lines anchored at the first fitted point (D⁴ = chi^4 d^4 w, the cost of the full-operator order of v2 as shipped, round 1; "
            "red × / n = 2: points whose round pair failed G2 at that D, only 2 processes remain). "
            "Fitted exponents depend on the D range (see `--fit-dmin`). "
            "The text panel lists the contraction cost recorded in the result files (G0): neither code has a chi^4 term."]
    fig = plt.figure(figsize=(14, 9.6))
    ff = stamp(fig, "Fig 3: scaling with D", set_id, ids, note)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 0.42], hspace=0.35, wspace=0.12, left=0.07, right=0.985, top=0.86, bottom=ff + 0.04)
    fitinfo = {}
    for k, S in enumerate((0.5, 1.0)):
        ax = fig.add_subplot(gs[0, k], sharey=None)
        v1, v2 = series(agg, "v1", S), series(agg, "v2m", S)
        if not v1 or not v2:
            continue
        draw_pts(ax, v1, "t", C_V1, "o", "tenpy v1")
        draw_pts(ax, v2, "t", C_V2M, "o", "tenpy v2-matched")
        for sr, col, nm in ((v1, C_V1, "v1"), (v2, C_V2M, "v2m")):
            sel = fit_range(sr, fit_dmin)
            Ds = np.array([s["D"] for s in sel], float)
            ts = np.array([s["t"]["med"] for s in sel])
            p = lsq(Ds, ts)
            kf = np.polyfit(np.log(Ds), np.log(ts), 1)
            Dl = np.geomspace(Ds.min() / 1.3, Ds.max() * 1.3, 20)
            ax.plot(Dl, np.exp(kf[1]) * Dl ** kf[0], ls="-", color=col, lw=2.6, alpha=0.30, zorder=2)
            loc = [float(np.log(sel[i + 1]["t"]["med"] / sel[i]["t"]["med"]) / np.log(sel[i + 1]["D"] / sel[i]["D"])) for i in range(len(sel) - 1)]
            fitinfo[(S, nm)] = (p, int(Ds.min()), int(Ds.max()), len(Ds), loc)
            ax.text(0.02, 0.97 if nm == "v2m" else 0.915, f"{'v2-matched' if nm == 'v2m' else 'v1'} fit: D^{p:.2f}   ({len(Ds)} points, D = {int(Ds.min())}–{int(Ds.max())})",
                    transform=ax.transAxes, color=col, fontsize=10.2, va="top", fontweight="bold" if nm == "v2m" else "normal")
        sel = fit_range(v2, fit_dmin)
        d0, t0 = sel[0]["D"], sel[0]["t"]["med"]
        Dmax = v2[-1]["D"] * 1.3
        ref_line(ax, d0, t0, 3, Dmax, label="D³", color="#444444", ls="--", lw=1.2)
        ref_line(ax, d0, t0, 2, Dmax, label="D²", color="#777777", ls="-.", lw=1.2)
        ref_line(ax, d0, t0, 4, Dmax, label="D⁴", color="#B00020", ls=":", lw=1.2)
        fmt_axes(ax, sorted({s["D"] for s in v1 + v2}), ylabel="wall time per plateau sweep  (s)" if k == 0 else None)
        ax.set_title(f"({'ab'[k]}) {SL(S)}, L = 40")
        if k == 0:
            h, l = ax.get_legend_handles_labels()
            ax.legend(h + [EXCL_HANDLE], l + ["red ×: excluded (G2), n = 2"], loc="lower right", frameon=True)
    stats["fits"] = {f"{S}|{nm}": v for (S, nm), v in fitinfo.items()}
    axT = fig.add_subplot(gs[1, :])
    axT.axis("off")
    lines = [f"{'series':<22}{'D range':<11}{'pts':>4}{'p':>7}   local slopes D→2D"]
    for (S, nm), (p, a, b, n, loc) in sorted(fitinfo.items()):
        lines.append(f"{('v2-matched' if nm == 'v2m' else 'v1') + ' ' + SL(S).replace(' ', ''):<22}{f'{a}–{b}':<11}{n:>4}{p:>7.2f}   {', '.join(f'{x:.2f}' for x in loc)}")
    c2 = sorted(contr.get("v2m", {"(none)"}))[0].split("  ||  ")
    c1 = sorted(contr.get("v1", {"(none)"}))[0].split("  ||  ")
    lines += ["", f"recorded contraction cost  v2-matched: {c2[0]}", f"                           v1: {c1[0]}"]
    axT.text(0.0, 1.0, "\n".join(lines), family="DejaVu Sans Mono", fontsize=9.4, va="top", ha="left", linespacing=1.35)
    fig.suptitle("Scaling of the sweep time with D: tenpy v1 and tenpy v2-matched (fitted exponents, D³, D² and D⁴ guide lines)", fontsize=14, y=0.985)
    save(fig, outdir, set_id, "fig3_scaling_with_D", made)


def fig4(agg, outdir, set_id, ids, made, stats):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), sharey=True)
    for ax, S in zip(axes, (0.5, 1.0)):
        v1, v2 = series(agg, "v1", S), series(agg, "v2m", S)
        if not v1 or not v2:
            continue
        draw_pts(ax, v1, "mem", C_V1, "o", "tenpy v1", ring=False)
        draw_pts(ax, v2, "mem", C_V2M, "o", "tenpy v2-matched", ring=False)
        fmt_axes(ax, sorted({s["D"] for s in v1 + v2}), ylabel="peak resident memory of the process  (GiB)" if S == 0.5 else None)
        ax.set_title(f"{SL(S)},  L = 40")
        for s, col, dx in ((v2[-1], C_V2M, -8), (v1[-1], C_V1, -8)):
            ax.annotate(f"{s['mem']['med']:.2f} GiB", (s["D"], s["mem"]["med"]), xytext=(dx, 7 if col == C_V2M else -16), textcoords="offset points", ha="right",
                        fontsize=10, color=col, fontweight="bold")
        if S == 0.5:
            h, l = ax.get_legend_handles_labels()
            fig.legend(h, l, loc="upper center", ncol=2, fontsize=9.3, bbox_to_anchor=(0.5, 0.945), frameon=True)
    note = ["Peak RSS = VmHWM of the benchmark process (driver record hwm_kb) at the end of the last sweep of each level (contains everything allocated up to that level). Median over the processes "
            "of the point, bars = min–max. v2-matched forms no effective operator, so its memory is the MPS + environments + theta/SVD workspace (compare round 1: v2 as shipped needed the D^4 d^4 operator)."]
    fig.suptitle("Peak memory vs bond dimension: tenpy v1 vs tenpy v2-matched", fontsize=14, y=0.985)
    ff = stamp(fig, "Fig 4: peak RSS vs D", set_id, ids, note)
    fig.tight_layout(rect=(0, ff, 1, 0.865))
    save(fig, outdir, set_id, "fig4_peak_memory_vs_D", made)


def fig5(agg, pts, outdir, set_id, ids, made, stats):
    note = ["(a), (b): central bond = site pair 19–20 (i0 = L/2 − 1 = 19). Markers with bars = median and min–max over processes. The matvec is an untimed probe of 5 repetitions at the end of each "
            "level; the update is the median over the measured sweeps of the per-update stamp at i0. (c), (d): chi profile of the MPS after the first process of each code at a few levels: v1 (line) and "
            "v2-matched (hollow circles) coincide (G2 hard gate); check over all complete plateau levels: max chi equals D and edge_below_target is empty."]
    fig = plt.figure(figsize=(14, 11.4))
    ff = stamp(fig, "Fig 5: central-bond times, achieved chi", set_id, ids, note)
    gs = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.18, left=0.08, right=0.975, top=0.84, bottom=ff + 0.065)
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    for ax, S, tag in ((axs[0], 0.5, "(a)"), (axs[1], 1.0, "(b)")):
        v1, v2 = series(agg, "v1", S), series(agg, "v2m", S)
        for fld, mk, ls, nm in (("upd", "o", "-", "central-bond update"), ("mv", "x", ":", "one matvec at the central bond")):
            draw_pts(ax, v1, fld, C_V1, mk, f"tenpy v1: {nm}", ls=ls, ms=8, ring=False, dots=False)
            draw_pts(ax, v2, fld, C_V2M, mk, f"tenpy v2-matched: {nm}", ls=ls, ms=8, ring=False, dots=False)
        fmt_axes(ax, sorted({s["D"] for s in v1 + v2}), ylabel="time at the central bond  (s)" if S == 0.5 else None)
        ax.set_title(f"{tag} {SL(S)},  L = 40: central bond (site pair 19–20)")
    fig.legend(handles=[Line2D([], [], color=C_V1, marker="o", ls="-", ms=8, label="tenpy v1: central-bond update"),
                        Line2D([], [], color=C_V2M, marker="o", ls="-", ms=8, label="tenpy v2-matched: central-bond update"),
                        Line2D([], [], color=C_V1, marker="x", ls=":", ms=8, mew=2, label="tenpy v1: one matvec at the central bond"),
                        Line2D([], [], color=C_V2M, marker="x", ls=":", ms=8, mew=2, label="tenpy v2-matched: one matvec at the central bond")],
               loc="upper center", ncol=2, fontsize=9.3, bbox_to_anchor=(0.5, 0.935), frameon=True)
    chk = {}
    for (code, S, D), ps in pts.items():
        for p in ps:
            chk.setdefault((code, S, D), []).append((p["chi_max"] == D, p["edge_below"] in ([], None)))
    n_tot = sum(len(v) for v in chk.values())
    n_ok = sum(sum(1 for a, b in v if a and b) for v in chk.values())
    stats["chi_check"] = (n_ok, n_tot)
    for ax, S, tag in ((axs[2], 0.5, "(c)"), (axs[3], 1.0, "(d)")):
        Ds = sorted({D for (c, s, D) in pts if s == S and c == "v2m"})
        Dshow = [Ds[i] for i in sorted({0, len(Ds) // 2, len(Ds) - 1})] if Ds else []
        for D in Dshow:
            if ("v1", S, D) not in pts or ("v2m", S, D) not in pts:
                continue
            p1, p2 = pts[("v1", S, D)][0]["chi"], pts[("v2m", S, D)][0]["chi"]
            same = all(q["chi"] == p1 for q in pts[("v1", S, D)] + pts[("v2m", S, D)])
            x = np.arange(1, len(p1) + 1)
            ax.plot(x, p1, "-", color=C_V1, lw=2.6, alpha=0.9, label="v1 (line)" if D == Dshow[0] else None)
            ax.plot(x, p2, "o", color=C_V2M, ms=4.6, mfc="none", mew=1.1, label="v2-matched (circles)" if D == Dshow[0] else None)
            ax.axhline(D, color="#aaaaaa", lw=0.8, ls=":")
            ax.annotate(f"D = {D}", (len(p1), D), xytext=(4, 0), textcoords="offset points", fontsize=9.5, va="center", color="#444444", annotation_clip=False)
            stats.setdefault("chi_same", {})[f"S{S}_D{D}"] = bool(same and p1 == p2)
        ax.set_xlabel("bond index (MPS state after the level)")
        ax.set_ylabel("achieved bond dimension chi" if S == 0.5 else "")
        ax.set_yscale("log", base=2)
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_title(f"{tag} achieved chi profile, {SL(S)}")
        ax.grid(True, color="#dddddd", lw=0.6)
        ax.legend(loc="lower center", frameon=True, framealpha=0.95, fontsize=9)
        ax.set_xlim(0, 44)
    axs[3].text(0.5, 0.50, f"max chi = D and no bond below target at the plateau:\n{n_ok}/{n_tot} levels (all runs, v1 and v2-matched)", transform=axs[3].transAxes, ha="center", va="center",
                fontsize=9.5, bbox=dict(boxstyle="round", fc="#EEF5EE", ec="#559955"))
    fig.suptitle("Central-bond cost and achieved bond dimension (identical work in v1 and v2-matched)", fontsize=14, y=0.985)
    save(fig, outdir, set_id, "fig5_central_bond_and_chi_check", made)


def fig6(agg, agg1, outdir, set_id, ids, made, stats):
    """Optional comparison: v2 as shipped (round 1) vs v2 matched (round 2) vs v1 (round 2), common D only."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.0))
    for ax, S in zip(axes[:2], (0.5, 1.0)):
        v1, v2m, v2s = series(agg, "v1", S), series(agg, "v2m", S), series(agg1, "v2", S)
        v1o = series(agg1, "v1", S)
        draw_pts(ax, v1o, "t", C_V1, "o", "tenpy v1, round 1 (same code, other campaign)", hollow=True, ms=7, ls=":", bars=False, dots=False, ring=False, lw=1.0)
        draw_pts(ax, v1, "t", C_V1, "o", "tenpy v1, round 2")
        draw_pts(ax, v2m, "t", C_V2M, "o", "tenpy v2-matched, round 2")
        draw_pts(ax, v2s, "t", C_V2S, "s", "tenpy v2 as shipped, round 1 (read-only)")
        fmt_axes(ax, sorted({s["D"] for s in v1 + v2m + v2s + v1o}), ylabel="wall time per plateau sweep  (s)" if S == 0.5 else None)
        ax.set_title(f"{SL(S)},  L = 40")
        ax.set_ylim(top=ax.get_ylim()[1] * 6)
        if S == 0.5:
            ax.legend(loc="upper left", fontsize=8.8, frameon=True)
    ax = axes[2]
    for S in (0.5, 1.0):
        a, b = {s["D"]: s for s in series(agg1, "v2", S)}, {s["D"]: s for s in series(agg1, "v1", S)}
        Ds = sorted(set(a) & set(b))
        if Ds:
            ax.plot(Ds, [a[D]["t"]["med"] / b[D]["t"]["med"] for D in Ds], "-s", color=C_V2S, lw=2, ms=8, mfc="white" if S == 1.0 else C_V2S,
                    label=f"{SL(S)}: v2 as shipped / v1 (round 1)")
        rs = ratio_series(agg, S)
        if rs:
            ax.plot([r[0] for r in rs], [r[1] for r in rs], "-o", color=C_V2M, lw=2, ms=8, mfc="white" if S == 1.0 else C_V2M, label=f"{SL(S)}: v2-matched / v1 (round 2)")
        stats[f"cmp_ratio_shipped_S{S}"] = [(int(D), float(a[D]['t']['med'] / b[D]['t']['med'])) for D in Ds]
        stats[f"cmp_ratio_matched_S{S}"] = [(int(r[0]), float(r[1])) for r in rs]
    ax.axhline(1, color="#555555", lw=1.0)
    fmt_axes(ax, sorted({k[2] for k in list(agg) + list(agg1)}), ylabel="t_sweep(v2 variant) / t_sweep(v1)")
    ax.set_ylim(top=ax.get_ylim()[1] * 4)
    ax.set_title("Ratio to v1 of the same campaign")
    ax.legend(loc="upper left", fontsize=8.8, frameon=True)
    note = ["Round 1 (campaign " + ids["cid1"] + ", read-only): tenpy v2 as shipped = definition contraction order (full operator, cost chi^4 d^4 w) and complex128 MPO/MPS; only D ≤ 64 (S = 1/2) and D ≤ 32 (S = 1) were feasible. "
            "Round 2 (campaign " + ids["cid"] + "): tenpy v2-matched = explicit v1 contraction order + float64 MPO. Same pin, envs, machine protocol, parameters. "
            "The two campaigns ran on different days; v1 appears in both (hollow = round 1) as a drift check. Round-1 numbers are the n = 3 (S = 1/2: n = 4 with the rerun pair) medians of its F-1 table.",
            "The ratio panel divides each v2 variant by the v1 median of its own campaign, so machine drift between the days cancels to first order. Round 1's ratios also contain the CPU-clock difference of the complex kernels."]
    fig.suptitle("tenpy v2 as shipped (round 1) vs tenpy v2-matched (round 2) vs tenpy v1", fontsize=14, y=0.985)
    ff = stamp(fig, "Fig 6: comparison shipped vs matched vs v1", set_id, ids, note)
    fig.tight_layout(rect=(0, ff, 1, 0.93))
    save(fig, outdir, set_id, "fig6_v2_shipped_vs_matched_vs_v1", made)


# ---------------------------------------------------------------- main
def git(*a, cwd):
    try:
        return subprocess.check_output(["git", *a], cwd=cwd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign-dir", required=True)
    ap.add_argument("--date", required=True, help="UTC date YYYYMMDD of the plot set")
    ap.add_argument("--round1-dir", default=None, help="round-1 campaign dir (read-only): enables fig 6")
    ap.add_argument("--out-dir", default=None, help=f"default {DEFAULT_OUT}")
    ap.add_argument("--fit-dmin", type=int, default=128, help="smallest D of the power-law fit in fig 3")
    ap.add_argument("--no-index", action="store_true", help="do not add a row to <out-dir>/../INDEX.md")
    a = ap.parse_args()
    set_id = f"PLOT-B2r2M-{a.date}-1"
    cdir = os.path.abspath(a.campaign_dir)
    cid = os.path.basename(cdir)
    outdir = a.out_dir or DEFAULT_OUT
    for pre in (() if os.environ.get("BENCH_ALLOW_HOME") == "1" else (os.path.realpath(os.path.expanduser("~")),)):
        if os.path.realpath(outdir).startswith(pre):
            raise SystemExit("refusing to write plots under home")
    os.makedirs(outdir, exist_ok=True)
    hs = json.load(open(os.path.join(cdir, "harness_state.json")))
    pts, used, excluded, contr, ident = collect(cdir, ("v1", "v2m"), adapt_required=["F1:explicit_order_v1", "F2:float64_mpo"])
    agg = aggregate(pts)
    ids = {"cid": cid, "harness": hs["git"]["head"], "pin": ident["pin"], "tier": ident["tier"]}
    stats, made = {}, []
    agg1, used1 = None, []
    if a.round1_dir:
        c1 = os.path.abspath(a.round1_dir)
        pts1, used1, _, _, _ = collect(c1, ("v1", "v2"))
        agg1 = aggregate(pts1)
        ids["cid1"] = os.path.basename(c1)
    fig1(agg, outdir, set_id, ids, made, stats)
    fig2(agg, outdir, set_id, ids, made, stats)
    fig3(agg, contr, outdir, set_id, ids, made, stats, a.fit_dmin)
    fig4(agg, outdir, set_id, ids, made, stats)
    fig5(agg, pts, outdir, set_id, ids, made, stats)
    if agg1:
        fig6(agg, agg1, outdir, set_id, ids, made, stats)

    csvp = os.path.join(outdir, f"{set_id}_plotted_points.csv")
    with open(csvp, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["dataset", "campaign", "code", "S", "L", "D", "n", "n_rerun", "t_sweep_med_s", "t_sweep_min_s", "t_sweep_max_s", "matvec_central_med_s",
                    "update_central_med_s", "peak_rss_gib_med", "flags", "n_runs_flagged", "run_ids"])
        for tag, ag, cc in (("round2", agg, cid), ("round1_readonly", agg1 or {}, ids.get("cid1", ""))):
            for key in sorted(ag):
                v = ag[key]
                w.writerow([tag, cc, v["code"], v["S"], 40, v["D"], v["n"], v["n_rerun"], f"{v['t']['med']:.9g}", f"{v['t']['lo']:.9g}", f"{v['t']['hi']:.9g}",
                            f"{v['mv']['med']:.9g}" if v["mv"] else "", f"{v['upd']['med']:.9g}" if v["upd"] else "", f"{v['mem']['med']:.5g}",
                            " ".join(v["flags"]), v["n_flag"], " ".join(v["run_ids"])])
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    script_rel = os.path.relpath(os.path.abspath(__file__), root)
    commit = git("log", "-1", "--format=%H", "--", script_rel, cwd=root) or "(not committed yet)"
    branch = git("rev-parse", "--abbrev-ref", "HEAD", cwd=root) or "-"
    desc = {
        "fig1_sweep_time_vs_D": "Wall time per plateau sweep vs D (log-log), v1 vs v2-matched, S = 1/2 and S = 1, median + min–max over processes, individual processes, noisy-flag rings, ×ratio labels.",
        "fig2_ratio_v2m_over_v1": "Ratio t(v2m)/t(v1) vs D with band; right panel ratio of the central-bond matvec and update times.",
        "fig3_scaling_with_D": "Log-log time vs D with fitted exponents, D³/D² guide lines, local slopes and the recorded contraction cost (no chi^4 in either code).",
        "fig4_peak_memory_vs_D": "Peak RSS (VmHWM) vs D, v1 and v2-matched.",
        "fig5_central_bond_and_chi_check": "Central-bond update and matvec time vs D; achieved bond-dimension profiles v1 vs v2-matched and the max-chi = D check.",
        "fig6_v2_shipped_vs_matched_vs_v1": "COMPARISON: v2 as shipped (round 1, read-only) vs v2-matched (round 2) vs v1 (both rounds): sweep time at the common D and the ratio to v1 of the same campaign.",
    }
    out = [f"# {set_id}: plots of B2 round 2 (B2.r2M: tenpy v1 vs tenpy v2-matched)", "",
           "tenpy v1 (conserve = None) vs tenpy v2 **matched** (`v2_adaptations`: " + ADAPT + "), open Heisenberg chain L = 40, S = 1/2 and S = 1, two-site DMRG, k = 3 Lanczos, "
           "1 thread, no symmetry, full ladder D = 16 … 1024 (S = 1/2) / 512 (S = 1) for both codes.", "",
           "| field | value |", "|---|---|", f"| plot set id | `{set_id}` |", f"| campaign id | `{cid}` |",
           f"| plan id | `{PLAN}` (`B2.v2` + `EXEC_PLAN_round1_optionA` + `EXEC_PLAN_round2_v2matched`) |",
           f"| harness SHA | `{ids['harness'][:7]}` (`{ids['harness']}`) |", f"| pin | `{ids['pin']}` |", f"| tier | `{ids['tier']}` |", f"| v2_adaptations | `{ADAPT}` |"]
    if a.round1_dir:
        out.append(f"| round-1 data (fig 6, read-only) | `{ids['cid1']}` (v2 as shipped, `v2_adaptations none`) |")
    out += [f"| plotting script | `{script_rel}` (sha256 `{sha256(os.path.abspath(__file__))}`) |",
            f"| script commit | `{commit}` (branch `{branch}`; the commit that last changed the script) |",
            f"| generated (UTC) | {now}, python {sys.version.split()[0]}, numpy {np.__version__}, matplotlib {matplotlib.__version__} |",
            "", "Every figure carries the identification footer (set id, figure id, campaign, plan, harness SHA, pin, tier, v2_adaptations); file names start with the set id. "
            "Figures are written as PNG (200 dpi) and SVG.", "", "## Figures", "", "| figure (PNG) | SVG | what it shows | sha256 PNG | sha256 SVG |", "|---|---|---|---|---|"]
    for name, png, svg in made:
        out.append(f"| `{os.path.basename(png)}` | `{os.path.basename(svg)}` | {desc[name]} | `{sha256(png)}` | `{sha256(svg)}` |")
    out += ["", f"Plotted numbers: `{os.path.basename(csvp)}` (sha256 `{sha256(csvp)}`): per point median/min/max, n, n_rerun, flags and run ids (round 2, and the round-1 points used in fig 6).", "",
            "## Data sources (read-only), sha256", "",
            "Filter as in `analysis/b2_report.py`: arm `common`, status ok/timeout, complete plateau levels; interrupted, failed and invalid runs never enter; every v2m run was checked for "
            "`v2_adaptations == [F1, F2]` and G0 pass. Reruns (round 99) count as additional processes (`n_rerun`).", "", f"Campaign directory: `{cdir}`", "",
            "| source file (relative to the campaign dir) | sha256 |", "|---|---|"]
    for f in used:
        out.append(f"| `{os.path.relpath(f, cdir)}` | `{sha256(f)}` |")
    if a.round1_dir:
        out += ["", f"Round-1 campaign directory (read-only): `{os.path.abspath(a.round1_dir)}`", "", "| source file | sha256 |", "|---|---|"]
        for f in used1:
            out.append(f"| `{os.path.relpath(f, os.path.abspath(a.round1_dir))}` | `{sha256(f)}` |")
    out += ["", "Excluded levels/runs: " + ("none" if not excluded else "; ".join(f"{r}: {w}" for r, w in excluded)) + ".", "", "## How to regenerate", "", "```sh",
            "export MPLCONFIGDIR=${BENCH_ROOT}/tmp/mplconfig TMPDIR=${BENCH_ROOT}/tmp   # nothing in $HOME",
            f"cd <repo root>   # branch {branch}", f"nice -n 19 python3 -I -B {script_rel} \\", f"    --campaign-dir {cdir} \\"]
    if a.round1_dir:
        out.append(f"    --round1-dir {os.path.abspath(a.round1_dir)} \\")
    out += [f"    --date {a.date}", "```", "",
            "## Caveats stated in the figures", "",
            "- v2-matched is v2 with two harness adaptations (explicit v1 contraction order, float64 MPO); it measures the tensor layer at equal work, not what v2 costs as shipped (see fig 6 and round 1).",
            "- The fitted exponents of fig 3 rest on the stated D range (`--fit-dmin`).",
            "- Fig 6 combines two campaigns from different days; the ratio panel divides by the v1 of the same campaign.", ""]
    with open(os.path.join(outdir, "README.md"), "w") as f:
        f.write("\n".join(out))
    if not a.no_index:
        idx = os.path.join(os.path.dirname(os.path.normpath(outdir)), "INDEX.md")
        row = (f"| `{os.path.basename(os.path.normpath(outdir))}/` | tenpy v1 vs tenpy v2-matched (F1 explicit order + F2 float64 MPO), DMRG on Heisenberg chains S=1/2 and S=1, "
               f"L=40, full ladder; fig 6 compares with v2 as shipped (round 1) | {set_id} | {cid} |")
        lines = open(idx).read().splitlines() if os.path.exists(idx) else ["# Benchmark plots (index)", "", "| Folder | What | Plot set id | Campaign id |", "|---|---|---|---|"]
        lines = [ln for ln in lines if f"| {set_id} |" not in ln]
        at = max(i for i, ln in enumerate(lines) if ln.startswith("|")) + 1
        lines.insert(at, row)
        with open(idx, "w") as f:
            f.write("\n".join(lines) + "\n")
    print(json.dumps(stats, indent=1, default=str), file=sys.stderr)
    print(outdir)
    for name, png, svg in made:
        print(png)


if __name__ == "__main__":
    main()
