#!/usr/bin/env python3
"""b2r3_plots.py: figures of B2 round 3 (B2.r3Mirror: tenpy v1 vs v2-matched `v2m` vs v2-matched + mirror contraction order `v2mm`),
with a read-only comparison with the round-2 medians.

Plot set  PLOT-B2r3Mirror-<UTC date>-1   (every figure carries the identification footer, every file name starts with the set id)

  python3 -I -B analysis/plots/b2r3_plots.py \
      --campaign-dir ${BENCH_WORK}/b2r3/results/dev/C-<UTC>-b2r3Mirror-all --date YYYYMMDD \
      [--round2-dir <b2r2 campaign dir>] \
      [--out-dir ${BENCH_PLOTS}/round3_mirror_order] [--no-index]

Figures: fig1 sweep time vs D for v1 / v2m / v2mm (S = 1/2 and S = 1) with ratio labels | fig2 sweep-time ratios v2m/v1, v2mm/v1 (round-2 v2m/v1
medians as reference) and v2mm/v2m | fig3 central-bond matvec-probe and update ratios (v2m/v1, v2mm/v1, round-2 v2m/v1; the profiling microbenchmark
values of the profiling microbenchmark (not published) as stars) | fig4 reproducibility: this campaign / round 2 for v1 and v2m, and v2mm / round-2 v2m.
Reads (read-only): <campaign>/R-B2-*/result.json (arm common, status ok/timeout, complete plateau levels; levels of a failed G2 / EQ gate are excluded,
as in analysis/b2_report.py; v2m runs must carry v2_adaptations [F1, F2], v2mm runs [F1, F2, M1] and pass G0), <campaign>/gates/*.json,
<campaign>/harness_state.json; with --round2-dir the round-2 campaign in the same way. Writes into <out-dir> (default
${BENCH_PLOTS}/round3_mirror_order/): figures (.png 200 dpi + .svg), plotted_points.csv, README.md (manifest with sha256 of
every source file and figure, gates, matvec equivalence, predictions vs measured) and (default) one row in <out-dir>/../INDEX.md.
Needs only python3 + numpy + matplotlib. Set MPLCONFIGDIR and TMPDIR outside the home directory; run it with nice -n 19.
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
from matplotlib.ticker import ScalarFormatter, NullLocator, LogLocator   # noqa: E402

SCRIPT = os.path.basename(__file__)
PLAN = "B2.r3Mirror"
AD_V2M = ["F1:explicit_order_v1", "F2:float64_mpo"]
AD_V2MM = AD_V2M + ["M1:mirror_order"]
DEFAULT_OUT = os.path.join(os.environ.get("BENCH_PLOTS", "benchmark_plots"), "round3_mirror_order")   # BENCH_PLOTS: plot output root (outside the repository; plots are not published)
DEFAULT_R2 = None      # round-2 campaign dir (--round2-dir); omitted if unset
COL = {"v1": "#0072B2", "v2m": "#D55E00", "v2mm": "#009E73"}          # Okabe-Ito: v1, v2m, v2mm
NAME = {"v1": "tenpy v1", "v2m": "v2-matched (v2m, v1 order)", "v2mm": "v2-matched + mirror order (v2mm)"}
MK = {0.5: "o", 1.0: "s"}
# profiling microbenchmark the profiling microbenchmark (not published): matvec ratio to v1 (random right-canonical L = 40 state, central bond); (S, D): (v2m, v2mm = mirror order)
PROFILE = {}      # optional {(S, D): (v2m/v1 matvec, mirror/v1 matvec)} from a profiling microbenchmark, drawn as stars; none are published
PRED_SWEEP = {}   # optional {(S, D): predicted sweep ratio with the mirror order} (stated before measuring); none are published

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


def SL(S):
    return "S = 1/2" if S == 0.5 else "S = 1"


# ---------------------------------------------------------------- data (same filter as analysis/b2_report.py)
def gate_invalid(cdir):
    """{(run_id, D)} of levels that failed a G2 / EQ gate (invalid in the analysis); the gate files name both runs under inputs.v1 / inputs.v2."""
    bad = set()
    for f in glob.glob(os.path.join(cdir, "gates", "g2-*.json")) + glob.glob(os.path.join(cdir, "gates", "eq-*.json")):
        g = json.load(open(f))
        runs = [os.path.basename(os.path.normpath(g.get("inputs", {}).get(k) or "")) for k in ("v1", "v2")]
        for msg in g.get("failures", []):
            m = re.match(r"D=(\d+):", msg)
            if m:
                bad |= {(rid, int(m.group(1))) for rid in runs}
    return bad


def collect(cdir, codes, check_adapt=True):
    pts, used, excluded, ident, g0 = {}, [], [], {}, []
    bad = gate_invalid(cdir)
    for f in sorted(glob.glob(os.path.join(cdir, "R-B2-*", "result.json"))):
        r = json.load(open(f))
        idt = r["identity"]
        if idt["arm"] != "common" or idt["code"] not in codes:
            continue
        if idt["status"] not in ("ok", "timeout"):
            excluded.append((idt["run_id"], "status " + idt["status"]))
            continue
        if check_adapt and idt["code"] in ("v2m", "v2mm"):
            want = AD_V2MM if idt["code"] == "v2mm" else AD_V2M
            ad = r.get("v2_adaptations") or r["code"].get("v2_adaptations")
            if ad != want:
                raise SystemExit(f"{idt['run_id']}: v2_adaptations {ad} != {want}")
            if not r["gates"]["G0"]["pass"]:
                raise SystemExit(f"{idt['run_id']}: G0 not passed")
        used.append(f)
        ident.update({"pin": idt["pin"], "tier": idt["tier"], "harness": r["harness"]["git"]["head"]})
        eqs = [lv["components"]["matvec_equiv_vs_v2m"]["rel_diff"] for lv in r["levels"]
               if lv.get("components", {}).get("matvec_equiv_vs_v2m", None)]
        g0.append({"run_id": idt["run_id"], "code": idt["code"], "S": idt["S"], "round": idt["round"], "status": idt["status"], "G0": r["gates"]["G0"]["pass"],
                   "adaptations": r.get("v2_adaptations"), "order_arg": (r["code"] or {}).get("order_arg"),
                   "cost": (r["gates"]["G0"]["recorded"].get("contraction") or {}).get("cost"),
                   "max_equiv_rel": max(eqs) if eqs else None, "n_levels_equiv": len(eqs)})
        for lv in r["levels"]:
            if not lv.get("complete"):
                continue
            if not lv.get("plateau"):
                excluded.append((idt["run_id"], f"D={lv['D']} not plateau"))
                continue
            if (idt["run_id"], int(lv["D"])) in bad:
                excluded.append((idt["run_id"], f"D={lv['D']} failed G2/EQ"))
                continue
            comp = lv.get("components", {})
            mv, i0 = comp.get("t_matvec_ns") or [], comp.get("i0")
            cen = [s["t_update_s"][k] for s in lv["sweeps"] if s["measured"] for k, i in enumerate(s["i0"]) if i == i0]
            pts.setdefault((idt["code"], float(idt["S"]), int(lv["D"])), []).append({
                "run_id": idt["run_id"], "t": median(lv["t_meas_s"]), "matvec_s": median(mv) / 1e9 if mv else None, "upd_center_s": median(cen),
                "flags": idt["flags"], "round": idt["round"], "hwm_gb": max(s["hwm_kb"] for s in lv["sweeps"]) / 1048576.0})
    return pts, used, excluded, ident, g0


def aggregate(pts):
    out = {}
    for key, ps in pts.items():
        code, S, D = key

        def stat(name):
            v = [p[name] for p in ps if p[name] is not None]
            return {"med": median(v), "lo": min(v), "hi": max(v), "vals": v} if v else None
        out[key] = {"code": code, "S": S, "D": D, "n": len(ps), "n_rerun": sum(1 for p in ps if p["round"] >= 90), "t": stat("t"), "mv": stat("matvec_s"),
                    "upd": stat("upd_center_s"), "mem": stat("hwm_gb"), "flags": sorted({f for p in ps for f in p["flags"]}),
                    "n_flag": sum(any(f in ("noisy:swap_activity", "noisy:throttle") for f in p["flags"]) for p in ps),
                    "run_ids": [p["run_id"] for p in ps]}
        out[key]["spread"] = (out[key]["t"]["hi"] - out[key]["t"]["lo"]) / out[key]["t"]["med"]
    return out


def series(agg, code, S):
    return sorted([v for k, v in agg.items() if k[0] == code and k[1] == S], key=lambda v: v["D"])


def ratio(agg_n, code_n, agg_d, code_d, S, field="t"):
    """[(D, ratio of medians, lo, hi, numerator point)] over the common D of numerator (agg_n, code_n) and denominator (agg_d, code_d)."""
    a = {s["D"]: s for s in series(agg_n, code_n, S) if s[field]}
    b = {s["D"]: s for s in series(agg_d, code_d, S) if s[field]}
    return [(D, a[D][field]["med"] / b[D][field]["med"], a[D][field]["lo"] / b[D][field]["hi"], a[D][field]["hi"] / b[D][field]["lo"], a[D])
            for D in sorted(set(a) & set(b))]


# ---------------------------------------------------------------- drawing helpers
def fmt_axes(ax, Ds, ylabel=None, log=True):
    ax.set_xscale("log", base=2)
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=20))
    ax.set_xticks(Ds)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(True, which="major", color="#bbbbbb", lw=0.7, alpha=0.7)
    ax.set_xlabel("bond dimension D")
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.margins(x=0.06)


def draw_series(ax, sr, field, color, marker, label, ls="-", ms=8, dots=True):
    sr = [s for s in sr if s[field]]
    if not sr:
        return
    D = np.array([s["D"] for s in sr], float)
    med = np.array([s[field]["med"] for s in sr])
    lo = np.array([s[field]["lo"] for s in sr])
    hi = np.array([s[field]["hi"] for s in sr])
    ax.errorbar(D, med, yerr=[med - lo, hi - med], fmt="none", ecolor=color, elinewidth=1.4, capsize=4, capthick=1.4, zorder=3)
    ax.plot(D, med, ls=ls, color=color, lw=1.8, zorder=3)
    if dots:
        for s in sr:
            v = s[field]["vals"]
            if len(v) > 1:
                jit = 1 + 0.025 * (np.arange(len(v)) - (len(v) - 1) / 2)
                ax.plot(s["D"] * jit, v, ls="none", marker=".", ms=4.5, color=color, alpha=0.65, zorder=3.1)
    ax.plot(D, med, ls="none", marker=marker, ms=ms, mfc=color, mec=color, mew=1.8, zorder=3.2, label=label)


def draw_ratio(ax, rs, color, marker, label, ls="-", hollow=False, annotate=True, dy=8):
    if not rs:
        return
    D = np.array([r[0] for r in rs], float)
    r, lo, hi = (np.array([x[i] for x in rs]) for i in (1, 2, 3))
    if lo is not None and not hollow:
        ax.errorbar(D, r, yerr=[r - lo, hi - r], fmt="none", ecolor=color, elinewidth=1.4, capsize=4, capthick=1.4, zorder=3)
    ax.plot(D, r, ls=ls, color=color, lw=1.8 if not hollow else 1.0, zorder=3)
    ax.plot(D, r, ls="none", marker=marker, ms=8 if not hollow else 9, mfc="white" if hollow else color, mec=color, mew=1.8, zorder=3.2, label=label)
    if annotate:
        for d, rr in zip(D, r):
            if d >= 128:
                ax.annotate(f"{rr:.2f}", (d, rr), xytext=(5, dy), textcoords="offset points", fontsize=9, color=color, fontweight="bold")


def stamp(fig, figid, set_id, ids, notes):
    """identification footer: set id, figure id, campaign(s), plan, harness SHA, pin, tier, adaptations."""
    figw, figh = fig.get_size_inches()
    cpl = int(figw * 72 / (8.0 * 0.60)) - 2
    id_line = (f"{set_id} | {figid} | campaign {ids['cid']} | plan {PLAN} | harness SHA {ids['harness'][:7]} | pin {ids['pin']} | tier {ids['tier']} | "
               f"v2m {AD_V2M} | v2mm {AD_V2MM}" + (f" | round-2 data: {ids['cid2']} (read-only)" if ids.get("cid2") else ""))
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


CAPTION = ("v2m = tenpy v2 with v1's contraction order theta.Lp, .W0, .W1, .Rp and a float64 MPO (round-2 arm). v2mm = v2m with the mirror order "
           "theta.Rp, .W1, .W0, .Lp (same diagram, same cost chi^2 d^3 w^2 + chi^3 d^2 w^1, same result to round-off; G0 enforced, matvec equivalence checked at every level). "
           "Equal work in all arms (G2/EQ: identical chi profiles). Single thread on CPU 3, no symmetry, L = 40, k = 3 Lanczos. Clock throttling is recorded per run (sampler) and not corrected.")


# ---------------------------------------------------------------- figures
def fig1(agg, agg2, outdir, set_id, ids, made):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.0), sharey=True)
    for ax, S in zip(axes, (0.5, 1.0)):
        Ds = sorted({s["D"] for c in COL for s in series(agg, c, S)})
        for c in ("v1", "v2m", "v2mm"):
            draw_series(ax, series(agg, c, S), "t", COL[c], "o", f"{NAME[c]} (n = {max([x['n'] for x in series(agg, c, S)] or [0])})", ls="-" if c != "v2mm" else "--")
        fmt_axes(ax, Ds or [16], ylabel="wall time per plateau sweep  (s)" if S == 0.5 else None)
        ax.set_title(f"{SL(S)},  L = 40 open Heisenberg chain")
        ylo, yhi = ax.get_ylim()
        ax.set_ylim(ylo / 1.4, yhi * 1.9)
        for c, dy in (("v2m", -15), ("v2mm", 9)):
            for r in ratio(agg, c, agg, "v1", S):
                if r[0] >= 128:
                    ax.annotate(f"×{r[1]:.2f}", (r[0], r[4]["t"]["med"]), xytext=(8, dy), textcoords="offset points", fontsize=9.5, color=COL[c], fontweight="bold")
        if S == 0.5:
            h, l = ax.get_legend_handles_labels()
            fig.legend(h, l, loc="upper center", ncol=3, fontsize=9.3, bbox_to_anchor=(0.5, 0.955), frameon=True)
    sp = max(a["spread"] for a in agg.values())
    note = ["Marker = median over processes of the per-process median of 3 measured plateau sweeps; bars = min–max over the n processes of the interleaved rounds (reruns included, "
            f"listed in the README); small dots = individual processes; largest spread between processes {100 * sp:.1f} %. Labels ×N = arm / v1 time at the same D (D >= 128).", CAPTION]
    fig.suptitle("Time per plateau sweep vs bond dimension: tenpy v1, v2-matched, v2-matched + mirror order", fontsize=14, y=0.985)
    ff = stamp(fig, "Fig 1: sweep time vs D", set_id, ids, note)
    fig.tight_layout(rect=(0, ff, 1, 0.88))
    save(fig, outdir, set_id, "fig1_sweep_time_vs_D", made)


def fig2(agg, agg2, outdir, set_id, ids, made, stats):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    allD = set()
    for S in (0.5, 1.0):
        for c, ls, dy in (("v2m", "-", -15), ("v2mm", "--", 9)):
            rs = ratio(agg, c, agg, "v1", S)
            draw_ratio(axes[0], rs, COL[c], MK[S], f"{c}/v1, {SL(S)}", ls=ls, dy=dy)
            allD |= {r[0] for r in rs}
            stats[f"ratio_{c}_over_v1_S{S}"] = [(int(r[0]), float(r[1]), float(r[2]), float(r[3])) for r in rs]
        if agg2:
            draw_ratio(axes[0], ratio(agg2, "v2m", agg2, "v1", S), "#666666", "D", f"round 2: v2m/v1, {SL(S)}", ls=":", hollow=True, annotate=False)
        rs = ratio(agg, "v2mm", agg, "v2m", S)
        draw_ratio(axes[1], rs, COL["v2mm"], MK[S], f"v2mm/v2m, {SL(S)}", ls="--" if S == 0.5 else "-", dy=9 if S == 0.5 else -15)
        stats[f"ratio_v2mm_over_v2m_S{S}"] = [(int(r[0]), float(r[1]), float(r[2]), float(r[3])) for r in rs]
    for ax, ttl, yl in ((axes[0], "Sweep-time ratio to tenpy v1 (L = 40)", "t_sweep(arm) / t_sweep(v1)"),
                        (axes[1], "Gain of the mirror order: v2mm / v2m", "t_sweep(v2mm) / t_sweep(v2m)")):
        ax.axhline(1, color="#555555", lw=1.0)
        fmt_axes(ax, sorted(allD) or [16], ylabel=yl, log=False)
        ax.set_title(ttl)
        ax.legend(loc="best", frameon=True, framealpha=0.95, fontsize=8.8)
    axes[0].set_xticks(sorted(allD | {k[2] for k in (agg2 or {})}))
    note = ["Left: this campaign (filled; bars = min–max over processes) and the round-2 medians of v2m/v1 (grey hollow diamonds, read-only, same machine and protocol, other day). "
            "Right: same-block ratio of the two matched arms. A value below 1 on the right = the mirror order is faster.",
            "Question: how much of the large-D difference between v2m and v1 does the mirror contraction order remove? " + CAPTION]
    fig.suptitle("Effect of the mirror contraction order on the large-D time ratio to tenpy v1", fontsize=14, y=0.985)
    ff = stamp(fig, "Fig 2: sweep-time ratios", set_id, ids, note)
    fig.tight_layout(rect=(0, ff, 1, 0.94))
    save(fig, outdir, set_id, "fig2_ratios_sweep_time", made)


def fig3(agg, agg2, outdir, set_id, ids, made, stats):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    allD = set()
    for ax, field, ttl in ((axes[0], "mv", "One matvec at the central bond (untimed probe, 5 reps)"), (axes[1], "upd", "Central-bond DMRG update (inside the sweeps)")):
        for S in (0.5, 1.0):
            for c, ls, dy in (("v2m", "-", -15), ("v2mm", "--", 9)):
                rs = ratio(agg, c, agg, "v1", S, field)
                draw_ratio(ax, rs, COL[c], MK[S], f"{c}/v1, {SL(S)}", ls=ls, dy=dy)
                allD |= {r[0] for r in rs}
                stats[f"{field}_ratio_{c}_over_v1_S{S}"] = [(int(r[0]), float(r[1]), float(r[2]), float(r[3])) for r in rs]
            if agg2:
                draw_ratio(ax, ratio(agg2, "v2m", agg2, "v1", S, field), "#666666", "D", f"round 2: v2m/v1, {SL(S)}", ls=":", hollow=True, annotate=False)
        ax.axhline(1, color="#555555", lw=1.0)
        fmt_axes(ax, sorted(allD) or [16], ylabel="time(arm) / time(v1)", log=False)
        ax.set_title(ttl, fontsize=11.5)
    for (S, D), (r_v2m, r_mir) in PROFILE.items():
        if D in allD:
            axes[0].plot([D], [r_mir], ls="none", marker="*", ms=15, mfc="#F0E442", mec="#222222", mew=0.9, zorder=5,
                         label=f"profiling microbenchmark, mirror order, {SL(S)} D = {D} ({r_mir:.2f}; v2m {r_v2m:.2f})")
    for ax in axes:
        ax.set_xticks(sorted(allD | {k[2] for k in (agg2 or {})}))
    axes[0].legend(loc="best", frameon=True, framealpha=0.95, fontsize=8.5)
    note = ["Left: median over processes of the 5-rep matvec probe at the end of each level (central bond i0 = L/2 - 1, same theta for all arms' own state); right: median "
            "update time of the central bond inside the measured sweeps (matvec + Lanczos vector operations + SVD + environment). The Lanczos part (out-of-place axpy, "
            "the profiling microbenchmark (not published)) is not changed by the order. Grey hollow diamonds = round 2 (v2m/v1).", CAPTION]
    fig.suptitle("Where the time goes: matvec probe and central update, ratios to tenpy v1", fontsize=14, y=0.985)
    ff = stamp(fig, "Fig 3: matvec probe and central update ratios", set_id, ids, note)
    fig.tight_layout(rect=(0, ff, 1, 0.94))
    save(fig, outdir, set_id, "fig3_matvec_and_update_ratios", made)


def fig4(agg, agg2, outdir, set_id, ids, made, stats):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
    for ax, S in zip(axes, (0.5, 1.0)):
        Ds = set()
        for c, d2, ls in (("v1", "v1", "-"), ("v2m", "v2m", "-"), ("v2mm", "v2m", "--")):
            rs = ratio(agg, c, agg2, d2, S) if agg2 else []
            draw_ratio(ax, rs, COL[c], "o", f"{c} (round 3) / {d2} (round 2)", ls=ls, annotate=False)
            Ds |= {r[0] for r in rs}
            stats[f"repro_{c}_over_{d2}_round2_S{S}"] = [(int(r[0]), float(r[1]), float(r[2]), float(r[3])) for r in rs]
        ax.axhline(1, color="#555555", lw=1.0)
        fmt_axes(ax, sorted(Ds) or [16], ylabel="t_sweep(round 3) / t_sweep(round 2)" if S == 0.5 else None, log=False)
        ax.set_title(f"{SL(S)}: this campaign vs round-2 medians")
        ax.legend(loc="best", frameon=True, framealpha=0.95, fontsize=9)
    note = ["Reproducibility on the same machine, other day: a point is the median sweep time of this campaign divided by the median of round 2 for the same code (v1, v2m); "
            "v2mm is divided by the round-2 v2m. Values far from 1 for v1 or v2m would mean that the machine state or the code differs from round 2. " + CAPTION]
    fig.suptitle("Comparison with the round-2 medians (B2.r2M)", fontsize=14, y=0.985)
    ff = stamp(fig, "Fig 4: this campaign vs round 2", set_id, ids, note)
    fig.tight_layout(rect=(0, ff, 1, 0.94))
    save(fig, outdir, set_id, "fig4_vs_round2_medians", made)


def git(*a, cwd):
    try:
        return subprocess.check_output(["git", *a], cwd=cwd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign-dir", required=True)
    ap.add_argument("--date", required=True, help="UTC date YYYYMMDD of the plot set")
    ap.add_argument("--round2-dir", default=DEFAULT_R2, help="round-2 campaign dir (read-only); 'none' disables the comparison")
    ap.add_argument("--out-dir", default=None, help=f"default {DEFAULT_OUT}")
    ap.add_argument("--no-index", action="store_true", help="do not add a row to <out-dir>/../INDEX.md")
    a = ap.parse_args()
    set_id = f"PLOT-B2r3Mirror-{a.date}-1"
    cdir = os.path.abspath(a.campaign_dir)
    cid = os.path.basename(cdir)
    outdir = a.out_dir or DEFAULT_OUT
    for pre in (() if os.environ.get("BENCH_ALLOW_HOME") == "1" else (os.path.realpath(os.path.expanduser("~")),)):
        if os.path.realpath(outdir).startswith(pre):
            raise SystemExit("refusing to write plots under home")
    os.makedirs(outdir, exist_ok=True)
    hs = json.load(open(os.path.join(cdir, "harness_state.json")))
    pts, used, excluded, ident, g0 = collect(cdir, ("v1", "v2m", "v2mm"))
    agg = aggregate(pts)
    ids = {"cid": cid, "harness": hs["git"]["head"], "pin": ident["pin"], "tier": ident["tier"]}
    agg2, used2, c2 = None, [], None
    if a.round2_dir and a.round2_dir != "none" and os.path.isdir(a.round2_dir):
        c2 = os.path.abspath(a.round2_dir)
        pts2, used2, _, _, _ = collect(c2, ("v1", "v2m"))
        agg2 = aggregate(pts2)
        ids["cid2"] = os.path.basename(c2)
    stats, made = {}, []
    fig1(agg, agg2, outdir, set_id, ids, made)
    fig2(agg, agg2, outdir, set_id, ids, made, stats)
    fig3(agg, agg2, outdir, set_id, ids, made, stats)
    fig4(agg, agg2, outdir, set_id, ids, made, stats) if agg2 else None

    csvp = os.path.join(outdir, f"{set_id}_plotted_points.csv")
    with open(csvp, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["dataset", "campaign", "code", "S", "L", "D", "n", "n_rerun", "t_sweep_med_s", "t_sweep_min_s", "t_sweep_max_s", "matvec_central_med_s",
                    "update_central_med_s", "peak_rss_gib_med", "flags", "n_runs_flagged", "run_ids"])
        for tag, ag, cc in (("round3", agg, cid), ("round2_readonly", agg2 or {}, ids.get("cid2", ""))):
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
        "fig1_sweep_time_vs_D": "Wall time per plateau sweep vs D (log-log) for v1, v2m, v2mm; S = 1/2 and S = 1; median + min–max over processes; ×ratio-to-v1 labels.",
        "fig2_ratios_sweep_time": "Sweep-time ratios v2m/v1 and v2mm/v1 (with round-2 v2m/v1 medians) and the same-block ratio v2mm/v2m.",
        "fig3_matvec_and_update_ratios": "Ratios to v1 of the central-bond matvec probe and of the central update, v2m and v2mm, with round-2 v2m and the profiling microbenchmark values.",
        "fig4_vs_round2_medians": "Reproducibility: round-3 medians divided by round-2 medians (v1, v2m; v2mm vs round-2 v2m).",
    }
    out = [f"# {set_id}: plots of B2 round 3 (B2.r3Mirror: tenpy v1 vs v2-matched vs v2-matched + mirror order)", "",
           "tenpy v1 (conserve = None) vs tenpy v2 matched (`v2m`: `" + str(AD_V2M) + "`) vs `v2mm` (`" + str(AD_V2MM) + "`, mirror contraction order `theta @ Rp, theta @ W1, theta @ W0, theta @ Lp`), "
           "open Heisenberg chain L = 40, S = 1/2 and S = 1, two-site DMRG, k = 3 Lanczos, 1 thread, no symmetry, ladder D = 16 … 512; round 3 = 3 interleaved rounds of the three arms.", "",
           "| field | value |", "|---|---|", f"| plot set id | `{set_id}` |", f"| campaign id | `{cid}` |",
           f"| plan id | `{PLAN}` (`B2.v2` + `EXEC_PLAN_round1_optionA` + `EXEC_PLAN_round2_v2matched` + `EXEC_PLAN_round3_mirror`) |",
           f"| harness SHA | `{ids['harness'][:7]}` (`{ids['harness']}`) |", f"| pin | `{ids['pin']}` |", f"| tier | `{ids['tier']}` |",
           f"| v2_adaptations | v2m `{AD_V2M}`; v2mm `{AD_V2MM}` |"]
    if c2:
        out.append(f"| round-2 data (read-only comparison) | `{ids['cid2']}` (v1, v2m) |")
    out += [f"| plotting script | `{script_rel}` (sha256 `{sha256(os.path.abspath(__file__))}`) |",
            f"| script commit | `{commit}` (branch `{branch}`; the commit that last changed the script) |",
            f"| generated (UTC) | {now}, python {sys.version.split()[0]}, numpy {np.__version__}, matplotlib {matplotlib.__version__} |",
            "", "Every figure carries the identification footer (set id, figure id, campaign, plan, harness SHA, pin, tier, adaptation lists); file names start with the set id. "
            "Figures are written as PNG (200 dpi) and SVG.", "", "## Figures", "", "| figure (PNG) | SVG | what it shows | sha256 PNG | sha256 SVG |", "|---|---|---|---|---|"]
    for name, png, svg in made:
        out.append(f"| `{os.path.basename(png)}` | `{os.path.basename(svg)}` | {desc[name]} | `{sha256(png)}` | `{sha256(svg)}` |")
    out += ["", f"Plotted numbers: `{os.path.basename(csvp)}` (sha256 `{sha256(csvp)}`): per point median/min/max, n, n_rerun, flags and run ids (round 3, and the round-2 points used).", "",
            "## Key numbers (median sweep-time ratios at the largest D; band = min/max over processes)", "",
            "| S | D | v2m/v1 | v2mm/v1 | v2mm/v2m | round-2 v2m/v1 | profiling estimate v2mm/v1 |", "|---|---|---|---|---|---|---|"]
    for S in (0.5, 1.0):
        for D in sorted({k[2] for k in agg if k[1] == S and k[0] == "v2mm"})[-2:]:
            def rr(n, d, ag=agg):
                x = [r for r in ratio(ag, n, ag, d, S) if r[0] == D]
                return f"{x[0][1]:.3f} ({x[0][2]:.3f}–{x[0][3]:.3f})" if x else "-"
            r2 = [r for r in ratio(agg2, "v2m", agg2, "v1", S) if r[0] == D] if agg2 else []
            pred = PRED_SWEEP.get((S, D))
            r2s = "%.3f" % r2[0][1] if r2 else "-"
            out.append(f"| {SL(S)} | {D} | {rr('v2m', 'v1')} | {rr('v2mm', 'v1')} | {rr('v2mm', 'v2m')} | {r2s} | {pred if pred else '-'} |")
    out += ["", "## Gates and checks of the runs used", "",
            "| run | code | S | round | status | G0 | adaptations | order argument | max matvec equivalence vs v2m order (rel, levels) |", "|---|---|---|---|---|---|---|---|---|"]
    for g in sorted(g0, key=lambda x: (x["code"], x["S"], x["round"])):
        eqs = "-" if g["max_equiv_rel"] is None else "%.2e (%d)" % (g["max_equiv_rel"], g["n_levels_equiv"])
        out.append(f"| `{g['run_id']}` | {g['code']} | {g['S']} | {g['round']} | {g['status']} | {g['G0']} | {g['adaptations']} | {g['order_arg'] or '-'} | {eqs} |")
    gl = sorted(glob.glob(os.path.join(cdir, "gates", "*.json")))
    out += ["", "| gate file | gate | pass | failures / soft | sha256 |", "|---|---|---|---|---|"]
    for f in gl:
        g = json.load(open(f))
        out.append(f"| `{os.path.basename(f)}` | {g.get('gate')} | {g.get('pass')} | {'; '.join(g.get('failures', [])) or ('soft at D=' + str(g['soft']) if g.get('soft') else '-')} | `{sha256(f)}` |")
    out += ["", "## Data sources (read-only), sha256", "",
            "Filter as in `analysis/b2_report.py`: arm `common`, status ok/timeout, complete plateau levels; levels of a failed G2 / EQ gate are excluded; interrupted, failed and invalid "
            "runs never enter; every v2m/v2mm run was checked for its `v2_adaptations` list and G0 pass. Reruns (round 99) count as additional processes (`n_rerun`).", "",
            f"Campaign directory: `{cdir}`", "", "| source file (relative to the campaign dir) | sha256 |", "|---|---|"]
    for f in used:
        out.append(f"| `{os.path.relpath(f, cdir)}` | `{sha256(f)}` |")
    if c2:
        out += ["", f"Round-2 campaign directory (read-only): `{c2}`", "", "| source file | sha256 |", "|---|---|"]
        for f in used2:
            out.append(f"| `{os.path.relpath(f, c2)}` | `{sha256(f)}` |")
    out += ["", "Excluded levels/runs: " + ("none" if not excluded else "; ".join(f"{r}: {w}" for r, w in excluded)) + ".", "", "## How to regenerate", "", "```sh",
            "export MPLCONFIGDIR=${BENCH_ROOT}/tmp/mplconfig TMPDIR=${BENCH_ROOT}/tmp   # nothing in $HOME",
            f"cd <repo root>   # branch {branch}", f"nice -n 19 python3 -I -B {script_rel} \\", f"    --campaign-dir {cdir} \\"]
    if c2:
        out.append(f"    --round2-dir {c2} \\")
    out += [f"    --date {a.date}", "```", "",
            "## Caveats stated in the figures", "",
            "- v2m and v2mm are v2 with harness adaptations of the contraction order and a float64 MPO: they measure the v2 tensor layer at equal work, not what v2 costs as shipped (round 1).",
            "- The mirror order is a choice taken from a profile (a profiling microbenchmark, not published), not from a search over all orders; what it does not change (Lanczos vector copies, copies inside `planar_contraction`) stays in the ratio.",
            "- The package may throttle at large D; clocks are recorded in the runs, not corrected; ratios are formed from runs of the same round block.",
            "- The round-2 comparison combines two campaigns from different times; its ratios (fig 4) test reproducibility, they are not an A/B measurement.", ""]
    with open(os.path.join(outdir, "README.md"), "w") as f:
        f.write("\n".join(out))
    if not a.no_index:
        idx = os.path.join(os.path.dirname(os.path.normpath(outdir)), "INDEX.md")
        row = (f"| `{os.path.basename(os.path.normpath(outdir))}/` | tenpy v1 vs v2-matched (v1 order) vs v2-matched + mirror contraction order (M1), DMRG on Heisenberg chains S=1/2 and S=1, "
               f"L=40, ladder to D=512; comparison with the round-2 medians | {set_id} | {cid} |")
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
