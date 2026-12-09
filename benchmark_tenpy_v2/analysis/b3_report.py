#!/usr/bin/env python3
"""b3_report.py: tables, figures and manifest of the round-4 stage-1 campaign (B3.r4U1: U(1) finite DMRG, single core N = 1:
tenpy v1 `v1u` vs tenpy v2 abelian `v2a` vs tenpy v2 fusion tree `v2f`), plot set PLOT-B3r4U1-<UTC date>-1.

  python3 -I -B analysis/b3_report.py --campaign-dir ${BENCH_WORK}/b3r4/results/dev/C-<UTC>-b3r4U1-all --date YYYYMMDD \
      [--regate campaigns/C-<UTC>-b3r4U1-all/regate_r4-16.json] [--round2-dir <b2r2 campaign dir>] \
      [--out-dir ${BENCH_PLOTS}/round4_U1_single_core] [--repo-copy analysis/plots] [--no-index]

Reads (read-only) <campaign>/R-B3-*/result.json (arm common and extra; status ok or timeout; complete levels), <campaign>/gates/*.json, <campaign>/harness_state.json
and, for the cross-campaign figure, the round-2 campaign (tenpy v1 and v2-matched without symmetry).
Rules (all stated in the README written next to the figures):
  * the plateau flag is RECOMPUTED here with the rule of DEVIATIONS r4-16 (stability on the central bonds only); the flags stored in the stage-1 result.json
    (possibly run with an older rule) are not used;
  * a level of a G2u / EQ gate that is a failure after the r4-16 re-derivation (campaigns/<cid>/regate_r4-16.json) is invalid in the analysis; the notes list stored and re-derived
    outcomes (the file is optional, see analysis/README.md). Without --regate the stored gate files are used (then those levels drop);
  * the `extra` run (v2f, S = 1, ladder 16 ... 256, n = 1) is shown as a separate hollow marker, never merged into the n = 3 medians;
  * ratios: marker = ratio of the medians over processes; band = min / max over rounds of the ratio inside one round (same S, both arms measured in that round).
Writes <out-dir>/PLOT-B3r4U1-<date>-1_fig*.png/.svg (200 dpi), _plotted_points.csv, _notes.md, README.md, and (default) one row in <out-dir>/../INDEX.md.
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
from matplotlib.ticker import ScalarFormatter, NullLocator, LogLocator   # noqa: E402

SCRIPT = os.path.basename(__file__)
PLAN = "B3.r4U1"
DEFAULT_OUT = os.path.join(os.environ.get("BENCH_PLOTS", "benchmark_plots"), "round4_U1_single_core")   # BENCH_PLOTS: plot output root (outside the repository; plots are not published)
DEFAULT_R2 = ""        # round-2 campaign dir for fig 4 (--round2-dir); omitted if unset
COL = {"v1u": "#0072B2", "v2a": "#D55E00", "v2f": "#009E73"}          # Okabe-Ito
NAME = {"v1u": "tenpy v1, U(1) (v1u)", "v2a": "tenpy v2 abelian, U(1) (v2a)", "v2f": "tenpy v2 fusion tree, U(1) (v2f)"}
MK = {0.5: "o", 1.0: "s"}
LAST_ARMS = ("v1u", "v2a", "v2f")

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


# ---------------------------------------------------------------- data
def plateau_ok(lv, d, L):
    """DEVIATIONS r4-16 rule (same as harness/run_one.py plateau()): chi stable on the central bonds (target == D and full space > D) in every measured
    sweep, and equal to D there."""
    T, D = lv["target_profile"], lv["D"]
    meas = [s for s in lv["sweeps"] if s["measured"]]
    full = [min(d ** (i + 1), d ** (L - i - 1)) for i in range(len(T))]
    central = [i for i, t in enumerate(T) if t == D and full[i] > D]
    stable = bool(meas) and all(s["chi_before"][i] == s["chi"][i] == meas[0]["chi"][i] for s in meas for i in central)
    return stable and all(meas[0]["chi"][i] == D for i in central), [i + 1 for i in range(len(T)) if i not in central and meas and any(
        s["chi_before"][i] != s["chi"][i] or s["chi"][i] != meas[0]["chi"][i] for s in meas)]


def invalid_levels(cdir, regate):
    """{(run_id, D): [messages]} of levels in a failed G2u / EQ / GT gate. With `regate` (dict gate file name -> {new_pass, new_failures}) the re-derived
    outcome replaces the stored one for the gates it covers."""
    bad = {}
    for f in sorted(glob.glob(os.path.join(cdir, "gates", "*.json"))):
        name = os.path.basename(f)
        g = json.load(open(f))
        if g.get("gate") not in ("G2", "G2u", "EQ", "GT"):
            continue
        fails = g.get("failures", [])
        if regate and name in regate:
            fails = regate[name]["new_failures"]
        ids = re.findall(r"R-B[23]-\d{8}T\d{6}Z-[0-9a-f]{6}", name)
        for msg in fails:
            m = re.match(r"D=(\d+):", msg)
            for rid in ids:
                bad.setdefault((rid, int(m.group(1)) if m else -1), []).append(msg)
    return bad


def collect(cdir, codes, prefix="R-B3-", regate=None, rule_r416=True, extra_arm=True):
    pts, used, excluded, info, sectors = {}, [], [], {}, {}
    bad = invalid_levels(cdir, regate)
    for f in sorted(glob.glob(os.path.join(cdir, prefix + "*", "result.json"))):
        r = json.load(open(f))
        idt = r["identity"]
        if idt["arm"] not in (("common", "extra") if extra_arm else ("common",)) or idt["code"] not in codes:
            continue
        if idt["status"] not in ("ok", "timeout"):
            excluded.append((idt["run_id"], "status " + idt["status"]))
            continue
        used.append(f)
        info.update({"pin": idt["pin"], "tier": idt["tier"], "harness": r["harness"]["git"]["head"], "plan": idt["plan"]})
        prob = r.get("problem") or {}
        d, L = prob.get("d") or int(round(2 * idt["S"] + 1)), prob.get("L", 40)
        for lv in r["levels"]:
            if not lv.get("complete"):
                continue
            if prefix == "R-B3-":
                ok, unst = plateau_ok(lv, d, L)
            else:
                ok, unst = bool(lv.get("plateau")), []
            if not ok:
                excluded.append((idt["run_id"], f"D={lv['D']} not plateau"))
                continue
            if (idt["run_id"], int(lv["D"])) in bad:
                excluded.append((idt["run_id"], f"D={lv['D']} failed a gate: {bad[(idt['run_id'], int(lv['D']))][0][:90]}"))
                continue
            meas = [s for s in lv["sweeps"] if s["measured"]]
            key = (idt["code"], float(idt["S"]), int(lv["D"]), idt["arm"] == "extra")
            pts.setdefault(key, []).append({
                "run_id": idt["run_id"], "t": median(lv["t_meas_s"]), "round": idt["round"], "flags": idt["flags"],
                "n_matvec": median([sum(s["n_matvec"]) for s in meas]) if meas and "n_matvec" in meas[0] else None,
                "fullspace_unstable": unst, "sweep_times": lv["t_meas_s"],
                "clock_khz": (r["machine"]["sampler_summary"] or {}).get("median_clock_khz"),
                "hwm_gb": max(s["hwm_kb"] for s in lv["sweeps"]) / 1048576.0 if lv["sweeps"] and "hwm_kb" in lv["sweeps"][0] else None})
            if lv.get("sectors") and (idt["code"], float(idt["S"]), int(lv["D"])) not in sectors and idt["arm"] == "common" and idt["round"] == 1:
                sectors[(idt["code"], float(idt["S"]), int(lv["D"]))] = {"run_id": idt["run_id"], "sectors": lv["sectors"]}
    return pts, used, excluded, info, sectors


def aggregate(pts):
    out = {}
    for key, ps in pts.items():
        code, S, D, ext = key
        v = [p["t"] for p in ps]
        out[key] = {"code": code, "S": S, "D": D, "extra": ext, "n": len(ps), "med": median(v), "lo": min(v), "hi": max(v), "vals": v,
                    "by_round": {p["round"]: p["t"] for p in ps}, "flags": sorted({f for p in ps for f in p["flags"]}),
                    "flag_counts": {f: sum(f in p["flags"] for p in ps) for f in sorted({f for p in ps for f in p["flags"]})},
                    "run_ids": [p["run_id"] for p in ps], "n_matvec": median([p["n_matvec"] for p in ps if p["n_matvec"]]),
                    "clock": median([p["clock_khz"] for p in ps if p["clock_khz"]]), "hwm": max([p["hwm_gb"] or 0 for p in ps]),
                    "unstable": sorted({b for p in ps for b in p["fullspace_unstable"]})}
        out[key]["spread"] = (out[key]["hi"] - out[key]["lo"]) / out[key]["med"] if out[key]["med"] else 0.0
    return out


def series(agg, code, S, extra=False):
    return sorted([v for k, v in agg.items() if k[0] == code and k[1] == S and k[3] == extra], key=lambda v: v["D"])


def ratio(agg_n, code_n, agg_d, code_d, S):
    """[(D, ratio of medians, lo, hi, numerator point)] over the common D of the main (n = 3) series; lo / hi = min / max over rounds of the same-round ratio."""
    a = {s["D"]: s for s in series(agg_n, code_n, S)}
    b = {s["D"]: s for s in series(agg_d, code_d, S)}
    out = []
    for D in sorted(set(a) & set(b)):
        rr = [a[D]["by_round"][k] / b[D]["by_round"][k] for k in a[D]["by_round"] if k in b[D]["by_round"]]
        out.append((D, a[D]["med"] / b[D]["med"], min(rr) if rr else a[D]["med"] / b[D]["med"], max(rr) if rr else a[D]["med"] / b[D]["med"], a[D]))
    return out


def extra_ratio(agg, code_n, code_d, S):
    """ratio of the n = 1 `extra` points of code_n to the median of code_d at the same D"""
    out = []
    main_n = {s["D"] for s in series(agg, code_n, S)}
    for e in series(agg, code_n, S, extra=True):
        b = {s["D"]: s for s in series(agg, code_d, S)}
        if e["D"] in b and e["D"] not in main_n:        # only D beyond the n = 3 series of the numerator (D = 256 of v2f at S = 1)
            out.append((e["D"], e["med"] / b[e["D"]]["med"], e))
    return out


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


def draw_series(ax, sr, color, marker, label, ls="-", ms=8):
    if not sr:
        return
    D = np.array([s["D"] for s in sr], float)
    med = np.array([s["med"] for s in sr])
    lo = np.array([s["lo"] for s in sr])
    hi = np.array([s["hi"] for s in sr])
    ax.errorbar(D, med, yerr=[med - lo, hi - med], fmt="none", ecolor=color, elinewidth=1.4, capsize=4, capthick=1.4, zorder=3)
    ax.plot(D, med, ls=ls, color=color, lw=1.8, zorder=3)
    for s in sr:
        if len(s["vals"]) > 1:
            jit = 1 + 0.025 * (np.arange(len(s["vals"])) - (len(s["vals"]) - 1) / 2)
            ax.plot(s["D"] * jit, s["vals"], ls="none", marker=".", ms=4.5, color=color, alpha=0.65, zorder=3.1)
    ax.plot(D, med, ls="none", marker=marker, ms=ms, mfc=color, mec=color, mew=1.8, zorder=3.2, label=label)


def draw_ratio(ax, rs, color, marker, label, ls="-", annotate=True, dy=8, min_annot=128, dx=5):
    if not rs:
        return
    D = np.array([r[0] for r in rs], float)
    r, lo, hi = (np.array([x[i] for x in rs]) for i in (1, 2, 3))
    ax.errorbar(D, r, yerr=[np.maximum(r - lo, 0), np.maximum(hi - r, 0)], fmt="none", ecolor=color, elinewidth=1.4, capsize=4, capthick=1.4, zorder=3)
    ax.plot(D, r, ls=ls, color=color, lw=1.8, zorder=3)
    ax.plot(D, r, ls="none", marker=marker, ms=8, mfc=color, mec=color, mew=1.8, zorder=3.2, label=label)
    if annotate:
        for d, rr in zip(D, r):
            if d >= min_annot:
                ax.annotate(f"{rr:.2f}" if rr < 10 else f"{rr:.0f}", (d, rr), xytext=(dx, dy), textcoords="offset points", fontsize=9, color=color, fontweight="bold")


def stamp(fig, figid, set_id, ids, notes):
    figw, figh = fig.get_size_inches()
    cpl = int(figw * 72 / (8.0 * 0.60)) - 2
    id_line = (f"{set_id} | {figid} | campaign {ids['cid']} | plan {PLAN} | harness SHA {ids['harness'][:7]} | pin {ids['pin']} | tier {ids['tier']} | "
               f"arms v1u / v2a / v2f = U(1), N = 1, v2 matched (v1 order + float64 MPO)" + (f" | round-2 data {ids['cid2']} (read-only)" if ids.get("cid2") else ""))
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


def run_flags(pts):
    """{code: (n runs, {flag: n runs})} over all used runs (levels of one run counted once)."""
    seen = {}
    for (c, S, D, e), ps in pts.items():
        for p in ps:
            seen[p["run_id"]] = (c, set(p["flags"]))
    out = {}
    for rid, (c, fl) in seen.items():
        n, d = out.setdefault(c, [0, {}])
        out[c][0] += 1
        for f in fl:
            if f == "not-plateau":      # stored flag of the older plateau rule (older rule, recomputed here): not counted
                continue
            out[c][1][f] = out[c][1].get(f, 0) + 1
    return out


def flag_sentence(pts):
    rf = run_flags(pts)
    parts = []
    for c in LAST_ARMS:
        if c in rf:
            n, d = rf[c]
            parts.append(f"{c}: {n} runs, " + (", ".join(f"{k} in {v}" for k, v in sorted(d.items())) or "no flag"))
    return "; ".join(parts) + " (a stored `not-plateau` flag of an older plateau rule is not counted: the flag is recomputed, rule r4-16)"


CAPTION = ("v2a / v2f = tenpy v2 + lasyten at the pin, matched = v1's contraction order and a float64 MPO (not v2 as shipped); U(1) charge 2*Sz in all arms, the same "
           "D per bond, sweeps, k = 3 and sector Sz_tot = 0 (G2u / EQ: identical chi on every truncated bond, matvec counts within a few %, same work proxy). "
           "L = 40 open Heisenberg chain, one thread on CPU 3, three interleaved rounds (n = 3 processes per point), one campaign, one machine.")


# ---------------------------------------------------------------- figures
def fig1(agg, outdir, set_id, ids, made, flagtxt):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.4), sharey=True)
    for ax, S in zip(axes, (0.5, 1.0)):
        Ds = sorted({s["D"] for c in COL for s in series(agg, c, S)})
        for c in LAST_ARMS:
            sr = series(agg, c, S)
            draw_series(ax, sr, COL[c], "o" if S == 0.5 else "s", f"{NAME[c]} (n = {max([x['n'] for x in sr] or [0])})")
        for e in series(agg, "v2f", S, extra=True):
            if e["D"] > max([s["D"] for s in series(agg, "v2f", S)] or [0]):
                ax.plot([e["D"]], [e["med"]], ls="none", marker="D", ms=9, mfc="white", mec=COL["v2f"], mew=2.0, zorder=4, label="v2f supplement run, n = 1 (D = 256)")
                ax.annotate(f"{e['med']:.0f} s, n = 1", (e["D"], e["med"]), xytext=(0, 11), textcoords="offset points", fontsize=9, color=COL["v2f"], ha="center")
        fmt_axes(ax, Ds or [16], ylabel="wall time per plateau sweep  (s)" if S == 0.5 else None)
        ax.set_title(f"{SL(S)},  L = 40 open Heisenberg chain, U(1)")
        ylo, yhi = ax.get_ylim()
        ax.set_ylim(ylo / 1.5, yhi * 2.5)
        for c, dy in (("v2a", -15), ("v2f", 9)):
            for r in ratio(agg, c, agg, "v1u", S):
                if r[0] in (16, 128, 1024) or r[0] == max(Ds):
                    ax.annotate(f"×{r[1]:.1f}", (r[0], r[4]["med"]), xytext=(8, dy), textcoords="offset points", fontsize=9.5, color=COL[c], fontweight="bold")
        if S == 1.0:
            mx = max([s["D"] for s in series(agg, "v2f", S)] or [0])
            if mx < max(Ds):
                ax.annotate(f"v2f not measured\nabove D = {mx}", (mx, max(s["med"] for s in series(agg, "v2f", S))), xytext=(18, -55), textcoords="offset points",
                            fontsize=9, color=COL["v2f"], ha="left", arrowprops={"arrowstyle": "->", "color": COL["v2f"]})
    h, l = axes[0].get_legend_handles_labels()
    h2, l2 = axes[1].get_legend_handles_labels()
    for hh, ll in zip(h2, l2):
        if ll not in l:
            h.append(hh); l.append(ll)
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=9.3, bbox_to_anchor=(0.5, 0.94), frameon=True)
    sp = max(a["spread"] for k, a in agg.items() if not k[3])
    note = ["Marker = median over the n processes of the per-process median of 3 measured plateau sweeps; bars = min-max over processes; small dots = processes; the largest spread "
            f"between processes is {100 * sp:.1f} %. Labels xN = arm / v1u time at the same D (D = 16, 128, 1024 and the largest D). Flags (runs with a flag are kept, R24): {flagtxt}. "
            "noisy:throttle = the package power limit / thermal throttle counters changed during the run, not corrected.", CAPTION]
    fig.suptitle("Time per plateau sweep vs bond dimension: tenpy v1, v2 abelian, v2 fusion tree, all with U(1)", fontsize=14, y=0.985)
    ff = stamp(fig, "Fig 1: sweep time vs D", set_id, ids, note)
    fig.tight_layout(rect=(0, ff, 1, 0.89))
    save(fig, outdir, set_id, "fig1_sweep_time_vs_D", made)


def fig_ratios3(agg, outdir, set_id, ids, made, stats):
    """one figure, three ratios (v2a/v1u, v2f/v1u, v2f/v2a), log y, S = 1/2 and S = 1."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), sharey=True)
    pairs = (("v2a", "v1u", "#D55E00", "o", "-"), ("v2f", "v1u", "#CC79A7", "s", "--"), ("v2f", "v2a", "#009E73", "^", "-."))
    for ax, S in zip(axes, (0.5, 1.0)):
        allD = set()
        for num, den, col, mk, ls in pairs:
            rs = ratio(agg, num, agg, den, S)
            draw_ratio(ax, rs, col, mk, f"{num}/{den}", ls=ls, dy={("v2a", "v1u"): -14, ("v2f", "v1u"): 14, ("v2f", "v2a"): -2}[(num, den)], dx=9, min_annot=1024 if S == 0.5 else 128)
            allD |= {r[0] for r in rs}
            stats[f"ratio_{num}_over_{den}_S{S}"] = [(int(r[0]), float(r[1]), float(r[2]), float(r[3]), r[4]["n"]) for r in rs]
            for D, rr, e in extra_ratio(agg, num, den, S):
                ax.plot([D], [rr], ls="none", marker="D", ms=9, mfc="white", mec=col, mew=2.0, zorder=4, label=f"{num}/{den} supplement run, n = 1")
                ax.annotate(f"{rr:.0f}", (D, rr), xytext=(10, 4), textcoords="offset points", fontsize=9, color=col, fontweight="bold")
                stats.setdefault(f"extra_{num}_over_{den}_S{S}", []).append((int(D), float(rr), 1))
        ax.axhline(1, color="#555555", lw=1.0)
        fmt_axes(ax, sorted(allD) or [16], ylabel="t_sweep(numerator) / t_sweep(denominator)" if S == 0.5 else None, log=True)
        ax.set_title(f"{SL(S)}")
        ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.95, fontsize=8.3)
        mx = max([s["D"] for s in series(agg, "v2f", S)] or [0])
        if S == 1.0 and mx < max(allD):
            ax.annotate(f"v2f: n = 3 up to D = {mx}; no larger D in this campaign", (0.03, 0.40), xycoords="axes fraction", fontsize=9, color="#444444")
    allr = [x[1] for k, v in stats.items() if k.startswith("ratio_v2f_over_v2a") for x in v]
    r13 = [x[1] for k, v in stats.items() if k.startswith("ratio_v2f_over_v1u") for x in v]
    note = ["Marker = ratio of the medians over the processes (labels at D = 1024 for S = 1/2, D >= 128 for S = 1); bars = min / max over the 3 rounds of the same-round ratio. "
            f"Range over D: v2a/v1u {min(x[1] for k, v in stats.items() if k.startswith('ratio_v2a_over_v1u') for x in v):.2f} to "
            f"{max(x[1] for k, v in stats.items() if k.startswith('ratio_v2a_over_v1u') for x in v):.2f}; v2f/v2a {min(allr):.1f} to {max(allr):.1f}; v2f/v1u {min(r13):.1f} to {max(r13):.0f}. "
            "v2f is the fusion-tree backend, v2a the abelian backend; the ratio v2f/v2a per D is read from the plotted points (interpretation is not part of this script). Flags: " + flagtxt_holder[0] + ". " + CAPTION]
    fig.suptitle("Slowdown of tenpy v2 (abelian, fusion tree) relative to tenpy v1 and to each other, U(1)", fontsize=14, y=0.985)
    ff = stamp(fig, "Fig 2: sweep-time ratios", set_id, ids, note)
    fig.tight_layout(rect=(0, ff, 1, 0.94))
    save(fig, outdir, set_id, "fig2_ratios_sweep_time", made)


flagtxt_holder = [""]


def fig_blocks(sectors, outdir, set_id, ids, made, stats):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), sharex=True)
    cols = {64: "#56B4E9", 256: "#E69F00", 1024: "#222222"}
    for j, S in enumerate((0.5, 1.0)):
        for D in (64, 256, 1024):
            ent = sectors.get(("v1u", S, D))
            if not ent:
                continue
            sec = ent["sectors"]
            bonds = np.arange(1, len(sec) + 1)
            n = np.array([len(s) for s in sec])
            mx = np.array([max(m for q, m in s) for s in sec])
            axes[0, j].plot(bonds, n, color=cols[D], lw=1.8, marker=".", ms=5, label=f"D = {D}")
            axes[1, j].plot(bonds, mx, color=cols[D], lw=1.8, marker=".", ms=5, label=f"D = {D}")
            stats[f"blocks_S{S}_D{D}"] = {"run": ent["run_id"], "n_sectors_per_bond": n.tolist(), "max_multiplicity_per_bond": mx.tolist()}
        axes[0, j].set_title(f"{SL(S)}")
        axes[0, j].set_ylabel("sectors per bond leg" if j == 0 else "")
        axes[1, j].set_ylabel("largest sector size" if j == 0 else "")
        axes[1, j].set_yscale("log")
        axes[1, j].set_xlabel("bond index b (b = 20: centre of L = 40)")
        for i in (0, 1):
            axes[i, j].grid(True, color="#bbbbbb", lw=0.7, alpha=0.7)
            axes[i, j].legend(loc="upper left" if i == 0 else "lower center", fontsize=9)
    cen = {k: (v["n_sectors_per_bond"][19], v["max_multiplicity_per_bond"][19]) for k, v in stats.items() if k.startswith("blocks_S") and k.endswith("_D1024")}
    cen_txt = "; ".join(f"{SL(float(k[8:11]) if k[8:11].replace('.', '').isdigit() else 0.5)}: {n} sectors, largest {m}" for k, (n, m) in sorted(cen.items()))
    note = ["Content of the bond legs at the end of the last measured sweep of a v1u run (round 1); v2a / v2f have the same chi and sector content (G2u / EQ record the sector content and the "
            "work proxy; the recorded differences are in the gate files). Top: number of charge sectors of the bond leg (the two-site tensor has one block per allowed combination of charges); bottom: dimension of the largest "
            f"sector, i.e. the dominant block in the BLAS calls. At the centre bond (b = 20) and D = 1024: {cen_txt}. At small D the largest blocks are small, which is where the "
            "per-block overhead of v2a / v2f is largest relative to the BLAS work.", CAPTION]
    fig.suptitle("U(1) block structure of the bond legs: sectors and largest block per bond", fontsize=14, y=0.985)
    ff = stamp(fig, "Fig 3: blocks per bond", set_id, ids, note)
    fig.tight_layout(rect=(0, ff, 1, 0.94))
    save(fig, outdir, set_id, "fig3_blocks_per_bond", made)


def fig_nosym(agg, agg2, outdir, set_id, ids, made, stats):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6), sharex="col")
    pairs = (("v1", "v1u", "#0072B2", "tenpy v1"), ("v2m", "v2a", "#D55E00", "tenpy v2 (abelian / default backend)"))
    for j, S in enumerate((0.5, 1.0)):
        ax, axr = axes[0, j], axes[1, j]
        allD = set()
        for c2, c4, col, lab in pairs:
            s2, s4 = series(agg2, c2, S), series(agg, c4, S)
            draw_series(ax, s4, col, "o", f"{lab}: U(1), round 4 (n = {max([x['n'] for x in s4] or [0])})")
            if s2:
                D2 = np.array([s["D"] for s in s2], float)
                m2 = np.array([s["med"] for s in s2])
                ax.plot(D2, m2, ls="--", color=col, lw=1.4, marker="o", ms=8, mfc="white", mec=col, mew=1.8, label=f"{lab}: NO symmetry, round 2 (n = {max(x['n'] for x in s2)})")
            a4 = {s["D"]: s for s in s4}
            gain = [(s["D"], s["med"] / a4[s["D"]]["med"]) for s in s2 if s["D"] in a4]
            if gain:
                axr.plot([g[0] for g in gain], [g[1] for g in gain], color=col, lw=1.8, marker="o", ms=7, label=f"{c2} no symmetry (round 2) / {c4} U(1) (round 4)")
                for D, gg in gain:
                    if D in (256, 1024) or D == max(g[0] for g in gain):
                        axr.annotate(f"{gg:.1f}", (D, gg), xytext=(-24, 9) if c2 == "v1" else (-24, -17), textcoords="offset points", fontsize=9.5, color=col, fontweight="bold")
            stats[f"nosym_gain_{c2}_S{S}"] = [(int(D), float(g)) for D, g in gain]
            allD |= {s["D"] for s in s2} | {s["D"] for s in s4}
        fmt_axes(ax, sorted(allD), ylabel="wall time per plateau sweep  (s)" if j == 0 else None)
        ax.set_xlabel("")
        ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] * 60)
        ax.set_title(f"{SL(S)}")
        ax.legend(loc="upper left", fontsize=8.5, frameon=True, framealpha=0.95)
        fmt_axes(axr, sorted(allD), ylabel="t(no symmetry) / t(U(1))" if j == 0 else None, log=True)
        axr.axhline(1, color="#555555", lw=1.0)
        axr.legend(loc="upper left", fontsize=8.5, frameon=True, framealpha=0.95)
    note = ["CROSS-CAMPAIGN comparison (not the same session): no-symmetry points are the round-2 campaign (read-only data: v1 conserve = None, v2m = v2 matched, F1 + F2, default backend, "
            f"{ids['cid2']}, run on 2026-12-03, ladder up to D = 1024 at S = 1/2 and D = 512 at S = 1); U(1) points are this campaign (2026-12-04). Same machine, pin, CPU 3, thread count, "
            "L = 40, model, schedule and k = 3; the arms differ in the symmetry (and in the day and thermal history). Round-2 'v2m' and round-4 'v2a' are both v2 with the v1 contraction order and "
            "float64 MPO; v2a = abelian backend with U(1). Bottom row: ratio t(no symmetry) / t(U(1)) (>1 = U(1) is faster), per code. Bars on U(1) points = min-max over processes. " + CAPTION]
    fig.suptitle("U(1) against no symmetry (cross-campaign): tenpy v1 and tenpy v2 matched", fontsize=14, y=0.985)
    ff = stamp(fig, "Fig 4: U(1) vs no symmetry (round 2)", set_id, ids, note)
    fig.tight_layout(rect=(0, ff, 1, 0.94))
    save(fig, outdir, set_id, "fig4_U1_vs_no_symmetry_round2", made)


# ---------------------------------------------------------------- outputs
def write_csv(path, agg, agg2):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["campaign", "code", "S", "D", "series", "n", "median_s", "min_s", "max_s", "spread", "median_n_matvec_per_sweep", "median_clock_khz", "flags", "run_ids"])
        for tag, a in (("stage1", agg), ("round2_nosym", agg2 or {})):
            for k in sorted(a, key=lambda k: (k[0], k[1], k[3], k[2])):
                v = a[k]
                w.writerow([tag, v["code"], v["S"], v["D"], "extra (n=1)" if v["extra"] else "main", v["n"], f"{v['med']:.6g}", f"{v['lo']:.6g}", f"{v['hi']:.6g}", f"{v['spread']:.4f}",
                            v["n_matvec"], v["clock"], ";".join(f"{x}={n}" for x, n in v["flag_counts"].items()), ";".join(v["run_ids"])])


def git_commit_of(path):
    try:
        return subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(path)), "log", "-1", "--format=%H", "--", os.path.abspath(path)],
                              capture_output=True, text=True, timeout=30).stdout.strip() or "uncommitted"
    except Exception:
        return "unknown"


def key_table(agg, stats):
    rows = ["| S | D | v1u (s) | v2a (s) | v2f (s) | v2a/v1u | v2f/v1u | v2f/v2a | n (v1u/v2a/v2f) |", "|---|---|---|---|---|---|---|---|---|"]
    for S in (0.5, 1.0):
        Ds = sorted({s["D"] for c in LAST_ARMS for s in series(agg, c, S)})
        for D in Ds:
            g = {c: next((s for s in series(agg, c, S) if s["D"] == D), None) for c in LAST_ARMS}
            ex = next((e for e in series(agg, "v2f", S, extra=True) if e["D"] == D and not g["v2f"]), None)

            def f(c):
                return "-" if not g[c] else f"{g[c]['med']:.4g} ({100 * g[c]['spread']:.1f} %)"
            v2f_txt = f("v2f") if g["v2f"] else (f"{ex['med']:.4g} (extra, n = 1)" if ex else "not measured")

            def rt(a, b):
                x, y = (g[a]["med"] if g[a] else (ex["med"] if ex and a == "v2f" else None)), (g[b]["med"] if g[b] else None)
                return "-" if not x or not y else f"{x / y:.2f}" if x / y < 10 else f"{x / y:.0f}"
            rows.append(f"| {SL(S)} | {D} | {f('v1u')} | {f('v2a')} | {v2f_txt} | {rt('v2a', 'v1u')} | {rt('v2f', 'v1u')} | {rt('v2f', 'v2a')} | "
                        f"{'/'.join(str(g[c]['n']) if g[c] else ('1' if (c == 'v2f' and ex) else '0') for c in LAST_ARMS)} |")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign-dir", required=True)
    ap.add_argument("--date", required=True, help="YYYYMMDD of the plot set id")
    ap.add_argument("--regate", default=None, help="regate_r4-16.json (re-derived G2u / EQ outcome under DEVIATIONS r4-16)")
    ap.add_argument("--round2-dir", default=DEFAULT_R2)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--repo-copy", default=None, help="also copy figures, csv, notes and README into <this dir>/<set id>/ (master copy in the repo)")
    ap.add_argument("--no-index", action="store_true")
    a = ap.parse_args()
    cdir = a.campaign_dir.rstrip("/")
    cid = os.path.basename(cdir)
    set_id = f"PLOT-B3r4U1-{a.date}-1"
    os.makedirs(a.out_dir, exist_ok=True)
    regate = json.load(open(a.regate)) if a.regate else None
    pts, used, excluded, info, sectors = collect(cdir, set(LAST_ARMS), regate=regate)
    if not pts:
        raise SystemExit("no usable points")
    agg = aggregate(pts)
    pts2, used2, excluded2, info2, _ = collect(a.round2_dir, {"v1", "v2m"}, prefix="R-B2-", extra_arm=False) if a.round2_dir and os.path.isdir(a.round2_dir) else ({}, [], [], {}, {})
    agg2 = aggregate(pts2) if pts2 else None
    ids = {"cid": cid, "harness": info["harness"], "pin": info["pin"], "tier": info["tier"], "cid2": os.path.basename(a.round2_dir.rstrip("/")) if agg2 else None}
    flagtxt = flag_sentence(pts)
    flagtxt_holder[0] = flagtxt
    stats, made = {}, []
    fig1(agg, a.out_dir, set_id, ids, made, flagtxt)
    fig_ratios3(agg, a.out_dir, set_id, ids, made, stats)
    fig_blocks(sectors, a.out_dir, set_id, ids, made, stats)
    if agg2:
        fig_nosym(agg, agg2, a.out_dir, set_id, ids, made, stats)
    csvp = os.path.join(a.out_dir, f"{set_id}_plotted_points.csv")
    write_csv(csvp, agg, agg2)
    # ---- notes + README
    gate_rows = []
    for f in sorted(glob.glob(os.path.join(cdir, "gates", "*.json"))):
        g = json.load(open(f))
        nm = os.path.basename(f)
        new = regate.get(nm) if regate else None
        gate_rows.append((g.get("gate"), nm, g.get("pass"), None if not new else new["new_pass"], (new or {}).get("soft_D")))
    ng = {k: sum(1 for r in gate_rows if r[0] == k) for k in ("G1", "G2u", "EQ", "GT")}
    ng_fail = [r for r in gate_rows if r[2] is False]
    notes = [f"# {set_id}: notes (B3.r4U1, stage 1, N = 1, U(1))", "",
             f"Campaign `{cid}`, harness `{info['harness'][:12]}`, pin `{info['pin']}`, tier `{info['tier']}`; runs used: {len(used)} (arm common + the extra run), excluded runs / levels: {len(excluded)}.",
             "", "## Median time per plateau sweep (s) and ratios, N = 1, CPU 3", "", key_table(agg, stats), "",
             "Time = median over processes of the per-process median of the 3 measured plateau sweeps (spread = (max-min)/median over processes in brackets). Points of the labelled `extra` run (n = 1) "
             "are shown separately; levels that were not measured (cap rule of the matrix) are absent.", "",
             "## Read this honestly", "",
             f"* **Flags** (runs are kept when flagged, R24): {flagtxt}. Throttling is possible: the timings include the power / thermal behaviour of the machine and are not corrected; "
             "the spread between processes is given in brackets in the table.",
             "* **Ratios** (v2a/v1u, v2f/v1u, v2f/v2a) in the table are measured, not modelled; interpretation (causes, trends with D) is not part of this script and the measured values are not published. "
             "The S = 1 trend with D may not reach large D for every arm (time budget, caps of rule r4-3).",
             "* **Same algorithm** in all arms and the same matvec counts per sweep (G2u).",
             "* **Equal work**: G2u / EQ gates (chi on truncated bonds, matvec counts, sector content, work proxy, energies); see the gate table below. Under the r4-16 rule recorded failures that are only round-off differences of the kept states on full-space bonds "
             "are classified as soft passes (the table lists stored and re-derived outcomes).",
             "* **Statistics**: n = 3 processes per point, one campaign, one machine, one chain (L = 40 Heisenberg), one thread. No claim beyond this.",
             "* **Matched v2**: v1's contraction order + float64 MPO; not v2 as shipped.",
             "* **Cross-campaign figure (fig 4)** compares with round 2 (other day, no symmetry): labelled, not a same-session measurement.", "",
             "## Gates (stored outcome | re-derived under r4-16)", "", f"G1 {ng['G1']}, G2u {ng['G2u']}, EQ {ng['EQ']}, GT {ng['GT']} files; {len(ng_fail)} stored as failed.", "",
             "| gate | file | stored | r4-16 | soft D |", "|---|---|---|---|---|"]
    for g, nm, p, n, sd in gate_rows:
        if g in ("G2u", "EQ", "GT"):
            notes.append(f"| {g} | `{nm.replace('.json', '')[:60]}` | {'pass' if p else '**FAIL**'} | {'-' if n is None else ('pass' if n else '**FAIL**')} | {sd or '-'} |")
    notes += ["", "## Excluded runs / levels", ""] + ([f"* `{r}`: {why}" for r, why in excluded] or ["* none"])
    notes_p = os.path.join(a.out_dir, f"{set_id}_notes.md")
    open(notes_p, "w").write("\n".join(notes) + "\n")
    readme = [f"# {set_id}: plots of B3 round 4, stage 1 (B3.r4U1: U(1) finite DMRG, tenpy v1 vs tenpy v2 abelian vs tenpy v2 fusion tree, single core)", "",
              "Open Heisenberg chain L = 40, S = 1/2 and S = 1, two-site DMRG, k = 3 Lanczos, **U(1) (charge 2*Sz) in all arms**, N = 1 thread on CPU 3, ladder D = 16 ... 1024 "
              "(v2f S = 1: 16 ... 128, one n = 1 supplement run to 256), three interleaved rounds of three arms. v2 arms matched (v1 contraction order + float64 MPO).", "",
              "| field | value |", "|---|---|", f"| plot set id | `{set_id}` |", f"| campaign id | `{cid}` |", f"| plan id | `{PLAN}` |",
              f"| harness SHA | `{info['harness'][:12]}` (`{info['harness']}`) |", f"| pin | `{info['pin']}` |", f"| tier | `{info['tier']}` |",
              f"| regate (r4-16) | `{a.regate}` (sha256 `{sha256(a.regate) if a.regate else '-'}`) |",
              f"| round-2 data (read-only comparison, fig 4) | `{ids['cid2']}` (v1 and v2m, no symmetry) |",
              f"| report script | `analysis/b3_report.py` (sha256 `{sha256(os.path.abspath(__file__))}`, commit `{git_commit_of(__file__)}`) |",
              f"| generated (UTC) | {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}, python {sys.version.split()[0]}, numpy {np.__version__}, matplotlib {matplotlib.__version__} |", "",
              "Every figure carries the identification footer (set id, figure id, campaign, plan, harness SHA, pin, tier). Figures: PNG (200 dpi) and SVG.", "", "## Figures", "",
              "| figure (PNG) | what it shows | sha256 PNG |", "|---|---|---|"]
    what = {"fig1": "Wall time per plateau sweep vs D (log-log), v1u / v2a / v2f, S = 1/2 and S = 1; median + min-max over processes; xN labels = ratio to v1u; hollow diamond = n = 1 supplement run.",
            "fig2": "Slowdown ratios v2a/v1u, v2f/v1u, v2f/v2a vs D (log y), same-round bands.",
            "fig3": "Block structure of the bond legs (sectors per bond and largest sector multiplicity) at D = 64, 256, 1024.",
            "fig4": "Cross-campaign: U(1) (round 4) vs no symmetry (round 2) for tenpy v1 and tenpy v2 matched; ratio t(no sym)/t(U(1))."}
    for name, png, svg in made:
        readme.append(f"| `{os.path.basename(png)}` | {what[name[:4]]} | `{sha256(png)}` |")
    readme += ["", f"Plotted numbers: `{os.path.basename(csvp)}` (sha256 `{sha256(csvp)}`); notes with the key table, flags, gates and exclusions: `{os.path.basename(notes_p)}`.", "",
               "## Sources (sha256 of every result.json used)", "", "| run | sha256 |", "|---|---|"]
    for f in used:
        readme.append(f"| `{os.path.basename(os.path.dirname(f))}` | `{sha256(f)}` |")
    for f in used2:
        readme.append(f"| `{os.path.basename(os.path.dirname(f))}` (round 2) | `{sha256(f)}` |")
    readme += ["", "## Rules and honesty", "",
               "* Plateau recomputed with the r4-16 rule (stability on the central bonds only); the stored `plateau` / `not-plateau` flags of the stage-1 result.json are not used.",
               "* Levels in a failed G2u / EQ gate are invalid; with `--regate` the re-derived r4-16 outcome is used.",
               "* The extra run is never merged into the n = 3 medians.", "* Throttling and the PL1 power limit are not corrected.", "* Ratios and sectors are measured; nothing extrapolated is plotted.",
               "* Regenerate: `nice -n 19 python3 -I -B analysis/b3_report.py --campaign-dir <dir> --date " + a.date + " --regate campaigns/" + cid + "/regate_r4-16.json`."]
    open(os.path.join(a.out_dir, "README.md"), "w").write("\n".join(readme) + "\n")
    stats_p = os.path.join(a.out_dir, f"{set_id}_stats.json")
    json.dump({"set_id": set_id, "campaign": cid, "stats": stats, "excluded": excluded}, open(stats_p, "w"), indent=1, default=str)
    if a.repo_copy:
        import shutil
        dst = os.path.join(a.repo_copy, set_id)
        os.makedirs(dst, exist_ok=True)
        for fn in os.listdir(a.out_dir):
            if fn.startswith(set_id) or fn == "README.md":
                shutil.copy2(os.path.join(a.out_dir, fn), dst)
    if not a.no_index:
        idx = os.path.join(os.path.dirname(a.out_dir.rstrip("/")), "INDEX.md")
        row = (f"| `{os.path.basename(a.out_dir.rstrip('/'))}/` | U(1) finite DMRG: tenpy v1 (`v1u`) vs tenpy v2 abelian (`v2a`) vs tenpy v2 fusion tree (`v2f`), single core, Heisenberg chains S=1/2 and S=1, L=40, "
               f"ladder to D=1024 (v2f S=1 to 128, one n=1 run to 256); fig 4 compares with no symmetry (round 2, labelled cross-campaign) | {set_id} | {cid} |\n")
        txt = open(idx).read()
        if set_id not in txt:
            lines = txt.rstrip("\n").split("\n")
            last = max(i for i, ln in enumerate(lines) if ln.startswith("| `round"))
            lines.insert(last + 1, row.rstrip("\n"))
            open(idx, "w").write("\n".join(lines) + "\n")
    print("wrote", set_id, "->", a.out_dir)


if __name__ == "__main__":
    main()
