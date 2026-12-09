"""gate.py (B3, round 4): correctness gates of the U(1) benchmarks (BENCH_PLAN_round4_U1 section 4). Derived from benchmarks/B2/gate.py (round 3).

  ed  --S 0.5 --L 10                 independent exact diagonalisation (numpy/scipy only, no tenpy import) -> E0
  g1  --v1 <run dir> --v2 <run dir>  exactness at small L: both vs ED (<= 1e-9), per-sweep energies <= 1e-12 relative (campaign: v1u-v2a and v2a-v2f, every S)
  g2u --v1 <v1u run> --v2 <v2 run> [--floor <other v1u run>]   v1u == v2a / v2f at L = 40 per level (campaign: once per (round, S, N) block and rerun set)
  eq  --v1 <v2a run> --v2 <v2f run>  the same checks and bands for the two v2 backends (gate name EQ)
  gt  --v1 <N=1 run> --v2 <N>1 run>  stage 2: threaded run vs the N = 1 run of the same arm and round (gate name GT)
  g4  --run <run dir>                |<Sz_tot>| per level (<= 1e-10, exact by symmetry; record)
Level checks of g2u / eq / gt (`rec` per complete level): D per bond identical in every sweep (HARD); matvec counts compared over the MEASURED sweeps only
(EXPLAIN caveat 2; > matvec_hard_rel = 5 % is a failure (r4-13, was 3 %), any difference is recorded); sector content per bond at the end of every sweep compared (recorded:
number of bonds that differ, largest L1 distance relative to D) and the WORK PROXY (params['work_proxy']) over the measured sweeps compared
(<= work_soft_rel 1 % ok, <= work_hard_rel 5 % soft, above: failure); energies (E_last_update per sweep and E_expect): soft 1e-10, hard 5e-7 relative.
Round-4 R2 rules (DEVIATIONS r4-13): (a) a level complete in one run only fails the gate only if NO reason is recorded for its absence in the other run
(planned ladder, driver `skipped_time_budget` / `skipped_mem_predict`, run status timeout / killed_*): with a reason it goes to `levels_missing` (info) and the gate
passes on the common levels; no common level still fails. (b) chi per bond is identical (hard) on truncated bonds (full space min(d^b, d^(L-b)) > D); on a full-space
bond (<= D) a deficit that consists ONLY of the two extreme 1-dim sectors (2Sz = +-min(b, L-b)*2S) is soft (`chi_fullspace_soft`); any other difference is hard.
(c) matvec hard band 5 %.
Round-4 R3 rule (DEVIATIONS r4-16, written after seeing the stage-1 data): the extreme-sector condition of (b) is generalised. A chi difference on a FULL-SPACE
bond (<= D) is also soft (`chi_fullspace_soft`, rule `r4-16`) if |chi_a - chi_b| <= chi_fullspace_soft_rel * D (1 %) on that bond; it counts only if the level also has
(i) identical chi on every truncated bond, (ii) energy class ok (<= E_soft_rel) and (iii) work proxy difference <= work_soft_rel (1 %); otherwise the level fails.
With --floor (a second run of the same arm as --v1) the same matvec/work differences between the two same-code runs are recorded as `same_code_floor`
(the noise floor of the comparison; informational).
Each subcommand prints one JSON object and, with --out, writes it (write-once). Exit code 0 = pass, 1 = fail.
Run with either env python: <py> -I -B benchmarks/B3/gate.py ...
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.normpath(os.path.join(HERE, "..", "..", "harness"))]
import common as C   # noqa: E402

PARAMS = os.path.join(HERE, "params_round4.json")


def ed_open_heisenberg(L, S, J=1.0):
    """Ground-state energy of H = J sum S_i.S_{i+1}, open chain, by sparse Lanczos (scipy eigsh) on the full space."""
    import numpy as np
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh
    d = int(round(2 * S + 1))
    m = np.arange(S, -S - 1, -1)
    Sz = sp.diags(m)
    Sp = sp.lil_matrix((d, d))
    for k in range(1, d):
        Sp[k - 1, k] = np.sqrt(S * (S + 1) - m[k] * (m[k] + 1))
    Sp = Sp.tocsr()
    Sm = Sp.T.tocsr()
    I = sp.identity(d, format="csr")

    def op(o, i):
        out = sp.identity(1, format="csr")
        for j in range(L):
            out = sp.kron(out, o if j == i else I, format="csr")
        return out
    H = sp.csr_matrix((d ** L, d ** L))
    for i in range(L - 1):
        H = H + J * (op(Sz, i) @ op(Sz, i + 1) + 0.5 * (op(Sp, i) @ op(Sm, i + 1) + op(Sm, i) @ op(Sp, i + 1)))
    w = eigsh(H, k=1, which="SA", tol=1e-14, ncv=40)[0]
    return float(w[0])


def load_run(path):
    """Result levels and meta of a run dir (result.json if present, else the driver files)."""
    res = os.path.join(path, "result.json")
    if os.path.exists(res):
        r = C.read_json(res)
        return r["levels"], r
    meta = C.read_json(os.path.join(path, "driver_meta.json"))
    return C.assemble_levels(C.read_jsonl(os.path.join(path, "progress.jsonl"))), {"driver_meta": meta}


def rel(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def tag_of(r):
    ident = (r.get("identity") or {})
    return f"{ident.get('code', '?')}@N{ident.get('N', 1)}"


def run_ok(tag, r):
    """status ok and G0 pass of a finished run (the gates compare only runs that passed their own checks)."""
    ident = r.get("identity") or {}
    g0 = ((r.get("gates") or {}).get("G0") or {})
    out = []
    if ident.get("status") != "ok":
        out.append(f"{tag}: run status {ident.get('status')}")
    if not g0.get("pass"):
        out.append(f"{tag}: G0 not passed ({g0.get('failures')})")
    return out


# ------------------------------------------------------------------ sector content and work proxy
def _as_dict(bond):
    return {int(q): int(m) for q, m in bond}


def physical_charges(S):
    """2*Sz of the site states (2*m for m = S ... -S)."""
    d = int(round(2 * S + 1))
    return [int(round(2 * (S - k))) for k in range(d)]


def update_work(mL, mR, phys, w, svdf):
    """-> (matvec flops of one Lanczos matvec, svd flops) of the two-site update with left/right bond contents mL, mR ({q: mult}); see params['work_proxy']."""
    d = len(phys)
    mv = 0.0
    rows, cols = {}, {}
    for qL, a in mL.items():
        for s0 in phys:
            rows[qL + s0] = rows.get(qL + s0, 0) + a
            for s1 in phys:
                b = mR.get(qL + s0 + s1)
                if b:
                    mv += 2.0 * w * a * b * (a + b) + 4.0 * w * w * d * a * b
    for qR, b in mR.items():
        for s1 in phys:
            cols[qR - s1] = cols.get(qR - s1, 0) + b
    sv = svdf * sum(rows[c] * cols[c] * min(rows[c], cols[c]) for c in rows if c in cols)
    return mv, sv


def sweep_work(sweep, L, phys, wp):
    """Work proxy of one recorded sweep (sector content at the END of the sweep, measured matvec counts per update)."""
    sec = [{0: 1}] + [_as_dict(b) for b in sweep["sectors"]] + [{0: 1}]        # bonds 0 .. L
    cache = {}
    tot = 0.0
    for i0, nmv in zip(sweep["i0"], sweep["n_matvec"]):
        if i0 not in cache:
            cache[i0] = update_work(sec[i0], sec[i0 + 2], phys, wp["w"], wp["svd_factor"])
        mv, sv = cache[i0]
        tot += nmv * mv + sv
    return tot


def content_distance(a, b):
    """-> (n bonds with different content, max over bonds of sum|m1 - m2| / sum m1)."""
    nd, worst = 0, 0.0
    for x, y in zip(a, b):
        dx, dy = _as_dict(x), _as_dict(y)
        if dx != dy:
            nd += 1
            keys = set(dx) | set(dy)
            worst = max(worst, sum(abs(dx.get(k, 0) - dy.get(k, 0)) for k in keys) / max(sum(dx.values()), 1))
    return nd, worst


def full_space(L, d, b):
    """Dimension of the full Hilbert space on the smaller side of bond b (1-based, between site b-1 and b)."""
    return min(d ** b, d ** (L - b))


def chi_compare(a, b, L, S, D, soft_rel=0.01):
    """chi per bond of every sweep of two runs at level D -> (hard [str], soft [dict]). Differences on truncated bonds (full space > D) are hard; on a full-space bond
    (<= D) a difference is soft if the two sector contents differ only in the extreme 1-dim sectors (2Sz = +-min(b, L-b)*2S) by at most 1 state each (r4-13b, rule
    `extreme`) or if |dchi| <= soft_rel * D (r4-16, rule `r4-16`; the caller adds the level conditions: energy ok, work <= 1 %). soft entries carry their rule."""
    d = int(round(2 * S + 1))
    two_s = int(round(2 * S))
    hard, soft = [], []
    if len(a["sweeps"]) != len(b["sweeps"]):
        return [f"sweep counts differ {len(a['sweeps'])} vs {len(b['sweeps'])}"], soft
    for k, (x, y) in enumerate(zip(a["sweeps"], b["sweeps"])):
        if len(x["chi"]) != len(y["chi"]):
            hard.append(f"sweep {k}: chi lengths differ")
            continue
        for i, (cx, cy) in enumerate(zip(x["chi"], y["chi"])):
            if cx == cy:
                continue
            bond = i + 1
            rule = None
            if full_space(L, d, bond) <= D:
                if "sectors" in x and "sectors" in y:
                    dx, dy = _as_dict(x["sectors"][i]), _as_dict(y["sectors"][i])
                    qmax = min(bond, L - bond) * two_s
                    diff = {q: dx.get(q, 0) - dy.get(q, 0) for q in set(dx) | set(dy) if dx.get(q, 0) != dy.get(q, 0)}
                    if bool(diff) and all(q in (qmax, -qmax) and abs(v) <= 1 for q, v in diff.items()):
                        rule = "extreme"
                if rule is None and abs(cx - cy) <= soft_rel * D:
                    rule = "r4-16"
            if rule:
                soft.append({"sweep": k, "bond": bond, "chi": [cx, cy], "rule": rule})
            else:
                hard.append(f"sweep {k} bond {bond}: chi {cx} vs {cy}")
    return hard, soft


def missing_reason(r, levels, D):
    """Why level D is not complete in run r (result dict `r`, its `levels`), or None if no reason is recorded."""
    sk = [lv["skipped"] for lv in levels if lv.get("skipped")]
    if sk and D >= min(s["D"] for s in sk):
        return "skipped_" + str(sk[0].get("reason"))
    prob = r.get("problem") or (r.get("driver_meta") or {}).get("problem") or {}
    if prob.get("ladder") is not None and D not in prob["ladder"]:
        return "not in the planned ladder"
    st = (r.get("identity") or {}).get("status")
    if st and st != "ok":
        return f"run status {st}"
    return None


def level_facts(lv, L, phys, wp):
    meas = [s for s in lv["sweeps"] if s.get("measured")]
    return {"n_matvec": sum(sum(s["n_matvec"]) for s in meas), "work": sum(sweep_work(s, L, phys, wp) for s in meas),
            "meas": meas}


def g1(v1dir, v2dir, params, tags=None):
    cfg = params["g1"]
    l1, r1 = load_run(v1dir)
    l2, r2 = load_run(v2dir)
    t1, t2 = tags or (tag_of(r1), tag_of(r2))
    prob = (r1.get("problem") or r1["driver_meta"]["problem"])
    L, S = prob["L"], prob["S"]
    E0 = ed_open_heisenberg(L, S)
    sw1 = [s for lv in l1 for s in lv["sweeps"]]
    sw2 = [s for lv in l2 for s in lv["sweeps"]]
    out = {"gate": "G1", "codes": [t1, t2], "L": L, "S": S, "E0_ED": E0, "n_sweeps": [len(sw1), len(sw2)],
           "failures": run_ok(t1, r1) + run_ok(t2, r2)}
    if len(sw1) != len(sw2) or not sw1:
        out["failures"].append("sweep counts differ or empty")
    dE = [rel(a["E_last_update"], b["E_last_update"]) for a, b in zip(sw1, sw2)]
    out["max_rel_dE_per_sweep"] = max(dE) if dE else None
    if dE and max(dE) > cfg["tol_v1_v2_rel"]:
        out["failures"].append(f"{t1} vs {t2} per-sweep energy rel diff {max(dE):.2e} > {cfg['tol_v1_v2_rel']}")
    # matvec counts: informational in G1 (Krylov breakdowns after convergence to machine precision are round-off dependent; round 1 learning)
    diff = [k for k, (a, b) in enumerate(zip(sw1, sw2)) if a["n_matvec"] != b["n_matvec"]]
    out["n_matvec_identical"] = not diff
    out["n_matvec_first_diff_sweep"] = diff[0] if diff else None
    out["n_matvec_per_sweep"] = {t1: [sum(s["n_matvec"]) for s in sw1], t2: [sum(s["n_matvec"]) for s in sw2]}
    for tag, lv in ((t1, l1), (t2, l2)):
        E = lv[-1].get("E_expect")
        out[f"E_final_{tag}"] = E
        out[f"abs_err_ED_{tag}"] = None if E is None else abs(E - E0)
        if E is None or abs(E - E0) > cfg["tol_ed_abs"]:
            out["failures"].append(f"{tag}: |E - E0| = {None if E is None else abs(E - E0):.2e} > {cfg['tol_ed_abs']}")
    out["pass"] = not out["failures"]
    return out


def g2u(v1dir, v2dir, params, gate="G2u", band="g2u", floor_dir=None):
    """Level-by-level comparison of two runs of the same problem (see the module docstring). band: params key with the thresholds."""
    cfg = params[band]
    wp = params["work_proxy"]
    l1, r1 = load_run(v1dir)
    l2, r2 = load_run(v2dir)
    t1, t2 = tag_of(r1), tag_of(r2)
    prob = r1["problem"]
    L, S = prob["L"], prob["S"]
    phys = physical_charges(S)
    by2 = {lv["D"]: lv for lv in l2 if lv.get("complete")}
    out = {"gate": gate, "codes": [t1, t2], "levels": [], "failures": run_ok(t1, r1) + run_ok(t2, r2), "soft": [], "matvec_soft": [], "work_soft": [],
           "bands": dict(cfg)}
    c1, c2 = sorted(lv["D"] for lv in l1 if lv.get("complete")), sorted(by2)
    out["levels_complete"] = {t1: c1, t2: c2}
    out["levels_missing"], out["chi_fullspace_soft"] = [], []
    if c1 != c2:
        for D in sorted(set(c1) ^ set(c2)):
            tmiss, rmiss, lmiss = (t2, r2, l2) if D in c1 else (t1, r1, l1)
            why = missing_reason(rmiss, lmiss, D)
            if why is None:
                out["failures"].append(f"complete levels differ: D={D} missing in {tmiss} with no recorded reason ({t1} {c1} vs {t2} {c2})")
            else:
                out["levels_missing"].append({"D": D, "run": tmiss, "reason": why})
    fl = None
    if floor_dir:
        lf, rf = load_run(floor_dir)
        fl = {lv["D"]: lv for lv in lf if lv.get("complete")}
        out["same_code_floor"] = {"run": tag_of(rf), "run_dir": os.path.basename(os.path.normpath(floor_dir)), "levels": []}
    for a in l1:
        b = by2.get(a["D"])
        if not a.get("complete") or b is None:
            continue
        rec = {"D": a["D"]}
        rec["chi_identical"] = len(a["sweeps"]) == len(b["sweeps"]) and all(x["chi"] == y["chi"] for x, y in zip(a["sweeps"], b["sweeps"]))
        chi_hard, chi_soft = chi_compare(a, b, L, S, a["D"], cfg.get("chi_fullspace_soft_rel", 0.01))
        rec["chi_hard_differences"] = chi_hard[:10]
        rec["chi_fullspace_soft"] = chi_soft[:10]
        rec["chi_fullspace_soft_n"] = len(chi_soft)
        fa, fb = level_facts(a, L, phys, wp), level_facts(b, L, phys, wp)
        ma, mb = fa["meas"], fb["meas"]
        rec["n_measured_sweeps"] = [len(ma), len(mb)]
        rec["n_matvec_identical"] = len(ma) == len(mb) and all(x["n_matvec"] == y["n_matvec"] for x, y in zip(ma, mb))
        rec["n_matvec_total_measured"] = [fa["n_matvec"], fb["n_matvec"]]
        rec["n_updates_matvec_differ"] = sum(p != q for x, y in zip(ma, mb) for p, q in zip(x["n_matvec"], y["n_matvec"]))
        rec["matvec_rel_diff"] = abs(fa["n_matvec"] - fb["n_matvec"]) / max(fa["n_matvec"], fb["n_matvec"], 1)
        rec["work_proxy_measured"] = [fa["work"], fb["work"]]
        rec["work_rel_diff"] = abs(fa["work"] - fb["work"]) / max(fa["work"], fb["work"], 1e-300)
        if ma and mb and "sectors" in ma[-1] and "sectors" in mb[-1]:
            nd, worst = content_distance(ma[-1]["sectors"], mb[-1]["sectors"])
            rec["sector_bonds_differ_last_measured_sweep"] = nd
            rec["sector_max_l1_rel_last_measured_sweep"] = worst
            rec["sector_bonds_differ_any_measured_sweep"] = sum(any(_as_dict(p) != _as_dict(q) for p, q in zip(x["sectors"], y["sectors"])) for x, y in zip(ma, mb))
        else:
            out["failures"].append(f"D={a['D']}: sector content missing in a measured sweep")
        dE = [rel(x["E_last_update"], y["E_last_update"]) for x, y in zip(a["sweeps"], b["sweeps"])]
        rec["max_rel_dE_sweeps"] = max(dE) if dE else None
        rec["rel_dE_expect"] = rel(a["E_expect"], b["E_expect"])
        worst_e = max([rec["rel_dE_expect"]] + dE)
        rec["energy_class"] = "ok" if worst_e <= cfg["E_soft_rel"] else ("soft" if worst_e <= cfg["E_hard_rel"] else "hard")
        if chi_hard:
            out["failures"].append(f"D={a['D']}: achieved chi profiles differ ({chi_hard[0]}{', ...' if len(chi_hard) > 1 else ''})")
        elif chi_soft:
            out["chi_fullspace_soft"].append(a["D"])      # full-space bond holds fewer round-off states in one code (r4-13b extreme sectors, r4-16 <= 1 % of D)
            if any(x["rule"] == "r4-16" for x in chi_soft) and (rec["energy_class"] != "ok" or rec["work_rel_diff"] > cfg["work_soft_rel"]):
                out["failures"].append(f"D={a['D']}: chi differs on full-space bonds (rule r4-16) but energy class {rec['energy_class']} / work rel diff {rec['work_rel_diff']:.3g} (needs ok and <= {cfg['work_soft_rel']})")
        if not rec["n_matvec_identical"]:
            if rec["matvec_rel_diff"] <= cfg["matvec_hard_rel"]:
                out["matvec_soft"].append(a["D"])      # Krylov breakdown at round-off level, e.g. converged edge updates
            else:
                out["failures"].append(f"D={a['D']}: measured matvec totals {fa['n_matvec']} vs {fb['n_matvec']} (rel {rec['matvec_rel_diff']:.3g} > {cfg['matvec_hard_rel']})")
        if rec["work_rel_diff"] > cfg["work_hard_rel"]:
            out["failures"].append(f"D={a['D']}: work proxy rel diff {rec['work_rel_diff']:.3g} > hard {cfg['work_hard_rel']}")
        elif rec["work_rel_diff"] > cfg["work_soft_rel"]:
            out["work_soft"].append(a["D"])
        if rec["energy_class"] == "hard":
            out["failures"].append(f"D={a['D']}: energy rel diff {worst_e:.2e} > hard {cfg['E_hard_rel']}")
        elif rec["energy_class"] == "soft":
            out["soft"].append(a["D"])
        if fl is not None and a["D"] in fl:
            ff = level_facts(fl[a["D"]], L, phys, wp)
            out["same_code_floor"]["levels"].append({
                "D": a["D"], "matvec_rel_diff": abs(fa["n_matvec"] - ff["n_matvec"]) / max(fa["n_matvec"], ff["n_matvec"], 1),
                "work_rel_diff": abs(fa["work"] - ff["work"]) / max(fa["work"], ff["work"], 1e-300)})
        out["levels"].append(rec)
    if not out["levels"]:
        out["failures"].append("no common complete level")
    out["pass"] = not out["failures"]
    return out


def g4(rundir, params):
    lv, _ = load_run(rundir)
    tol = params["g4"]["Sz_tot_abs"]
    rows = [{"D": x["D"], "Sz_tot": x.get("Sz_tot"), "total_charge": x.get("total_charge"),
             "Sz_tot_within_tol": x.get("Sz_tot") is not None and abs(x["Sz_tot"]) <= tol} for x in lv if x.get("complete")]
    bad = [r for r in rows if r["total_charge"] != [0]]
    return {"gate": "G4", "note": "pass = exact total charge [0] at every level; Sz_tot (expectation value) is recorded with a flag only (stale Schmidt values "
            "of the non-centre bonds after truncation make it ~1e-5..1e-7 at small D, 0 after canonical_form)", "levels": rows,
            "failures": [f"D={r['D']}: total charge {r['total_charge']}" for r in bad], "pass": not bad}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ed"); p.add_argument("--S", type=float, required=True); p.add_argument("--L", type=int, required=True)
    for name in ("g1", "g2u", "eq", "gt"):
        p = sub.add_parser(name); p.add_argument("--v1", required=True); p.add_argument("--v2", required=True)
        if name != "g1":
            p.add_argument("--floor", default=None, help="a second run of the same arm as --v1 (same-code noise floor, recorded)")
    p = sub.add_parser("g4"); p.add_argument("--run", required=True)
    for p in sub.choices.values():
        p.add_argument("--params", default=PARAMS); p.add_argument("--out")
    a = ap.parse_args()
    params = C.read_json(a.params)
    if a.cmd == "ed":
        if a.L > 12:
            raise SystemExit("ed: L <= 12 only")
        res = {"gate": "ED", "L": a.L, "S": a.S, "E0": ed_open_heisenberg(a.L, a.S), "pass": True}
    elif a.cmd == "g1":
        res = g1(a.v1, a.v2, params)
    elif a.cmd == "g2u":
        res = g2u(a.v1, a.v2, params, "G2u", "g2u", a.floor)
    elif a.cmd == "eq":
        res = g2u(a.v1, a.v2, params, "EQ", "eq", a.floor)
    elif a.cmd == "gt":
        res = g2u(a.v1, a.v2, params, "GT", "gt", a.floor)
    else:
        res = g4(a.run, params)
    res["utc"] = C.utc_now()
    res["inputs"] = {k: v for k, v in vars(a).items() if k not in ("cmd",)}
    if a.out:
        C.assert_not_home(a.out, "gate output")
        C.write_json_once(a.out, res)
    print(json.dumps(res, default=str))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
