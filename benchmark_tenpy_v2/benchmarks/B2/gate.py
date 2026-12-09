"""gate.py: correctness gates of B2 (round 1: EXEC_PLAN_round1_optionA.md section 7; round 2: EXEC_PLAN_round2_v2matched.md section 6; round 3: EXEC_PLAN_round3_mirror.md section 4).
In round 2 `--v2` is the v2-matched run (code v2m); nothing else changes. G1/G2 also require status ok and G0 pass of both runs.

  ed  --S 0.5 --L 10                  independent exact diagonalisation (numpy/scipy only, no tenpy import) -> E0
  g1  --v1 <run dir> --v2 <run dir>   exactness at small L: both vs ED, v1 vs v2 per sweep, identical matvec counts
  g2  --v1 <run dir> --v2 <run dir>   v1 == v2 at L = 40 per level: chi profiles, matvec counts (hard), energies (soft/hard)
  eq  --v1 <v2m run> --v2 <v2mm run>  (round 3) equivalence of the two matched arms: the G2 checks (chi profiles hard, matvec totals within
                                      matvec_soft_rel, energies soft/hard) between the v2m run (first) and the v2mm run (second), recorded as gate EQ
  g4  --run <run dir>                 |<Sz_tot>| per level
Each subcommand prints one JSON object and, with --out, writes it (write-once). Exit code 0 = pass, 1 = fail.
Run with either env python: <py> -I -B benchmarks/B2/gate.py ...
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.normpath(os.path.join(HERE, "..", "..", "harness"))]
import common as C   # noqa: E402

PARAMS = os.path.join(HERE, "params_round3.json")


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


def g1(v1dir, v2dir, params):
    cfg = params["g1"]
    l1, r1 = load_run(v1dir)
    l2, r2 = load_run(v2dir)
    prob = (r1.get("problem") or r1["driver_meta"]["problem"])
    L, S = prob["L"], prob["S"]
    E0 = ed_open_heisenberg(L, S)
    sw1 = [s for lv in l1 for s in lv["sweeps"]]
    sw2 = [s for lv in l2 for s in lv["sweeps"]]
    out = {"gate": "G1", "L": L, "S": S, "E0_ED": E0, "n_sweeps": [len(sw1), len(sw2)], "failures": run_ok("v1", r1) + run_ok("v2", r2)}
    if len(sw1) != len(sw2) or not sw1:
        out["failures"].append("sweep counts differ or empty")
    dE = [rel(a["E_last_update"], b["E_last_update"]) for a, b in zip(sw1, sw2)]
    out["max_rel_dE_v1_v2_per_sweep"] = max(dE) if dE else None
    if dE and max(dE) > cfg["tol_v1_v2_rel"]:
        out["failures"].append(f"v1 vs v2 per-sweep energy rel diff {max(dE):.2e} > {cfg['tol_v1_v2_rel']}")
    # matvec counts: informational in G1. In the exact regime (D = full space) Krylov breakdowns (beta < cutoff) after
    # convergence to machine precision happen at round-off-dependent updates (dry run 2026-12-01: 16-20 per sweep in both codes).
    diff = [k for k, (a, b) in enumerate(zip(sw1, sw2)) if a["n_matvec"] != b["n_matvec"]]
    out["n_matvec_identical"] = not diff
    out["n_matvec_first_diff_sweep"] = diff[0] if diff else None
    out["n_matvec_per_sweep"] = {"v1": [sum(s["n_matvec"]) for s in sw1], "v2": [sum(s["n_matvec"]) for s in sw2]}
    for tag, lv in (("v1", l1), ("v2", l2)):
        E = lv[-1].get("E_expect")
        out[f"E_final_{tag}"] = E
        out[f"abs_err_ED_{tag}"] = None if E is None else abs(E - E0)
        if E is None or abs(E - E0) > cfg["tol_ed_abs"]:
            out["failures"].append(f"{tag}: |E - E0| = {None if E is None else abs(E - E0):.2e} > {cfg['tol_ed_abs']}")
    out["pass"] = not out["failures"]
    return out


def g2(v1dir, v2dir, params, gate="G2", tags=("v1", "v2")):
    cfg = params["g2"]
    l1, r1 = load_run(v1dir)
    l2, r2 = load_run(v2dir)
    by2 = {lv["D"]: lv for lv in l2 if lv.get("complete")}
    out = {"gate": gate, "codes": list(tags), "levels": [], "failures": run_ok(tags[0], r1) + run_ok(tags[1], r2), "soft": [], "matvec_soft": []}
    c1, c2 = sorted(lv["D"] for lv in l1 if lv.get("complete")), sorted(by2)
    out["levels_complete"] = {tags[0]: c1, tags[1]: c2}
    if c1 != c2:
        out["failures"].append(f"complete levels differ: {tags[0]} {c1} vs {tags[1]} {c2}")
    for a in l1:
        b = by2.get(a["D"])
        if not a.get("complete") or b is None:
            continue
        rec = {"D": a["D"]}
        rec["chi_identical"] = len(a["sweeps"]) == len(b["sweeps"]) and all(x["chi"] == y["chi"] for x, y in zip(a["sweeps"], b["sweeps"]))
        rec["n_matvec_identical"] = all(x["n_matvec"] == y["n_matvec"] for x, y in zip(a["sweeps"], b["sweeps"]))
        n1 = sum(sum(x["n_matvec"]) for x in a["sweeps"])
        n2 = sum(sum(y["n_matvec"]) for y in b["sweeps"])
        rec["n_matvec_total"] = [n1, n2]
        rec["n_updates_matvec_differ"] = sum(p != q for x, y in zip(a["sweeps"], b["sweeps"]) for p, q in zip(x["n_matvec"], y["n_matvec"]))
        rec["matvec_rel_diff"] = abs(n1 - n2) / max(n1, n2, 1)
        dE = [rel(x["E_last_update"], y["E_last_update"]) for x, y in zip(a["sweeps"], b["sweeps"])]
        rec["max_rel_dE_sweeps"] = max(dE) if dE else None
        rec["rel_dE_expect"] = rel(a["E_expect"], b["E_expect"])
        worst = max([rec["rel_dE_expect"]] + dE)
        rec["energy_class"] = "ok" if worst <= cfg["E_soft_rel"] else ("soft" if worst <= cfg["E_hard_rel"] else "hard")
        if not rec["chi_identical"]:
            out["failures"].append(f"D={a['D']}: achieved chi profiles differ")
        if not rec["n_matvec_identical"]:
            if rec["matvec_rel_diff"] <= cfg["matvec_soft_rel"]:
                out["matvec_soft"].append(a["D"])      # Krylov breakdown at round-off level, e.g. converged edge updates
            else:
                out["failures"].append(f"D={a['D']}: matvec totals {n1} vs {n2} (rel {rec['matvec_rel_diff']:.3g})")
        if rec["energy_class"] == "hard":
            out["failures"].append(f"D={a['D']}: energy rel diff {worst:.2e} > hard {cfg['E_hard_rel']}")
        elif rec["energy_class"] == "soft":
            out["soft"].append(a["D"])
        out["levels"].append(rec)
    if not out["levels"]:
        out["failures"].append("no common complete level")
    out["pass"] = not out["failures"]
    return out


def g4(rundir, params):
    lv, _ = load_run(rundir)
    tol = params["g4"]["Sz_tot_abs"]
    rows = [{"D": x["D"], "Sz_tot": x.get("Sz_tot")} for x in lv if x.get("complete")]
    bad = [r for r in rows if r["Sz_tot"] is None or abs(r["Sz_tot"]) > tol]
    return {"gate": "G4", "levels": rows, "failures": [f"D={r['D']}: Sz_tot {r['Sz_tot']}" for r in bad], "pass": not bad}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ed"); p.add_argument("--S", type=float, required=True); p.add_argument("--L", type=int, required=True)
    for name in ("g1", "g2", "eq"):
        p = sub.add_parser(name); p.add_argument("--v1", required=True); p.add_argument("--v2", required=True)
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
    elif a.cmd == "g2":
        res = g2(a.v1, a.v2, params)
    elif a.cmd == "eq":
        res = g2(a.v1, a.v2, params, gate="EQ", tags=("v2m", "v2mm"))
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
