"""make_params.py: writes params_round4.json from params_round3.json (round 4, B3.r4U1 / B6.r4U1T: U(1) finite DMRG).

Everything of the problem, engine, schedule, warm-up miniature, components and G1 cases is taken VERBATIM from params_round3.json
(rounds 1-3 engine settings); this script changes only what BENCH_PLAN_round4_U1 section 2/4 says:
  model.conserve / arms (U(1) = Sz), ladders to D = 1024 for both S, gate bands (g2 -> g2u, eq, gt incl. work proxy), dry ladders.
Run: python3 -I -B benchmarks/B3/make_params.py   (rewrites params_round4.json; the checked-in file is the source of truth for a campaign)
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
p = json.load(open(os.path.join(HERE, "..", "B2", "params_round3.json")))
p["schema"] = "b3-params/1"
p["plan"] = "B3.r4U1 (stage 1, single core) and B6.r4U1T (stage 2, threads); BENCH_PLAN_round4_U1.md, owner decisions 1-12 approved 2026-12-04"
p["note"] = ("Single source of truth for problem, engine options and sweep schedule of round 4 (U(1) finite DMRG: tenpy v1.1.1 `v1u`, tenpy v2 abelian "
             "`v2a`, tenpy v2 fusion tree `v2f`, v2 arms matched = F1 + F2). Model, engine, schedule, warm-up miniature, components and G1 cases are "
             "IDENTICAL to params_round3.json (rounds 1-3); differences: (1) `model.conserve = 'Sz'` and `arms` (U(1) selected per arm, plan section 1); "
             "(2) ladders: 16 .. 1024 for BOTH S (decision 3; with U(1) a S = 1 D = 1024 sweep is affordable); `stage2` = N threads on S = 1/2 only "
             "(decision 7); (3) gates: G2u / EQ / GT bands (plan section 4: chi per bond hard, matvec counts over the MEASURED sweeps <= 5 % hard (r4-13c; 3 % in the plan, widened after the Phase D calibration, not published), work proxy "
             "<= 1 % soft / <= 5 % hard, energies soft 1e-10 / hard 5e-7), sector-content and work-proxy definitions; (4) G4 tolerance 1e-10 (exact by "
             "symmetry). `degeneracy_tol = None` (decision 5): D stays fixed, which sector keeps the last states may differ (gated by the work proxy). "
             "Copied verbatim into every result.json. Do not edit for a campaign; a change is a new file + new campaign.")
p["model"]["conserve"] = "Sz"
p["model"]["sector_charge"] = "2*Sz"
p["model"]["sector_total"] = 0
p["arms"] = {
    "v1u": {"label": "tenpy v1.1.1 conserve='Sz' (np_conserved, sort_charge=True default)", "conserve": "Sz"},
    "v2a": {"label": "tenpy v2 conserve='Sz' symmetry_backend='abelian' block_backend='numpy', matched F1+F2", "conserve": "Sz",
            "symmetry_backend": "abelian", "block_backend": "numpy", "resolved_backend_class": "AbelianBackend"},
    "v2f": {"label": "tenpy v2 conserve='Sz' symmetry_backend='fusion_tree' block_backend='numpy', matched F1+F2", "conserve": "Sz",
            "symmetry_backend": "fusion_tree", "block_backend": "numpy", "resolved_backend_class": "FusionTreeBackend"},
}
lad = [16, 32, 64, 128, 256, 512, 1024]
p["ladders"] = {"common": {"0.5": list(lad), "1.0": list(lad)}, "stage2": {"0.5": list(lad)},
                "smoke": {"0.5": lad[:5], "1.0": lad[:5]}}      # Phase D (T6): D = 16 .. 256
p["g1"]["tol_ed_abs"] = 1e-9
p["g1"]["tol_v1_v2_rel"] = 1e-12
for k in ("g2",):
    p.pop(k, None)
band = {"E_soft_rel": 1e-10, "E_hard_rel": 5e-7, "matvec_soft_rel": 0.03, "matvec_hard_rel": 0.05,
        "work_soft_rel": 0.01, "work_hard_rel": 0.05, "chi_fullspace_soft_rel": 0.01}
p["g2u"] = dict(band)       # v1u-v2a, v1u-v2f (per (round, S, N) block and rerun set)
p["eq"] = dict(band)        # v2a-v2f (same library and algorithm; the probe gave bit-identical energies)
p["gt"] = dict(band)        # stage 2: run with N > 1 vs the N = 1 run of the same arm and round (threaded reductions change round-off)
p["g4"] = {"Sz_tot_abs": 1e-10, "note": "G4 passes iff the EXACT total charge of the MPS is [0] at every level; |<Sz_tot>| <= Sz_tot_abs is only a recorded flag (stale Schmidt values after truncation)"}
p["work_proxy"] = {
    "definition": ("per update k (sites i0,i0+1) with left/right bond sector contents mL (bond i0), mR (bond i0+2) taken at the END of the sweep: "
                   "blocks (qL,s0,s1,qR=qL+s0+s1) with qL in mL, qR in mR; matvec flops per block = 2 w mL mR (mL+mR) + 4 w^2 d mL mR "
                   "(block-level form of chi^3 d^2 w + chi^2 d^3 w^2, same for all arms); svd flops = sum over intermediate charge c of 4 r c min(r,c) with "
                   "r = sum_{qL+s0=c} mL, c = sum_{s1,qR=c+s1} mR; sweep proxy = sum_k n_matvec_k * matvec(i0_k) + svd(i0_k); level proxy = sum over the "
                   "measured sweeps of the level"),
    "w": 5, "svd_factor": 4,
    "sector_convention": "bond sectors are the 2*Sz of the LEFT part, sign fixed per code by the initial Neel state (v2 legs are dual)"}
p["skip_cost_exponent"] = {"v1u": 3, "v2a": 3, "v2f": 2, "note": "driver time-budget skip check (r4-15): projected time of the next level = n_sweeps * t_prev * (D / D_prev)^exponent * 1.25 + 30 s; "
                           "the Phase D calibration (not published) showed that v2f time per step grows much more weakly than D^3, so the plan's D^3 would skip D = 128 / 256 for v2f S = 1 at an unpredictable level"}
p["dry"]["ladders"] = {"0.5": [8, 16], "1.0": [8, 16]}
json.dump(p, open(os.path.join(HERE, "params_round4.json"), "w"), indent=1)
open(os.path.join(HERE, "params_round4.json"), "a").write("\n")
print("wrote params_round4.json")
