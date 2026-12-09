"""make_matrices_d2048.py: writes matrix_r4d2048_{smoke,s1,s2}.json (add-on B3.r4U1.D2048 / B6.r4U1T.D2048, U(1) finite DMRG to D = 2048).

BENCH_PLAN_round4_D2048_addon (local plan, not published). Data only: no harness / driver / gate change.
Ladder 16..2048 for every (code, S) via `ladder_by_code`; the matrix `ladder` stays a name (dry runs keep the dry ladder).
Night 1 (s1x, N = 1): S=1/2 v1u,v2a,v2f; S=1 v1u,v2a (v2f S=1 out). Night 2 (s2x, S=1/2): v1u,v2a at N 1,4,8,16, v2f at N 1,4 only.
Smoke (smx, daytime, N = 1, n = 1): v2a S=1/2, v2f S=1/2, v2a S=1.
Run: python3 -I -B benchmarks/B3/make_matrices_d2048.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
LADDER = "16,32,64,128,256,512,1024,2048"
O = {1: ["v1u", "v2a", "v2f"], 2: ["v2a", "v2f", "v1u"], 3: ["v2f", "v1u", "v2a"]}      # cyclic Latin square of round 4
# timeouts (s) = 3.5 x upper run projection, <= 90 min (plan 2.2, r4D-6); worst N = 1
TIMEOUT = {"v1u": {"0.5": 1800, "1.0": 5400}, "v2a": {"0.5": 2400, "1.0": 5400}, "v2f": {"0.5": 4500}}
LADDER_BY_CODE = {c: {S: LADDER for S in TIMEOUT[c]} for c in TIMEOUT}
G1 = [(0.5, 10, 32), (1.0, 6, 27)]


def preflight(only_half=False):
    out = []
    for S, L, D in G1:
        if only_half and S != 0.5:
            continue
        for code in ("v1u", "v2a", "v2f"):
            out.append({"arm": "g1", "code": code, "S": S, "N": 1, "profile": "g1", "L": L, "D": D, "n_sweeps": 30,
                        "timeout_s": 900 if code == "v2f" else 600})
    return out


def common(stage, pre):
    return {"schema": "b3-matrix/1", "note": "", "preflight": pre, "common_timeout_s": TIMEOUT, "extra": [], "reruns": {"max_sets": 2},
            "dry": {"rounds": 1, "timeout_s": 300, "profile": "dry", "rerun_force_pairs": 1}, "stage": stage,
            "ladder": "common" if stage == "s1x" else "stage2", "ladder_by_code": LADDER_BY_CODE}


# ---------------- night 1: 3 rounds x (S=1/2 block of 3 arms + S=1 block of 2 arms), N = 1
s1 = common("s1x", preflight())
s1["note"] = ("Run matrix of B3.r4U1.D2048 (night 1, single core N = 1): ladder 16..2048 (`ladder_by_code`), S=1/2 v1u,v2a,v2f and S=1 v1u,v2a (v2f S=1 out). "
              "Same Latin-square orders and S-block alternation as matrix_round4_s1.json (S=1 orders = round-4 orders without v2f). Timeouts = 3.5 x upper projection (r4D-6).")
rounds = []
for first, orders in (((0.5, 1.0), (1, 2)), ((1.0, 0.5), (3, 2)), ((0.5, 1.0), (3, 1))):
    rnd = []
    for S, o in zip(first, orders):
        rnd += [[c, S, 1] for c in O[o] if not (S == 1.0 and c == "v2f")]
    rounds.append(rnd)
s1["rounds"] = rounds

# ---------------- night 2: 3 rounds x 4 N blocks, S = 1/2; v2f only at N = 1, 4
NS = [1, 4, 8, 16]
N_ORDER = {1: [1, 4, 8, 16], 2: [16, 8, 4, 1], 3: [4, 16, 1, 8]}
s2 = common("s2x", preflight(only_half=True))
s2["note"] = ("Run matrix of B6.r4U1T.D2048 (night 2, thread scaling, S=1/2, N in {1,4,8,16}, ladder 16..2048): v1u, v2a at every N, v2f at N = 1, 4 only. "
              "N order R1 1,4,8,16 / R2 16,8,4,1 / R3 4,16,1,8 as round 4; arm order inside a block from the round-4 Latin square (v2f removed at N = 8, 16). "
              "Night-2 cap rule (r4D-2): drop v2f N = 4 (new matrix + step A) if night 1 gives v2f S=1/2 D=2048 sweep median > 300 s or any v2f run > 40 min.")
rounds = []
for r in (1, 2, 3):
    rnd = []
    for N in N_ORDER[r]:
        o = (r - 1 + NS.index(N)) % 3 + 1
        rnd += [[c, 0.5, N] for c in O[o] if not (c == "v2f" and N in (8, 16))]
    rounds.append(rnd)
s2["rounds"] = rounds

# ---------------- smoke (daytime, N = 1, n = 1): does the 2048 level run, times and RAM in band
sm = common("smx", [])
sm["note"] = ("Smoke of B3.r4U1.D2048 (daytime, N = 1, n = 1, no G1, no reruns): v2a S=1/2, v2f S=1/2, v2a S=1, ladder 16..2048. Go rule (plan 4): every run reaches 2048 "
              "without skipped_mem_predict; run wall <= 1.5 x upper projection (per-code projections from the local plan); VmHWM <= 2 x central. Not for the analysis of night 1.")
sm["rounds"] = [[["v2a", 0.5, 1], ["v2f", 0.5, 1], ["v2a", 1.0, 1]]]
sm["reruns"] = {"max_sets": 0}
sm["ladder"] = "common"

for name, m in (("matrix_r4d2048_smoke.json", sm), ("matrix_r4d2048_s1.json", s1), ("matrix_r4d2048_s2.json", s2)):
    with open(os.path.join(HERE, name), "w") as f:
        json.dump(m, f, indent=1)
        f.write("\n")
    print("wrote", name, [len(r) for r in m["rounds"]], "runs per round")
