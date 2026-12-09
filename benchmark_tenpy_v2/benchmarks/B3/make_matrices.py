"""make_matrices.py: writes matrix_round4_s1.json (stage 1, B3.r4U1, N = 1) and matrix_round4_s2.json (stage 2, B6.r4U1T, S = 1/2, N in {1,4,8,16}).

local plan BENCH_PLAN_round4_U1.md sections 2.1 and 3.3 (owner decisions 1-12 approved). FINAL (DEVIATIONS r4-12 (local log), after the Phase D calibration campaign):
timeouts per stage = 3.5 x the upper projection, <= 90 min; v2f S = 1 ladder 16 .. 128 (`ladder_by_code`) + one labelled extra run 16 .. 256 (n = 1) at the end of stage 1.
Run: python3 -I -B benchmarks/B3/make_matrices.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
O = {1: ["v1u", "v2a", "v2f"], 2: ["v2a", "v2f", "v1u"], 3: ["v2f", "v1u", "v2a"]}      # cyclic Latin square (round-3 scheme)
TIMEOUT_S1 = {"v1u": {"0.5": 900, "1.0": 1800}, "v2a": {"0.5": 1800, "1.0": 4500}, "v2f": {"0.5": 3600, "1.0": 5400}}     # stage 1 (s), r4-12
TIMEOUT_S2 = {"v1u": {"0.5": 1800}, "v2a": {"0.5": 3600}, "v2f": {"0.5": 5400}}                                         # stage 2 (S = 1/2, worst N), r4-12
LADDER_BY_CODE_S1 = {"v2f": {"1.0": "16,32,64,128"}}          # explicit ladder for one (code, S): v2f S = 1 capped at 128 (plan 2.2 cap rule, r4-12)
EXTRA_S1 = [{"arm": "extra", "code": "v2f", "S": 1.0, "N": 1, "ladder": "16,32,64,128,256", "timeout_s": 5400,
             "label": "cap-rule supplement: v2f S=1 D=16..256, n=1 (r4-12)"}]
G1 = [(0.5, 10, 32), (1.0, 6, 27)]


def preflight():
    out = []
    for S, L, D in G1:
        for code in ("v1u", "v2a", "v2f"):
            out.append({"arm": "g1", "code": code, "S": S, "N": 1, "profile": "g1", "L": L, "D": D, "n_sweeps": 30,
                        "timeout_s": 900 if code == "v2f" else 600})
    return out


def common(stage, timeout):
    return {"note": "", "preflight": preflight(), "common_timeout_s": timeout, "extra": [], "reruns": {"max_sets": 2},
            "dry": {"rounds": 1, "timeout_s": 300, "profile": "dry", "rerun_force_pairs": 1}, "stage": stage}


# ---------------- stage 1: 3 rounds x 2 blocks (S) x 3 arms, N = 1
s1 = common("s1", TIMEOUT_S1)
s1["schema"] = "b3-matrix/1"
s1["note"] = ("Run matrix of B3.r4U1 (stage 1, single core N = 1). Per round two (S) blocks of three arms adjacent in a cyclic Latin-square order "
              "(S=1/2: O1,O2,O3 in rounds 1-3; S=1: O2,O3,O1; S blocks alternate: 1/2 first, 1 first, 1/2 first). Ladder 16..1024 for both S. "
              "Timeouts provisional (Phase D).")
rounds = []
for r, (first, orders) in enumerate((((0.5, 1.0), (1, 2)), ((1.0, 0.5), (3, 2)), ((0.5, 1.0), (3, 1))), 1):
    rnd = []
    for S, o in zip(first, orders):
        rnd += [[c, S, 1] for c in O[o]]
    rounds.append(rnd)
s1["rounds"] = rounds
s1["ladder"] = "common"
s1["ladder_by_code"] = LADDER_BY_CODE_S1
s1["extra"] = EXTRA_S1

# ---------------- stage 2: 3 rounds x 4 blocks (N) x 3 arms, S = 1/2
NS = [1, 4, 8, 16]
N_ORDER = {1: [1, 4, 8, 16], 2: [16, 8, 4, 1], 3: [4, 16, 1, 8]}      # counterbalanced N order per round
s2 = common("s2", TIMEOUT_S2)
s2["schema"] = "b3-matrix/1"
s2["note"] = ("Run matrix of B6.r4U1T (stage 2, thread scaling, S = 1/2, N in {1,4,8,16}; N = 1 repeated inside stage 2). Per round four N blocks, "
              "N order R1: 1,4,8,16 / R2: 16,8,4,1 / R3: 4,16,1,8; inside a block the three arms in a Latin-square order that cycles with "
              "(round + position of N), so every arm takes every position once per N over the 3 rounds. Final timeouts per arm (S = 1/2, worst N) from Phase D (r4-12).")
s2["preflight"] = [e for e in preflight() if e["S"] == 0.5]      # G1 for the 3 arms at S = 1/2 only (S = 1 is covered by stage 1)
rounds = []
for r in (1, 2, 3):
    rnd = []
    for N in N_ORDER[r]:
        o = (r - 1 + NS.index(N)) % 3 + 1
        rnd += [[c, 0.5, N] for c in O[o]]
    rounds.append(rnd)
s2["rounds"] = rounds
s2["ladder"] = "stage2"
# ---------------- Phase D (T6, dev campaign in daytime, ~1.5 h machine): G1, smoke ladders D = 16..256 per arm and S at N = 1, S = 1/2 at N = 4, 8, 16
pd = common("pd", TIMEOUT_S1)
pd["schema"] = "b3-matrix/1"
pd["stage"] = "pd"
pd["note"] = ("Phase D matrix (T6): preflight G1 + ONE round: N = 1 blocks for S = 1/2 and S = 1 (ladder D = 16..256), then S = 1/2 at N = 4, 8, 16 (thread check, "
              "threading layer, GT vs the N = 1 run of the same round). Calibration only (n = 1): fixes the final matrices, timeouts and v2f caps (plan section 2.2). "
              "Start with --campaign-id C-<UTC>-b3r4U1-phaseD and no reruns.")
pd["rounds"] = [[[c, 0.5, 1] for c in O[1]] + [[c, 1.0, 1] for c in O[2]] + [[c, 0.5, N] for N in (4, 8, 16) for c in O[3]]]
pd["ladder"] = "smoke"
pd["common_timeout_s"] = {c: {"0.5": 1200, "1.0": 1800} for c in ("v1u", "v2a", "v2f")}
pd["reruns"] = {"max_sets": 0}
for name, m in (("matrix_round4_s1.json", s1), ("matrix_round4_s2.json", s2), ("matrix_round4_phaseD.json", pd)):
    with open(os.path.join(HERE, name), "w") as f:
        json.dump(m, f, indent=1)
        f.write("\n")
    print("wrote", name, len(m["rounds"]), "rounds x", len(m["rounds"][0]), "runs")
