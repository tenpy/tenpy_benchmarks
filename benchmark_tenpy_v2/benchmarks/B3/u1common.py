"""u1common.py: helpers shared by the round-4 adapters (pure Python, no tenpy import): sector-content normalisation.

Sector content of a bond = {q: multiplicity} with q = 2*Sz of the LEFT part of the chain (additive along the chain). Codes label bond sectors with
their own sign convention (v1: charges of the outgoing leg; v2: dual legs, the label is minus the left charge), so the sign is fixed per code and
process from the initial Neel product state, whose bond b carries exactly one sector, the sum of the first b site charges (`expected_neel_charges`).
"""


def expected_neel_charges(L, two_sz_up, two_sz_down):
    """2*Sz of the left part at bonds 1..L-1 for the Neel state (even sites up): the exact label the normalised content must show."""
    out, q = [], 0
    for i in range(L - 1):
        q += two_sz_up if i % 2 == 0 else two_sz_down
        out.append(q)
    return out


def fix_sign(raw_initial, expected):
    """raw_initial: list over bonds of {q_raw: mult} of the Neel state; -> +1 or -1 such that sign * q_raw == expected on every bond, else raise."""
    for sign in (1, -1):
        if all(len(c) == 1 and list(c)[0] * sign == e and list(c.values())[0] == 1 for c, e in zip(raw_initial, expected)):
            return sign
    raise ValueError(f"cannot map the initial sector labels {raw_initial} to the expected left charges {expected} with a global sign")


def normalise(raw_bonds, sign):
    """list over bonds of {q_raw: mult} -> list over bonds of sorted [[q, mult], ...] (JSON-able, sign applied)."""
    return [sorted([[int(sign * q), int(m)] for q, m in c.items()]) for c in raw_bonds]


def mpo_leg_content(counts):
    """{q: mult} -> sorted [[q, mult], ...]"""
    return sorted([[int(q), int(m)] for q, m in counts.items()])
