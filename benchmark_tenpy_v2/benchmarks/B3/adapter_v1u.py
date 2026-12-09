"""adapter_v1u.py: arm v1u = tenpy v1.1.1 with U(1) (`conserve='Sz'`, charge `2*Sz`) behind the code-agnostic driver interface (round 4, BENCH_PLAN_round4_U1 section 1).

Subclass of the round-1 v1 adapter (benchmarks/B2/adapter_v1.py, unchanged): same engine, same effective H, same expectation/energy helpers. Differences:
  - `make_model` uses `conserve = params['arms']['v1u']['conserve']` (= 'Sz'; v1 spin models have no `conserve='N'`); everything else (sort_charge=True, sort_mpo_legs=False) is v1's default;
  - `sector_content(psi)` and `u1_checks(...)` (G0u): resolved ChargeInfo, MPO bulk w = 5 with virtual-leg charges, initial MPS total charge 0, sector content per bond.
Nothing here changes what the code computes.
"""
import numpy as np

from adapter_v1 import Adapter as _V1Adapter
import u1common as U

ARM = "v1u"


class Adapter(_V1Adapter):
    code = "tenpy-v1-u1"

    def configure(self, params, arm):
        self.arm = arm
        self.arm_params = params["arms"][arm]
        self.conserve = self.arm_params["conserve"]
        self.neel_sign = None

    def code_info(self):
        info = super().code_info()
        info.update({"arm": ARM, "symmetry_requested": f"conserve={self.conserve!r}", "symmetry_resolved": None,
                     "symmetry_backend": "n/a (np_conserved)", "block_backend": "n/a"})
        return info

    def make_model(self, L, S, couplings):
        return self.SpinChain(dict(L=L, S=S, bc_MPS="finite", conserve=self.conserve, **couplings))

    def total_charge(self, psi):
        """Exact total charge of the MPS (list of ints; [0] = sector Sz_tot = 0)."""
        return [int(x) for x in psi.get_total_charge()]

    # ------------------------------------------------------------------ sector content
    def _raw_bond(self, psi, b):
        """{raw charge: multiplicity} of the bond b (between site b-1 and b), read from the stored B tensor (no form change, no contraction)."""
        leg = psi.get_B(b - 1, form=None).get_leg("vR")
        q = np.asarray(leg.to_qflat()).reshape(len(np.asarray(leg.to_qflat())), -1)[:, 0]
        vals, cnt = np.unique(q, return_counts=True)
        return {int(v): int(c) for v, c in zip(vals, cnt)}

    def _raw_bonds(self, psi):
        return [self._raw_bond(psi, b) for b in range(1, psi.L)]

    def calibrate_sign(self, psi, L, two_sz):
        """Call once with the initial Neel state (two_sz = (2*Sz up, 2*Sz down) of the site)."""
        raw = self._raw_bonds(psi)
        self.neel_sign = U.fix_sign(raw, U.expected_neel_charges(L, two_sz[0], two_sz[1]))
        return {"sign": self.neel_sign, "raw_initial": raw}

    def sector_content(self, psi):
        """-> list over bonds 1..L-1 of sorted [[q, mult], ...] (q = 2*Sz of the left part)."""
        return U.normalise(self._raw_bonds(psi), self.neel_sign)

    # ------------------------------------------------------------------ G0u extras
    def u1_checks(self, M, psi, mpo, L):
        """-> (facts, failures). Resolved symmetry, MPO virtual-leg charges, initial total charge, sector-content calibration."""
        ci = psi.chinfo
        facts = {"charge_names": list(ci.names), "charge_mod": [int(x) for x in ci.mod],
                 "symmetry": f"U(1) {ci.names[0]!r}" if len(ci.names) == 1 and int(ci.mod[0]) == 1 else str(ci),
                 "backend_class": "npc.Array (np_conserved)", "total_charge": [int(x) for x in psi.get_total_charge()]}
        H = M.H_MPO
        legs = {}
        for i in (1, H.L // 2):
            W = H.get_W(i)
            q = np.asarray(W.get_leg("wL").to_qflat()).reshape(-1)
            vals, cnt = np.unique(q, return_counts=True)
            legs[f"wL@{i}"] = U.mpo_leg_content({int(v): int(c) for v, c in zip(vals, cnt)})
        facts["mpo_virtual_leg_charges"] = legs
        facts["mpo_bulk_w"] = sorted({int(c) for c in H.chi[1:-1]})
        fails = []
        if facts["symmetry"] != "U(1) '2*Sz'":
            fails.append(f"resolved symmetry {facts['symmetry']} is not U(1) '2*Sz'")
        if facts["total_charge"] != [0]:
            fails.append(f"initial MPS total charge {facts['total_charge']} != [0]")
        if facts["mpo_bulk_w"] != [5]:
            fails.append(f"MPO bulk w {facts['mpo_bulk_w']} != [5]")
        return facts, fails
