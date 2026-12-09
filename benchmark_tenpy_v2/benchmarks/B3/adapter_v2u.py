"""adapter_v2u.py: arms v2a / v2f = tenpy v2 @ PIN with `conserve='Sz'` (U(1), charge `2*Sz`) and `symmetry_backend` 'abelian' / 'fusion_tree',
block backend numpy, MATCHED (F1 v1 contraction order + F2 float64 MPO) like rounds 2-3 (round 4, BENCH_PLAN_round4_U1 section 1).

Subclass of the round-2 matched adapter (benchmarks/B2/adapter_v2m.py, unchanged; it brings F1, F2 and their enforced G0 checks, G0 after the first
sweep and after every level). The only change to the model is the options of `SpinChain` (`conserve`, `symmetry_backend`, `block_backend`): the
parent's `make_model` builds the model through `self.SpinChain({...conserve=None, symmetry_backend='no_symmetry'...})`; here `self.SpinChain` is a thin
wrapper that overrides exactly those keys with the arm's values, everything else (F2 cast, installation of the float64 MPO, identity checks) is the parent's.
The result is verified afterwards (`u1_checks`, G0u): resolved symmetry `U(1) ("2*Sz")`, resolved backend class (AbelianBackend / FusionTreeBackend),
MPO bulk w = 5 with its virtual-leg charges, initial MPS total charge 0.
"""
import numpy as np

from adapter_v2m import Adapter as _V2MAdapter
import u1common as U


class Adapter(_V2MAdapter):
    code = "tenpy-v2-matched-u1"
    ARM = "v2-matched-u1"

    def configure(self, params, arm):
        self.arm = arm
        self.arm_params = params["arms"][arm]
        self.neel_sign = None
        self.ARM = f"v2-matched-u1-{self.arm_params['symmetry_backend']}"

    def import_code(self):
        t = super().import_code()
        real = self.SpinChain
        ap = self.arm_params

        def spinchain(opts):
            return real(dict(opts, conserve=ap["conserve"], symmetry_backend=ap["symmetry_backend"], block_backend=ap["block_backend"]))
        self.SpinChain = spinchain
        return t

    def code_info(self):
        info = super().code_info()
        ap = self.arm_params
        info.update({"symmetry_requested": f"conserve={ap['conserve']!r}", "symmetry_backend": ap["symmetry_backend"],
                     "block_backend": ap["block_backend"], "arm": self.ARM})
        return info

    def total_charge(self, psi):
        """Exact total charge of the MPS (list of ints; [0] = sector Sz_tot = 0)."""
        tc = psi.get_total_charge()
        return [int(x) for x in np.asarray(getattr(tc, "coords", tc)).reshape(-1)] if tc is not None else None

    # ------------------------------------------------------------------ sector content
    @staticmethod
    def _leg_counts(leg):
        sec = np.asarray(leg.sector_decomposition).reshape(len(leg.multiplicities), -1)[:, 0]
        return {int(q): int(m) for q, m in zip(sec, np.asarray(leg.multiplicities))}

    def _raw_bond(self, psi, b):
        return self._leg_counts(psi.get_B(b - 1, form=None).get_leg("vR"))

    def _raw_bonds(self, psi):
        return [self._raw_bond(psi, b) for b in range(1, psi.L)]

    def calibrate_sign(self, psi, L, two_sz):
        raw = self._raw_bonds(psi)
        self.neel_sign = U.fix_sign(raw, U.expected_neel_charges(L, two_sz[0], two_sz[1]))
        return {"sign": self.neel_sign, "raw_initial": raw}

    def sector_content(self, psi):
        return U.normalise(self._raw_bonds(psi), self.neel_sign)

    # ------------------------------------------------------------------ G0u extras
    def u1_checks(self, M, psi, mpo, L):
        H = M.H_MPO
        W = H.get_W(1)
        tc = psi.get_total_charge()
        tc_list = self.total_charge(psi)
        facts = {"symmetry": str(psi.symmetry), "backend_class": type(W.backend).__name__, "total_charge": tc_list,
                 "total_charge_repr": str(tc)}
        legs = {}
        for i in (1, H.L // 2):
            fl = H.get_W(i).get_leg("wL")
            counts = {}
            for f in getattr(fl, "flat_legs", [fl]):
                for q, m in self._leg_counts(f).items():
                    counts[q] = counts.get(q, 0) + m
            legs[f"wL@{i}"] = U.mpo_leg_content(counts)
        facts["mpo_virtual_leg_charges"] = legs
        facts["mpo_bulk_w"] = sorted({int(c) for c in H.chi[1:-1]})
        want = self.arm_params["resolved_backend_class"]
        fails = []
        if "U(1)" not in facts["symmetry"] or "2*Sz" not in facts["symmetry"]:
            fails.append(f"resolved symmetry {facts['symmetry']} is not U(1) \"2*Sz\"")
        if facts["backend_class"] != want:
            fails.append(f"resolved backend class {facts['backend_class']} != {want}")
        if tc_list != [0]:
            fails.append(f"initial MPS total charge {tc_list} != [0]")
        if facts["mpo_bulk_w"] != [5]:
            fails.append(f"MPO bulk w {facts['mpo_bulk_w']} != [5]")
        return facts, fails
