"""adapter_v2mm.py: arm v2mm = v2-matched (adapter_v2m: F1 explicit order + F2 float64 MPO) PLUS the mirror contraction order M1
(round 3, EXEC_PLAN_round3_mirror.md).

    M1  the explicit order of `TwoSiteH.matvec_diagram` is the MIRROR of v1's:
            'theta @ Rp, theta @ W1, theta @ W0, theta @ Lp'          (v1 / v2m: 'theta @ Lp, theta @ W0, theta @ W1, theta @ Rp')
        Same diagram (same network, same legs), same cost string `chi^2 d^3 w^2 + chi^3 d^2 w^1`, same result up to round-off.
        Origin: round-2 profiling notes (phase O of a profiling microbenchmark, not published, which builds exactly
        `TwoSiteH.op_diagram.add_tensor(tensor='theta[vL, p0, p1, vR]', extra_definition=..., extra_dims=..., order=<mirror>)`;
        there the mirror order agreed with the v1 order to round-off; it was expected to lower the matvec time ratio to v1 (profiling results not published),
        because the step "theta . W0" then gathers a size-5 axis no longer at stride 1.
        Here the mirrored diagram is installed the same way as F1 in adapter_v2m (class attribute `matvec_diagram` of a TwoSiteH
        subclass + engine subclass), see `Adapter.import_code`; verified against the pinned sources
        (tenpy v2 ff9e6c99 `mps_common.py:1327-1341`, lasyten 022e8da3 `PlanarDiagram`).

Recorded in every result.json: `v2_adaptations` = ["F1:explicit_order_v1", "F2:float64_mpo", "M1:mirror_order"] (the tag F1 keeps its
round-2 meaning "explicit order instead of the full-operator definition order"; M1 says WHICH explicit order), `order_arg` = the exact
order string, `contraction` (order tree, cost). G0 is enforced as for v2m (everything in adapter_v2m) plus: the order string is
exactly the mirror string, its tree differs from the F1 tree, the cost string equals that of the F1 order, max chi exponent <= 3.
Equivalence to v2m (matvec level, enforced): at every level, in the untimed level block, the mirror matvec of the central-bond theta is
compared with the matvec of an effective H built with the F1 order (`TwoSiteH_v1order`, same env, same theta): relative max difference
must be <= `EQUIV_TOL` (1e-12; round-off is ~1e-16) else the run is invalid (G0, driver exit 3). The per-run result (energies, chi, matvec
counts) is compared with v2m's by the campaign gate `eq` (gate.py).
"""
import numpy as np

from adapter_v2m import Adapter as _V2MAdapter, COST_EXPONENT, ORDER_V1, max_chi_exponent   # noqa: F401

ORDER_MIRROR = "theta @ Rp, theta @ W1, theta @ W0, theta @ Lp"
ADAPTATIONS = ["F1:explicit_order_v1", "F2:float64_mpo", "M1:mirror_order"]
EQUIV_TOL = 1e-12            # max|H_mirror theta - H_v1order theta| / max|H_v1order theta| at every level (round-off level is ~1e-16)


class Adapter(_V2MAdapter):
    code = "tenpy-v2-matched-mirror"
    ARM = "v2-matched-mirror"
    ADAPT = ADAPTATIONS
    ORDER = ORDER_MIRROR
    KEY = "mirror"
    EFFH_NAME = "TwoSiteH_mirror"
    ENGINE_NAME = "TwoSiteDMRGEngineV2MM"
    ORDER_NOTE = "mirror order: theta contracted with Rp first, Lp last"

    def import_code(self):
        t = super().import_code()
        shipped = self.mps_common.TwoSiteH
        # reference effective H with the F1 (v1) order: used only for the untimed equivalence check, never by the engine
        self.EffH_ref = self._make_effH(shipped, ORDER_V1, "TwoSiteH_v1order", type(self).__module__,
                                        "Reference for the v2mm equivalence check: the F1 (v1) order.")
        self._equiv = None
        return t

    # ------------------------------------------------------------------ G0
    @staticmethod
    def _same_network(a, b):
        """Same definition and tensors; same SET of open legs. (The order of `open_legs` of the evaluated result depends on the contraction
        order: the mirror order gives ['p0','p1','vR','vL']; TwoSiteH.matvec then permutes the legs back to theta's labels (a view).)"""
        return (all(str(getattr(a, k, None)) == str(getattr(b, k, None)) for k in ("definition", "tensors"))
                and sorted(map(str, getattr(a, "open_legs", []))) == sorted(map(str, getattr(b, "open_legs", []))))

    def _diagram_same_except_order(self):
        return self._same_network(self.mps_common.TwoSiteH.matvec_diagram, self.EffH.matvec_diagram)

    def g0_enforced(self, eng, M, mpo, cinfo, psi):
        facts, fails = super().g0_enforced(eng, M, mpo, cinfo, psi)
        ref = self.EffH_ref.matvec_diagram
        mir = self.EffH.matvec_diagram
        shipped = self.mps_common.TwoSiteH.matvec_diagram
        same_cost = str(getattr(mir, "contraction_cost", None)) == str(getattr(ref, "contraction_cost", None))
        tree_differs = str(getattr(mir, "order", None)) != str(getattr(ref, "order", None))
        ref_same_except_order = self._same_network(mir, ref)
        order_ok = self.ORDER == "theta @ Rp, theta @ W1, theta @ W0, theta @ Lp" and cinfo.get("order_arg") == self.ORDER
        extra = {"order_arg": self.ORDER, "order_is_exact_mirror": order_ok, "mirror_cost_equals_v1order_cost": same_cost,
                 "mirror_order_tree_differs_from_v1order": tree_differs, "mirror_diagram_same_as_v1order_except_order": ref_same_except_order,
                 "mirror_open_legs": [str(x) for x in getattr(mir, "open_legs", [])], "v1order_open_legs": [str(x) for x in getattr(ref, "open_legs", [])],
                 "mirror_order_tree": str(getattr(mir, "order", None)), "v1order_order_tree": str(getattr(ref, "order", None)),
                 "mirror_cost": str(getattr(mir, "contraction_cost", None)), "v1order_cost": str(getattr(ref, "contraction_cost", None)),
                 "shipped_cost": str(getattr(shipped, "contraction_cost", None))}
        for k, msg in (("order_is_exact_mirror", "order argument is not exactly the mirror order"),
                       ("mirror_cost_equals_v1order_cost", "mirror cost string differs from the v1-order cost string"),
                       ("mirror_order_tree_differs_from_v1order", "mirror order tree equals the v1-order tree (the order was not applied)"),
                       ("mirror_diagram_same_as_v1order_except_order", "mirror diagram differs from the v1-order diagram in more than the order")):
            if not extra[k]:
                fails.append(msg)
        facts["mirror"] = extra
        return facts, fails

    # ------------------------------------------------------------------ equivalence of the matvec to the v2m (F1-order) matvec
    def matvec_bench(self, eng, i0, n):
        ts, dt = super().matvec_bench(eng, i0, n)        # timed loop of the mirror matvec (as v2m)
        # untimed: same theta, mirror vs F1-order effective H (same env, same legs); eng.i0 / eng.eff_H as left by the parent
        theta = eng.prepare_update_local()
        ref = self.EffH_ref(eng.env, eng.i0, eng.combine, eng.move_right)
        y1 = np.asarray(eng.eff_H.matvec(theta).to_numpy())
        y2 = np.asarray(ref.matvec(theta).to_numpy())
        den = float(np.max(np.abs(y2)))
        self._equiv = {"i0": int(i0), "shape": list(y1.shape), "max_abs_diff": float(np.max(np.abs(y1 - y2))), "max_abs_ref": den,
                       "rel_diff": float(np.max(np.abs(y1 - y2))) / den if den > 0 else None,
                       "eff_H_class": type(eng.eff_H).__qualname__, "ref_class": type(ref).__qualname__, "tol": EQUIV_TOL}
        return ts, dt

    def component_extras(self):
        return {"matvec_equiv_vs_v2m": self._equiv}

    def level_check(self, eng, M, psi, blk=None):
        facts, fails = super().level_check(eng, M, psi, blk)
        if blk is not None and "components" in blk:
            eq = self._equiv
            facts["matvec_equiv_rel_diff"] = None if eq is None else eq["rel_diff"]
            if eq is None or eq["rel_diff"] is None or not eq["rel_diff"] <= EQUIV_TOL:
                fails.append(f"matvec equivalence to the v1-order (v2m) matvec failed: {eq}")
        return facts, fails
