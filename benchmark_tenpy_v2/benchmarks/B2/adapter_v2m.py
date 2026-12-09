"""adapter_v2m.py: arm v2-matched = tenpy v2 @ PIN with the two matched-work adaptations (EXEC_PLAN_round2_v2matched.md section 2).

    F1  `TwoSiteH` with an explicit contraction order, v1's: ((((theta.Lp).W0).W1).Rp)  (cost chi^3 instead of the full
        operator chi^4 d^4 w of the shipped definition order; 05-investigation F1). Implemented as a TwoSiteH subclass whose
        `matvec_diagram` is the shipped diagram plus `order='theta @ Lp, theta @ W0, theta @ W1, theta @ Rp'`
        and a TwoSiteDMRGEngine subclass with `EffectiveH = TwoSiteH_v1order` (the syntax of 05-investigation scripts/exp2_v2.py,
        verified against mps_common.py:1327-1341 of the pin).
    F2  float64 MPO: after asserting max|Im W| == 0.0 EXACTLY for every W (and that the cast reproduces Re W exactly), the MPO is
        rebuilt from `W.as_dtype(float64)` and installed as `model._H_MPO` and `model.H_MPO`. The MPS then stays float64.

Both adaptations use a class attribute and two semi-private model attributes, so they can break silently after a re-pin.
`g0_enforced()` (once per run, before the ladder) and `level_check()` (after the first sweep and after every level) therefore
verify by object identity and dtype that the adapted objects are really the ones in use; any failure aborts the run (driver exit 3,
status invalid). Everything is recorded: result.json `v2_adaptations` = ["F1:explicit_order_v1", "F2:float64_mpo"],
`gates.G0.recorded.mpo` (post-cast) with `raw` (pre-cast dtype and max|Im W|), `contraction` (order tree and cost), per-level
`mps_dtype`, `mpo_dtype`, `g0_level`.
"""
import warnings

from adapter_v2 import Adapter as _V2Adapter

ADAPTATIONS = ["F1:explicit_order_v1", "F2:float64_mpo"]
ORDER_V1 = "theta @ Lp, theta @ W0, theta @ W1, theta @ Rp"
COST_EXPONENT = 3            # v1's order: chi^3 d^2 w + chi^2 d^3 w^2 per matvec (level-budget projection exponent)


def max_chi_exponent(cost):
    """Largest power of chi in lasyten's BigOPolynomial string, e.g. 'chi^2 d^3 w^2 + chi^3 d^2 w^1' -> 3 (None if no chi term).
    G0 requires <= COST_EXPONENT: the shipped definition order gives 4 ('chi^4 d^4 w^1'), any worse order gives >= 4 as well."""
    import re
    exps = [int(e) if e else 1 for e in re.findall(r"\bchi(?:\^(\d+))?", str(cost))]
    return max(exps) if exps else None


class AdaptationError(RuntimeError):
    """An adaptation could not be applied or verified: run is invalid (driver treats attribute g0 like a failed G0)."""
    g0 = True


class Adapter(_V2Adapter):
    code = "tenpy-v2-matched"
    cost_exponent = COST_EXPONENT
    # Arm parameters (overridden by adapter_v2mm.py, round 3; the values here are exactly those of round 2):
    ARM = "v2-matched"
    ADAPT = ADAPTATIONS                  # recorded `v2_adaptations`
    ORDER = ORDER_V1                     # explicit contraction order of the adapted TwoSiteH.matvec_diagram
    KEY = "v1order"                      # suffix of the recorded identity-check keys (effective_H_is_<KEY>, ...)
    EFFH_NAME = "TwoSiteH_v1order"
    ENGINE_NAME = "TwoSiteDMRGEngineV2M"
    ORDER_NOTE = "theta contracted first"

    # ------------------------------------------------------------------ import: F1 classes
    def import_code(self):
        t = super().import_code()
        from tenpy.networks.mpo import MPO
        self.MPO = MPO
        mc = self.mps_common
        shipped = mc.TwoSiteH

        mod = type(self).__module__
        self.EffH = self._make_effH(shipped, self.ORDER, self.EFFH_NAME, mod,
                                    "Same network as the shipped TwoSiteH, but contracted in an explicit order (round 2: v1's, theta first).")
        self.Engine = type(self.ENGINE_NAME, (self.dmrg.TwoSiteDMRGEngine,),
                           {"EffectiveH": self.EffH, "__module__": mod, "__qualname__": f"Adapter.import_code.<locals>.{self.ENGINE_NAME}"})
        self.TwoSiteH_v1order, self.EngineV2M = self.EffH, self.Engine      # round-2 names (kept)
        self._raw = {}
        self._last_effH_ok = None
        return t

    @staticmethod
    def _make_effH(shipped, order, name, mod, doc):
        """TwoSiteH subclass whose class attribute `matvec_diagram` is the shipped diagram plus `order=` (same network, same result)."""
        diagram = shipped.op_diagram.add_tensor(
            tensor='theta[vL, p0, p1, vR]',
            extra_definition='theta:vL @ Lp:vR, theta:p0 @ W0:p*, theta:p1 @ W1:p*, theta:vR @ Rp:vL',
            extra_dims=dict(chi=['vL', 'vR'], d=['p0', 'p1']),
            order=order)
        return type(name, (shipped,), {"matvec_diagram": diagram, "__doc__": doc, "__module__": mod,
                                       "__qualname__": f"Adapter.import_code.<locals>.{name}"})

    def code_info(self):
        info = super().code_info()
        info.update({"arm": self.ARM, "v2_adaptations": list(self.ADAPT), "order_arg": self.ORDER})
        return info

    # ------------------------------------------------------------------ F2: model and MPO
    def _raw_facts(self, H):
        import numpy as np
        Ws = [H.get_W(i) for i in range(H.L)]
        ims = [float(np.max(np.abs(np.imag(np.asarray(W.to_numpy()))))) for W in Ws]
        return {"dtype": str(H.dtype), "W_dtypes": sorted({str(W.dtype) for W in Ws}), "max_abs_imag_W": max(ims), "chi": [int(c) for c in H.chi]}

    def make_model(self, L, S, couplings):
        import numpy as np
        M = super().make_model(L, S, couplings)
        H = M.H_MPO
        raw = self._raw_facts(H)
        if raw["max_abs_imag_W"] != 0.0:                      # exact zero, no tolerance (the imaginary part is identically 0)
            raise AdaptationError(f"F2: raw MPO has max|Im W| = {raw['max_abs_imag_W']!r} != 0.0 exactly; refusing to drop it")
        Ws = [H.get_W(i) for i in range(H.L)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                   # ComplexWarning of the (lossless) cast
            Wr = [W.as_dtype(self.lasy.Dtype.float64) for W in Ws]
        cast_err = max(float(np.max(np.abs(np.real(np.asarray(W.to_numpy())) - np.asarray(Wf.to_numpy())))) for W, Wf in zip(Ws, Wr))
        if cast_err != 0.0:
            raise AdaptationError(f"F2: the float64 cast changed the real part of W (max abs diff {cast_err!r})")
        H2 = self.MPO(H.sites, Wr, bc=H.bc, max_range=H.max_range, explicit_plus_hc=H.explicit_plus_hc,
                      mps_unit_cell_width=H.unit_cell_width)
        try:
            M._H_MPO = H2                                     # what ModelBuilder.get_H_MPO / CouplingModel return
            M.H_MPO = H2                                      # what the engine reads (model.py:1144 'TODO workaround')
        except Exception as exc:  # noqa: BLE001  (e.g. a property without setter after a re-pin)
            raise AdaptationError(f"F2: cannot install the float64 MPO on the model: {exc!r}") from exc
        raw["cast_exact"] = True
        raw["chi_after_cast"] = [int(c) for c in H2.chi]
        self._raw[id(M)] = raw
        if M.H_MPO is not H2 or M.get_H_MPO() is not H2 or getattr(M, "_H_MPO", None) is not H2:
            raise AdaptationError("F2: the model does not return the float64 MPO (H_MPO / get_H_MPO() / _H_MPO differ)")
        if H2.dtype != self.lasy.Dtype.float64 or list(H2.chi) != list(H.chi):
            raise AdaptationError(f"F2: cast MPO dtype {H2.dtype} / chi {list(H2.chi)[:4]}... wrong")
        return M

    def mpo_info(self, M):
        info = super().mpo_info(M)
        info["raw"] = self._raw[id(M)]
        return info

    # ------------------------------------------------------------------ engine
    def make_engine(self, psi, M, options):
        return self.Engine(psi, M, options)

    def _diagram_same_except_order(self):
        a, b = self.mps_common.TwoSiteH.matvec_diagram, self.EffH.matvec_diagram
        return all(str(getattr(a, k, None)) == str(getattr(b, k, None)) for k in ("definition", "tensors", "open_legs"))

    def adaptations(self, eng, M):
        shipped = self.mps_common.TwoSiteH
        v1o = self.EffH
        return {"v2_adaptations": list(self.ADAPT), "order_arg": self.ORDER,
                "engine_class": f"{type(eng).__module__}.{type(eng).__qualname__}",
                "effective_H_class": f"{eng.EffectiveH.__module__}.{eng.EffectiveH.__qualname__}",
                "engine_is_v2m": type(eng) is self.Engine,
                f"effective_H_is_{self.KEY}": eng.EffectiveH is v1o,
                f"matvec_diagram_is_{self.KEY}": eng.EffectiveH.matvec_diagram is v1o.__dict__["matvec_diagram"],
                "matvec_diagram_differs_from_shipped": eng.EffectiveH.matvec_diagram is not shipped.__dict__["matvec_diagram"],
                "diagram_same_except_order": self._diagram_same_except_order(),
                "mpo_is_model_mpo": eng.env.H is M.H_MPO,
                "model_get_H_MPO_is_mpo": M.get_H_MPO() is M.H_MPO,
                "private_attr_consistent": getattr(M, "_H_MPO", None) is M.H_MPO,
                "env_H_dtype": str(eng.env.H.dtype), "raw_mpo": self._raw[id(M)]}

    def contraction_info(self, eng):
        d = eng.EffectiveH.matvec_diagram
        return {"order": str(getattr(d, "order", None)), "order_arg": self.ORDER, "cost": str(getattr(d, "contraction_cost", None)),
                "source": f"lasyten PlanarDiagram of the {self.ARM} {self.EFFH_NAME}.matvec_diagram (explicit order=, {self.ORDER_NOTE})"}

    # ------------------------------------------------------------------ G0 (enforced for this arm)
    def g0_enforced(self, eng, M, mpo, cinfo, psi):
        """-> (facts, failures). Called once before the ladder (driver G0). Any failure aborts the run."""
        f64 = self.lasy.Dtype.float64
        ad = self.adaptations(eng, M)
        fails = []
        if ad["v2_adaptations"] != list(self.ADAPT):
            fails.append(f"adaptation list {ad['v2_adaptations']}")
        raw = ad["raw_mpo"]
        if raw["max_abs_imag_W"] != 0.0:
            fails.append(f"raw max|Im W| = {raw['max_abs_imag_W']!r} != 0.0")
        for k in ("engine_is_v2m", f"effective_H_is_{self.KEY}", f"matvec_diagram_is_{self.KEY}", "matvec_diagram_differs_from_shipped",
                  "diagram_same_except_order", "mpo_is_model_mpo", "model_get_H_MPO_is_mpo", "private_attr_consistent"):
            if not ad[k]:
                fails.append(f"{k} is False")
        if eng.env.H.dtype != f64 or M.H_MPO.dtype != f64:
            fails.append(f"MPO dtype {eng.env.H.dtype} / {M.H_MPO.dtype} is not float64")
        if psi.dtype != f64:
            fails.append(f"initial MPS dtype {psi.dtype} is not float64")
        xchi = max_chi_exponent(cinfo.get("cost"))
        if xchi is None or xchi > COST_EXPONENT:
            fails.append(f"matvec cost has chi^{xchi} (must be <= chi^{COST_EXPONENT}): {cinfo.get('cost')}")
        return {"adaptations": ad, "cost_without_chi4": xchi is not None and xchi <= COST_EXPONENT, "cost_max_chi_exponent": xchi,
                "mps_float64": psi.dtype == f64, "mpo_float64": eng.env.H.dtype == f64}, fails

    def level_check(self, eng, M, psi, blk=None):
        """-> (facts, failures). After the first sweep and after every level: MPO and MPS still float64, adapted objects in use."""
        f64 = self.lasy.Dtype.float64
        facts = {"mps_dtype": str(psi.dtype), "mpo_dtype": str(eng.env.H.dtype),
                 f"effective_H_is_{self.KEY}": eng.EffectiveH is self.EffH,
                 "env_H_is_model_mpo": eng.env.H is M.H_MPO,
                 "cost": str(getattr(eng.EffectiveH.matvec_diagram, "contraction_cost", None))}
        fails = []
        if psi.dtype != f64:
            fails.append(f"MPS dtype {psi.dtype} is not float64")
        if eng.env.H.dtype != f64:
            fails.append(f"MPO dtype {eng.env.H.dtype} is not float64")
        if not facts[f"effective_H_is_{self.KEY}"]:
            fails.append(f"EffectiveH is not {self.EFFH_NAME}")
        if not facts["env_H_is_model_mpo"]:
            fails.append("env.H is not the model's float64 MPO")
        xchi = max_chi_exponent(facts["cost"])
        if xchi is None or xchi > COST_EXPONENT:
            fails.append(f"matvec cost has chi^{xchi} (must be <= chi^{COST_EXPONENT}): {facts['cost']}")
        if blk is not None and "components" in blk:
            facts["theta_dtype"] = blk["components"].get("theta_dtype")
            facts[f"eff_H_is_{self.KEY}"] = self._last_effH_ok
            if "float64" not in str(facts["theta_dtype"]):
                fails.append(f"theta dtype {facts['theta_dtype']} is not float64")
            if self._last_effH_ok is False:
                fails.append(f"the matvec probe used an effective H that is not {self.EFFH_NAME}")
        return facts, fails

    def matvec_bench(self, eng, i0, n):
        eng.i0 = i0
        theta = eng.prepare_update_local()
        self._last_effH_ok = (type(eng.eff_H) is self.EffH and
                              eng.eff_H.matvec_diagram is self.EffH.__dict__["matvec_diagram"])
        import time
        ts = []
        for _ in range(n):
            t0 = time.perf_counter_ns()
            eng.eff_H.matvec(theta)
            ts.append(time.perf_counter_ns() - t0)
        return ts, self.theta_dtype(theta)

    @staticmethod
    def predict_peak_bytes(L, d, D, w=5):
        """float64, explicit order: no operator is formed. Dominant: MPS (L d D^2), environments (L w D^2), theta/SVD workspace
        (about 12 (dD)^2); x2 safety. S=1/2 D=1024: ~5 GB; S=1 D=512: ~1 GB (matches the v1 extension of round 1: <= 3 GB)."""
        T = [min(D, d ** b, d ** (L - b)) for b in range(L + 1)]
        t = max(T)
        return int(2 * 8 * (L * d * t * t + L * w * t * t + 12 * (d * t) ** 2))
