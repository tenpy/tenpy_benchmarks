"""adapter_v2.py: tenpy v2 @ PIN (lasyten no_symmetry / numpy) AS SHIPPED behind the code-agnostic driver interface.

Plan: EXEC_PLAN_round1_optionA.md section 9.3. Round 1 = option A: NO adaptations. The engine is tenpy's own
TwoSiteDMRGEngine with its own TwoSiteH (no explicit contraction order) and the model's own complex128 MPO.
adaptations() verifies exactly that and records dtype and contraction order/cost (gate G0, record-only part).
The matched-work adaptations (F1 order, F2 float64 MPO) are deliberately absent here (plan appendix B).
"""
import os
import sys
import time

import numpy as np

CODE = "tenpy-v2"
COST_EXPONENT = 4            # as shipped the matvec builds the full operator: chi^4 d^4 w per matvec (05-investigation F1)


def _v2path():
    """`python -I` ignores PYTHONPATH: the pinned lasyten site + tenpy v2 clone come in via B2_V2PATH."""
    paths = [p for p in os.environ.get("B2_V2PATH", "").split(":") if p]
    if not paths:
        raise SystemExit("adapter_v2: B2_V2PATH is empty (set by run_one.py from the round config)")
    sys.path[:0] = paths
    return paths


class Adapter:
    code = CODE
    cost_exponent = COST_EXPONENT

    def import_code(self):
        self.v2path = _v2path()
        t0 = time.perf_counter_ns()
        import lasyten as lasy                         # noqa: F401
        import tenpy                                   # noqa: F401
        from tenpy.algorithms import dmrg, mps_common  # noqa: F401
        from tenpy.models.spins import SpinChain       # noqa: F401
        from tenpy.networks.mps import MPS             # noqa: F401
        t1 = time.perf_counter_ns()
        self.lasy, self.tenpy, self.dmrg, self.mps_common, self.SpinChain, self.MPS = lasy, tenpy, dmrg, mps_common, SpinChain, MPS
        import logging
        logging.getLogger().setLevel(logging.WARNING)
        return t1 - t0

    def code_info(self):
        import json
        tenpy, lasy = self.tenpy, self.lasy
        info = {"name": CODE, "version": getattr(tenpy.version, "full_version", None),
                "git_sha": getattr(tenpy.version, "git_revision", None),
                "tenpy_file": tenpy.__file__, "lasyten_file": lasy.__file__, "sys_path_prefix": self.v2path,
                "symmetry_requested": None, "symmetry_backend": "no_symmetry", "block_backend": "numpy",
                "torch_loaded": "torch" in sys.modules}
        for p in self.v2path:
            bi = os.path.join(p, "build_info.json")
            if os.path.exists(bi):
                with open(bi) as f:
                    info["build_info"] = json.load(f)
                info["lasyten_sha"] = info["build_info"].get("lasyten_sha") or info["build_info"].get("git_sha")
        return info

    # ------------------------------------------------------------------ model / state
    def make_model(self, L, S, couplings):
        return self.SpinChain(dict(L=L, S=S, bc_MPS="finite", conserve=None, symmetry_backend="no_symmetry",
                                   block_backend="numpy", **couplings))

    def mpo_info(self, M):
        H = M.H_MPO
        ims = [float(np.max(np.abs(np.imag(np.asarray(H.get_W(i).to_numpy()))))) for i in range(H.L)]
        Ws = [H.get_W(i) for i in range(H.L)]
        return {"chi": [int(c) for c in H.chi], "dtype": str(H.dtype), "W_dtypes": sorted({str(W.dtype) for W in Ws}),
                "max_abs_imag_W": max(ims), "explicit_plus_hc": bool(getattr(H, "explicit_plus_hc", False)),
                "symmetry_resolved": type(Ws[0].backend).__name__ if hasattr(Ws[0], "backend") else None}

    def sites(self, M):
        return M.lattice.mps_sites()

    def sz_diag(self, site):
        return np.real(np.diag(np.asarray(site.get_op("Sz").to_numpy()))).tolist()

    def product_state(self, M, idx):
        return self.MPS.from_product_state(self.sites(M), idx, bc="finite", unit_cell_width=M.lattice.mps_unit_cell_width)

    def mps_dtype(self, psi):
        return str(psi.dtype)

    def chi(self, psi):
        return [int(c) for c in psi.chi]

    def energy(self, M, psi):
        e = complex(M.H_MPO.expectation_value(psi))
        return e.real, e.imag

    def sz_tot(self, psi):
        return float(np.real(np.sum(np.asarray(psi.expectation_value("Sz")))))

    def entropies(self, psi):
        return [float(x) for x in np.real(np.asarray(psi.entanglement_entropy()))]

    def schmidt(self, psi, bond):
        s = np.asarray(psi.get_SL(bond).to_numpy())
        if s.ndim == 2:
            s = np.diag(s)
        return sorted(np.real(s).astype(float).tolist(), reverse=True)

    # ------------------------------------------------------------------ engine
    def make_engine(self, psi, M, options):
        return self.dmrg.TwoSiteDMRGEngine(psi, M, options)

    def adaptations(self, eng, M):
        """Prove 'as shipped' (G0 enforced part): tenpy's own engine, effective H, diagram and the model's MPO."""
        shipped_H = self.mps_common.TwoSiteH
        return {"v2_adaptations": "none", "engine_class": f"{type(eng).__module__}.{type(eng).__qualname__}",
                "effective_H_class": f"{eng.EffectiveH.__module__}.{eng.EffectiveH.__qualname__}",
                "engine_is_shipped": type(eng) is self.dmrg.TwoSiteDMRGEngine,
                "effective_H_is_shipped": eng.EffectiveH is shipped_H,
                "matvec_diagram_is_shipped": eng.EffectiveH.matvec_diagram is shipped_H.__dict__["matvec_diagram"],
                "mpo_is_model_mpo": eng.env.H is M.H_MPO}

    def contraction_info(self, eng):
        d = eng.EffectiveH.matvec_diagram
        return {"order": str(getattr(d, "order", None)), "cost": str(getattr(d, "contraction_cost", None)),
                "source": "lasyten PlanarDiagram of tenpy v2 TwoSiteH.matvec_diagram (no order= argument, definition order)"}

    def theta_dtype(self, theta):
        return str(theta.dtype)

    def matvec_bench(self, eng, i0, n):
        eng.i0 = i0
        theta = eng.prepare_update_local()
        ts = []
        for _ in range(n):
            t0 = time.perf_counter_ns()
            eng.eff_H.matvec(theta)
            ts.append(time.perf_counter_ns() - t0)
        return ts, self.theta_dtype(theta)

    @staticmethod
    def predict_peak_bytes(L, d, D, w=5):
        """As shipped the matvec materialises the full operator (chi_L^2 d^4 chi_R^2 complex128 entries);
        count it twice (operator + one transposed copy in tensordot). 05-investigation: 4.3 GB at S=1/2 D=64."""
        T = [min(D, d ** b, d ** (L - b)) for b in range(L + 1)]
        return max(T[i] ** 2 * d ** 4 * T[i + 2] ** 2 * 16 * 2 for i in range(L - 1))
