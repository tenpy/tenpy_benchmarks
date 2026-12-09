"""adapter_v1.py: tenpy v1.1.1 (np_conserved, conserve=None) behind the code-agnostic driver interface.

Plan: EXEC_PLAN_round1_optionA.md section 9.3. The adapter only translates API names; every option value comes from
the params file through the driver. Nothing here changes what the code computes.
"""
import os
import sys
import time

import numpy as np

CODE = "tenpy-v1"
COST_EXPONENT = 3            # one sweep at fixed L scales like D^3 (matvec chi^3 d^2 w, SVD chi^3 d^3)


class Adapter:
    code = CODE
    cost_exponent = COST_EXPONENT

    def import_code(self):
        t0 = time.perf_counter_ns()
        import tenpy                                   # noqa: F401
        from tenpy.algorithms import dmrg, mps_common  # noqa: F401
        from tenpy.models.spins import SpinChain       # noqa: F401
        from tenpy.networks.mps import MPS             # noqa: F401
        t1 = time.perf_counter_ns()
        self.tenpy, self.dmrg, self.mps_common, self.SpinChain, self.MPS = tenpy, dmrg, mps_common, SpinChain, MPS
        import logging
        logging.getLogger().setLevel(logging.WARNING)
        return t1 - t0

    def code_info(self):
        import json
        import tenpy
        from tenpy.linalg import _npc_helper
        info = {"name": CODE, "version": tenpy.version.full_version, "tenpy_file": tenpy.__file__,
                "compiled_with_MKL": int(getattr(_npc_helper, "compiled_with_MKL", -1)),
                "have_cython_functions": None,
                "optimization_level": int(tenpy.tools.optimization.get_level()) if hasattr(tenpy.tools, "optimization") else None,
                "symmetry_requested": None, "symmetry_resolved": "np_conserved trivial charges (conserve=None)",
                "symmetry_backend": "n/a", "block_backend": "n/a"}
        bi = os.path.join(sys.prefix, "share", "tenpy-v1-build-info.json")
        if os.path.exists(bi):
            with open(bi) as f:
                info["build_info"] = json.load(f)
            info["git_sha"] = info["build_info"].get("git_sha") or info["build_info"].get("source_sha")
        return info

    # ------------------------------------------------------------------ model / state
    def make_model(self, L, S, couplings):
        return self.SpinChain(dict(L=L, S=S, bc_MPS="finite", conserve=None, **couplings))

    def mpo_info(self, M):
        H = M.H_MPO
        ims = [float(np.max(np.abs(np.imag(H.get_W(i).to_ndarray())))) for i in range(H.L)]
        return {"chi": [int(c) for c in H.chi], "dtype": str(np.dtype(H.dtype)), "max_abs_imag_W": max(ims),
                "explicit_plus_hc": bool(getattr(H, "explicit_plus_hc", False))}

    def sites(self, M):
        return M.lat.mps_sites()

    def sz_diag(self, site):
        return np.real(np.diag(site.get_op("Sz").to_ndarray())).tolist()

    def product_state(self, M, idx):
        return self.MPS.from_product_state(self.sites(M), idx, bc="finite", unit_cell_width=M.lat.mps_unit_cell_width)

    def mps_dtype(self, psi):
        return str(np.dtype(psi.dtype))

    def chi(self, psi):
        return [int(c) for c in psi.chi]

    def energy(self, M, psi):
        e = complex(M.H_MPO.expectation_value(psi))
        return e.real, e.imag

    def sz_tot(self, psi):
        return float(np.real(np.sum(psi.expectation_value("Sz"))))

    def entropies(self, psi):
        return [float(x) for x in np.real(psi.entanglement_entropy())]

    def schmidt(self, psi, bond):
        """Schmidt values on bond `bond` (between site bond-1 and bond), descending."""
        s = np.asarray(psi.get_SL(bond), dtype=float)
        return sorted(s.tolist(), reverse=True)

    # ------------------------------------------------------------------ engine
    def make_engine(self, psi, M, options):
        return self.dmrg.TwoSiteDMRGEngine(psi, M, options)

    def adaptations(self, eng, M):
        """v1 runs as shipped; record the facts that matter for the comparison."""
        return {"v2_adaptations": "none", "engine_class": f"{type(eng).__module__}.{type(eng).__qualname__}",
                "effective_H_class": f"{eng.EffectiveH.__module__}.{eng.EffectiveH.__qualname__}",
                "engine_is_shipped": type(eng) is self.dmrg.TwoSiteDMRGEngine,
                "effective_H_is_shipped": eng.EffectiveH is self.mps_common.TwoSiteH,
                "mpo_is_model_mpo": eng.env.H is M.H_MPO}

    def contraction_info(self, eng):
        return {"order": "fixed in code: LP.theta, .W0, .W1, .RP (4 npc.tensordot, TwoSiteH.matvec)",
                "cost": "chi^3 d^2 w + chi^2 d^3 w^2 (per matvec, read from source)", "source": "tenpy v1.1.1 mps_common.TwoSiteH"}

    def theta_dtype(self, theta):
        return str(np.dtype(theta.dtype))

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
        """Largest dense temporary per two-site update (theta * W contraction), float64. Not the RSS baseline."""
        T = [min(D, d ** b, d ** (L - b)) for b in range(L + 1)]
        return max(T[i] * d * d * T[i + 2] * w * 8 * 3 for i in range(L - 1))
