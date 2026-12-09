# env/diag/diag_v2_s1_L10.py -- diagnostic probe (run b2plan-build, 2026-12-01 UTC), NOT a benchmark: tiny open Heisenberg chain L=10, S=1, v2, conserve=None.
# usage: python env/diag/diag_v2_s1_L10.py <S> <timeout_s> <chi_max> <max_sweeps>   (env as in env/v2/verify_v2.sh for v2). Shows finding F1 of the env build: compares v1 and v2 @ff9e6c99 at S=1 at the same chi (MPO dtype complex128 in v2); timings are not published.
import faulthandler, sys, time
faulthandler.dump_traceback_later(int(sys.argv[2]), exit=True)
import numpy as np, lasyten as lasy
from tenpy.algorithms import dmrg
from tenpy.models.spins import SpinChain
from tenpy.networks.mps import MPS
S=float(sys.argv[1]); L=10
neel=[int(round(S+(S if i%2==0 else -S))) for i in range(L)]
M=SpinChain(dict(L=L,S=S,Jx=1.,Jy=1.,Jz=1.,bc_MPS="finite",conserve=None,symmetry_backend="no_symmetry",block_backend="numpy"))
print("model dtype:", getattr(M,'dtype',None), "H_MPO chi", M.H_MPO.chi if hasattr(M.H_MPO,'chi') else None, flush=True)
psi=MPS.from_product_state(M.lattice.mps_sites(),neel,bc="finite",unit_cell_width=M.lattice.mps_unit_cell_width)
print("psi dtype:", psi.dtype, "chi", psi.chi, flush=True)
t=time.perf_counter()
eng=dmrg.TwoSiteDMRGEngine(psi,M,{"mixer":False,"combine":False,"max_sweeps":int(sys.argv[4]),"trunc_params":{"chi_max":int(sys.argv[3]),"svd_min":1e-14}})
print("engine built", time.perf_counter()-t, flush=True)
E,psi=eng.run(); print("E",E,"t",time.perf_counter()-t, flush=True)
