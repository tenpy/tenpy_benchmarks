# CAMPAIGN {{CAMPAIGN_ID}}: round 4 add-on D = 2048 (night 2), {{PLAN_ID}} (U(1) finite DMRG, thread scaling N in {{N_SET}}: tenpy v1 `v1u` vs tenpy v2 abelian `v2a` vs tenpy v2 fusion tree `v2f`)

<!-- Written by harness/campaign.py from campaigns/TEMPLATE_round4_D2048_s2.md and rewritten after every run, at every
     interruption/resume and at the end. Fields in {{...}} are filled by the harness.
     Sections marked (owner/agent) are filled by hand AFTER the campaign, never during it. -->

| | |
|---|---|
| Campaign ID | `{{CAMPAIGN_ID}}` (scheme `C-<UTC>-b6r4U1TD2048-<phase>`; dry runs `DRY-...`; stage `{{STAGE}}`) |
| Phase | `{{PHASE}}` (preflight = G1 exactness for 3 arms; main = 3 rounds x 4 thread-count blocks, S = 1/2, v1u + v2a at N = 1,4,8,16 and v2f at N = 1,4 only, + reruns; gates G2u / EQ per (round, N) block, GT per round) |
| Plan | add-on of round 4 (D up to 2048): local plan `BENCH_PLAN_round4_D2048_addon` (not published), same method as the round-4 plan |
| Guide | `GUIDE.v1` (deviations: plan B2.v2 section 10, rounds 1-3 and round 4 section 7, copied below before any result is looked at, R4) |
| Tier | `{{TIER}}` |
| Pin | `{{PIN_ID}}` (`{{PIN_FILE}}`, sha256 `{{PIN_SHA}}`), same pin, envs and memory limits as rounds 1-3 |
| Harness | `{{HARNESS_PATH}}` @ `{{HARNESS_SHA}}` (branch `{{HARNESS_BRANCH}}`, clean: {{HARNESS_CLEAN}}) |
| Params / matrix / config | `params_round4.json` sha256 `{{PARAMS_SHA}}`; `matrix_round4_*.json` sha256 `{{MATRIX_SHA}}`; `round4_config.json` sha256 `{{CONFIG_SHA}}` |
| Envs | v1u `{{ENV_V1}}` (lock sha256 `{{LOCK_V1_SHA}}`), v2a and v2f `{{ENV_V2}}` (lock sha256 `{{LOCK_V2_SHA}}`) |
| Code checks | {{CODE_CHECKS}} |
| Started (UTC) | {{START_UTC}} by `{{STARTED_BY}}`; commands of every segment: `{{COMMAND}}` |
| Not after (UTC) | {{NOT_AFTER}} |
| Results | `{{RESULTS_DIR}}` (run dirs `R-B6-*`, gates `gates/`, logs `campaign.log`, `runs.jsonl`, `campaign_state.json`, snapshots `hardware_*.json`) |
| Machine | the benchmark host (i7-11700, 8 cores / 16 logical CPUs, SMT siblings N and N+8); thread counts N in this campaign: {{N_SET}}; CPU set per N: 1 {3}, 4 {1-4}, 8 {0-7}, 16 {0-15}; harness on CPU 0 (N = 1, 4) or CPU 8 (N = 8, 16); shield {{SHIELD}} ({{SHIELD_NOTE}}; state persisted in `shield_state.json`); gate mode `{{GATE_MODE}}` (window {{GATE_WINDOW}} s) |

## What is measured and the architecture differences (R5, copied from BENCH_PLAN_round4_D2048_addon sections 1 and 2; D = 2048 adds bigger block GEMMs (BLAS-bound regime, largest central sector ~0.28 D), v2f S = 1 is out)

Wall time per plateau sweep T(N) of finite two-site DMRG (`engine.sweep(optimize=True, meas_E_trunc=False)`) of the open Heisenberg chain L = 40, S = 1/2 (stage 2), N threads (speedup T(1)/T(N), efficiency T(1)/(N T(N)), per arm and D; N = 1 repeated inside this campaign),
Néel start, sector Sz_tot = 0, **U(1) (charge `2*Sz`) in all arms**, D ladder 16 ... 2048 (r4D-1), sweeps, k = 3 Lanczos and thresholds, `degeneracy_tol = None`
(D fixed). Arms: `v1u` = tenpy 1.1.1 `SpinChain(conserve='Sz')` (np_conserved: blocks per charge combination, Python-level block loops, Cython helper with MKL block GEMMs).
`v2a` = tenpy v2 + lasyten at the pin, `conserve='Sz', symmetry_backend='abelian', block_backend='numpy'` (blocks per sector tuple, C++ block loops, each block op a numpy
call). `v2f` = the same with `symmetry_backend='fusion_tree'` (one block per coupled sector over codomain x domain trees; trees are trivial for U(1) but leg permutations go
through the general tree machinery; DMRG with this backend is not tested upstream). Both v2 arms **matched**: v1's contraction order + float64 MPO
(`v2_adaptations: ["F1:explicit_order_v1","F2:float64_mpo"]`), **not v2 as shipped**. The result includes each code's block bookkeeping. v2f vs v2a is the cleanest pair (same
library and Python code). Expected shapes are stated in the local plan before measuring; a ratio far from the expected shape means: check G0u/EQ first.

Threads (plan section 3): v1u parallelises only inside MKL calls (block GEMMs, per-block gesdd; the Python block loops are serial under the GIL); v2a and v2f only inside MKL calls of
the numpy block backend, one block at a time (lasyten has no own threads). Settings: `OMP/MKL/OPENBLAS/NUMBA_NUM_THREADS = N`, `MKL_DYNAMIC=FALSE`, binding variables unset (what a user gets). N = 8 and
N = 16 leave no free core: the owner's processes can only go to SMT siblings (N = 8) or nowhere (N = 16, shield off). Power limits and throttling can lower all-core clocks: measured speedups
may be lower than the hardware's perfect scaling and are reported with the per-CPU clock, not corrected.

Reading notes (rule r4-12): `noisy:preemption` counts context switches summed over all OS threads of the process; at N >= 8 it is **informational**, not a rerun trigger. The sampler's mean clock includes idle (800 MHz) samples; reports use a **busy-weighted clock** (per-CPU clock weighted by per-CPU busy fraction) and the median clock.

## Deviations (copied before results are looked at, R4)

{{DEVIATIONS}}

## Hardware / process snapshot at start

See `hardware_start.json`. Summary: {{HW_SUMMARY}}
Agent-tooling processes at start: {{AGENTS_START}}

## Events: interruptions, resumes, shield changes and the rerun decision (written by the harness)

{{EVENTS}}

Resume command (exact, from `EXEC_PLAN_round4_D2048_addon.md`): `systemd-run --user --unit=b6r4u1td2048-campaign-resume ... campaign.py --resume {{RESULTS_DIR}} --supervise`.
Finished runs (valid `result.json`, status ok/timeout/killed/invalid) are reused, interrupted ones are run again as a new attempt (the interrupted run dir stays,
labelled `interrupted`, and is not used in the analysis).

## Protocol checklist (owner/agent, before start; ticked by hand)

- [ ] Firefox closed, no Julia/Jupyter/builds; agent sessions idle (no agent issues commands until the campaign ends; marker `{{MARKER}}`).
- [ ] No other login running work (`who`, `top`).
- [ ] `/scratch` free >= 50 GB, MemAvailable >= 12 GiB, results-filesystem quota headroom >= 2 GB.
- [ ] Add-on plan approved, quota headroom checked, deviations r4D-1 ... r4D-6 written before this run (smoke done and reviewed before night 1).
- [ ] Started as a systemd user unit (not through an agent session that keeps running commands); the starting session ended its turn; no logout (`Linger=no`).

## Runs

{{RUN_TABLE}}

## Gates

{{GATE_TABLE}}

## Observations (owner/agent, after the campaign)

-

## End

{{END_SUMMARY}}
