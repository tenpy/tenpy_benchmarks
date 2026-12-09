# CAMPAIGN {{CAMPAIGN_ID}}: round 4 PHASE D (calibration, n = 1 per point), {{PLAN_ID}} (U(1) finite DMRG, N = 1, 4, 8, 16 threads: tenpy v1 `v1u` vs tenpy v2 abelian `v2a` vs tenpy v2 fusion tree `v2f`)

<!-- Written by harness/campaign.py from campaigns/TEMPLATE_round4_phaseD.md and rewritten after every run, at every
     interruption/resume and at the end. Fields in {{...}} are filled by the harness.
     Sections marked (owner/agent) are filled by hand AFTER the campaign, never during it. -->

| | |
|---|---|
| Campaign ID | `{{CAMPAIGN_ID}}` (scheme `C-<UTC>-b3r4U1-<phase>`; dry runs `DRY-...`; stage `{{STAGE}}`) |
| Phase | `{{PHASE}}` (preflight = G1 exactness for 3 arms; Phase D matrix = ONE round: S = 1/2 and S = 1 at N = 1, S = 1/2 at N = 4, 8, 16, 3 arms each, ladder 16 ... 256, no reruns; calibration only, no result for the report) |
| Plan | `BENCH_PLAN_round4_U1.md` (owner decisions 1-12 approved 2026-12-04), execution addendum to `B2.v2` and the round 1-3 exec plans; runbook `EXEC_PLAN_round4.md` |
| Guide | `GUIDE.v1` (deviations: plan B2.v2 section 10, rounds 1-3 and round 4 section 7, copied below before any result is looked at, R4) |
| Tier | `{{TIER}}` |
| Pin | `{{PIN_ID}}` (`{{PIN_FILE}}`, sha256 `{{PIN_SHA}}`), same pin, envs and memory limits as rounds 1-3 |
| Harness | `{{HARNESS_PATH}}` @ `{{HARNESS_SHA}}` (branch `{{HARNESS_BRANCH}}`, clean: {{HARNESS_CLEAN}}) |
| Params / matrix / config | `params_round4.json` sha256 `{{PARAMS_SHA}}`; `matrix_round4_*.json` sha256 `{{MATRIX_SHA}}`; `round4_config.json` sha256 `{{CONFIG_SHA}}` |
| Envs | v1u `{{ENV_V1}}` (lock sha256 `{{LOCK_V1_SHA}}`), v2a and v2f `{{ENV_V2}}` (lock sha256 `{{LOCK_V2_SHA}}`) |
| Code checks | {{CODE_CHECKS}} |
| Started (UTC) | {{START_UTC}} by `{{STARTED_BY}}`; commands of every segment: `{{COMMAND}}` |
| Not after (UTC) | {{NOT_AFTER}} |
| Results | `{{RESULTS_DIR}}` (run dirs `R-B3-*`, gates `gates/`, logs `campaign.log`, `runs.jsonl`, `campaign_state.json`, snapshots `hardware_*.json`) |
| Machine | the benchmark host (i7-11700, 8 cores / 16 logical CPUs, SMT siblings N and N+8); thread counts N in this campaign: {{N_SET}}; benchmark CPU set and harness CPU per N (N = 1: {3} / CPU 0; N = 4: {1-4} / CPU 0; N = 8: {0-7} / CPU 8; N = 16: {0-15} / CPU 8, shield off); shield {{SHIELD}} ({{SHIELD_NOTE}}; state persisted in `shield_state.json`); gate mode `{{GATE_MODE}}` (window {{GATE_WINDOW}} s) |

## What is measured and the architecture differences (R5, copied from BENCH_PLAN_round4_U1 sections 1 and 2)

Wall time per plateau sweep of finite two-site DMRG (`engine.sweep(optimize=True, meas_E_trunc=False)`) of the open Heisenberg chain L = 40, S = 1/2 and S = 1,
Néel start, sector Sz_tot = 0, **U(1) (charge `2*Sz`) in all arms**, identical D ladder (16 ... 1024, both S), sweeps, k = 3 Lanczos and thresholds, `degeneracy_tol = None`
(D fixed). Arms: `v1u` = tenpy 1.1.1 `SpinChain(conserve='Sz')` (np_conserved: blocks per charge combination, Python-level block loops, Cython helper with MKL block GEMMs).
`v2a` = tenpy v2 + lasyten at the pin, `conserve='Sz', symmetry_backend='abelian', block_backend='numpy'` (blocks per sector tuple, C++ block loops, each block op a numpy
call). `v2f` = the same with `symmetry_backend='fusion_tree'` (one block per coupled sector over codomain x domain trees; trees are trivial for U(1) but leg permutations go
through the general tree machinery; DMRG with this backend is not tested upstream). Both v2 arms **matched**: v1's contraction order + float64 MPO
(`v2_adaptations: ["F1:explicit_order_v1","F2:float64_mpo"]`), **not v2 as shipped**. The result includes each code's block bookkeeping. v2f vs v2a is the cleanest pair (same
library and Python code). Expected shapes were stated before measuring (plan sections 2 and 9); a ratio far outside them means: check G0u/EQ first.

## Deviations (copied before results are looked at, R4)

{{DEVIATIONS}}

## Hardware / process snapshot at start

See `hardware_start.json`. Summary: {{HW_SUMMARY}}
Agent-tooling processes at start: {{AGENTS_START}}

## Events: interruptions, resumes, shield changes and the rerun decision (written by the harness)

{{EVENTS}}

Resume command (exact, from `EXEC_PLAN_round4.md`): `systemd-run --user --unit=b3r4u1-campaign-resume ... campaign.py --resume {{RESULTS_DIR}} --supervise`.
Finished runs (valid `result.json`, status ok/timeout/killed/invalid) are reused, interrupted ones are run again as a new attempt (the interrupted run dir stays,
labelled `interrupted`, and is not used in the analysis).

## Protocol checklist (owner/agent, before start; ticked by hand)

- [ ] Firefox closed, no Julia/Jupyter/builds; IDE/agent sessions idle (no agent issues commands until the campaign ends; marker `{{MARKER}}`).
- [ ] No other login running work (`who`, `top`).
- [ ] `/scratch` free >= 50 GB, MemAvailable >= 12 GiB, results-filesystem quota headroom >= 2 GB.
- [ ] Phase D done and reviewed: final matrix and caps written as a deviation before this run.
- [ ] Started as a systemd user unit (not through an agent session that keeps running commands); the starting session ended its turn; no logout (`Linger=no`).

## Runs

{{RUN_TABLE}}

## Gates

{{GATE_TABLE}}

## Observations (owner/agent, after the campaign)

-

## End

{{END_SUMMARY}}
