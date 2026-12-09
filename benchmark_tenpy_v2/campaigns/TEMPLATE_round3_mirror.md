# CAMPAIGN {{CAMPAIGN_ID}}: B2 round 3, B2.r3Mirror (tenpy v1 vs v2-matched `v2m` vs v2-matched + mirror order `v2mm`, no symmetry)

<!-- Written by harness/campaign.py from campaigns/TEMPLATE_round3_mirror.md and rewritten after every run, at every
     interruption/resume and at the end. Fields in {{...}} are filled by the harness.
     Sections marked (owner/agent) are filled by hand AFTER the campaign, never during it. -->

| | |
|---|---|
| Campaign ID | `{{CAMPAIGN_ID}}` (scheme `C-<UTC>-b2r3Mirror-<phase>`; dry runs `DRY-...`) |
| Phase | `{{PHASE}}` (preflight = G1 exactness; main = 3 interleaved rounds of 3 arms + reruns) |
| Plan | `B2.v2` + `EXEC_PLAN_round1_optionA.md` + `EXEC_PLAN_round2_v2matched.md` + `EXEC_PLAN_round3_mirror.md` (owner decision 2026-12-03: test the mirror contraction order) |
| Guide | `GUIDE.v1` (deviations: plan B2.v2 section 10, EXEC_PLAN round 1 section 11, round 2 section 9 and round 3 section 9, copied below before any result is looked at, R4) |
| Tier | `{{TIER}}` |
| Pin | `{{PIN_ID}}` (`{{PIN_FILE}}`, sha256 `{{PIN_SHA}}`), same pin, envs and process environment as round 1 |
| Harness | `{{HARNESS_PATH}}` @ `{{HARNESS_SHA}}` (branch `{{HARNESS_BRANCH}}`, clean: {{HARNESS_CLEAN}}) |
| Params / matrix / config | `params_round3.json` sha256 `{{PARAMS_SHA}}`; `matrix_round3*.json` sha256 `{{MATRIX_SHA}}`; `round3_config.json` sha256 `{{CONFIG_SHA}}` |
| Envs | v1 `{{ENV_V1}}` (lock sha256 `{{LOCK_V1_SHA}}`), v2m and v2mm `{{ENV_V2}}` (lock sha256 `{{LOCK_V2_SHA}}`) |
| Code checks | {{CODE_CHECKS}} |
| Started (UTC) | {{START_UTC}} by `{{STARTED_BY}}`; commands of every segment: `{{COMMAND}}` |
| Not after (UTC) | {{NOT_AFTER}} |
| Results | `{{RESULTS_DIR}}` (run dirs `R-B2-*`, gates `gates/`, logs `campaign.log`, `runs.jsonl`, `campaign_state.json`, snapshots `hardware_*.json`) |
| Machine | the benchmark host; benchmark CPU 3 (sibling 11 kept free), harness on CPU 0; shield `{{SHIELD}}` (state persisted in `shield_state.json`); gate mode `{{GATE_MODE}}` (window {{GATE_WINDOW}} s) |

## What is measured (R5, copied from EXEC_PLAN_round3_mirror section 2)

Wall time per plateau sweep of finite two-site DMRG (`engine.sweep(optimize=True, meas_E_trunc=False)`), open Heisenberg chain
L = 40, S = 1/2 and S = 1, no symmetry, identical D ladder (D = 16 ... 512 for both S), sweeps, k = 3 Lanczos and thresholds in all arms.
Arms: `v1` = tenpy 1.1.1 (np_conserved, float64). `v2m` = tenpy v2 + lasyten at the pin with v1's contraction order and a float64 MPO
(`v2_adaptations: ["F1:explicit_order_v1", "F2:float64_mpo"]`, round-2 arm, unchanged). `v2mm` = v2m with the **mirror order**
`theta @ Rp, theta @ W1, theta @ W0, theta @ Lp` (`v2_adaptations: ["F1:explicit_order_v1", "F2:float64_mpo", "M1:mirror_order"]`): same
diagram, same cost `chi^2 d^3 w^2 + chi^3 d^2 w^1`, same result to round-off, but the step `theta . W0` then no longer has to gather a size-5 axis at
stride 1 (the profiling microbenchmark (not published)). It is a harness-side choice of the explicit order only; no source of tenpy/lasyten is changed. G0 is enforced for
v2m and v2mm (dtype, adapted objects, order string, cost, MPS float64, and for v2mm the per-level matvec equivalence to the v1-order matvec);
the arms are compared by G2 (v1-v2m, v1-v2mm) and EQ (v2m-v2mm). The result answers "how much of the large-D difference between v2m and v1
is a matter of the contraction order", **not** "what a user of v2 at the pin gets" (round 1) and not what lasyten could achieve (copies in
`planar_contraction`, out-of-place Lanczos: the profiling microbenchmark (not published)).

## Deviations (copied before results are looked at, R4)

{{DEVIATIONS}}

## Hardware / process snapshot at start

See `hardware_start.json`. Summary: {{HW_SUMMARY}}
Agent-tooling processes at start: {{AGENTS_START}}

## Events: interruptions, resumes and the rerun decision (written by the harness)

{{EVENTS}}

Resume command (exact, from the exec plan runbook): `systemd-run --user --unit=b2r3m-campaign-resume ... campaign.py --resume {{RESULTS_DIR}}`.
Finished runs (valid `result.json`, status ok/timeout/killed/invalid) are reused, interrupted ones are run again as a new attempt
(the interrupted run dir stays, labelled `interrupted`, and is not used in the analysis).

## Protocol checklist (owner/agent, before start; ticked by hand)

- [ ] Firefox closed, no Julia/Jupyter/builds; IDE/agent sessions idle (no agent issues commands until the campaign ends; marker `{{MARKER}}`).
- [ ] No other login running work (`who`, `top`).
- [ ] `/scratch` free >= 50 GB, MemAvailable >= 12 GiB, results-filesystem quota headroom >= 1 GB.
- [ ] Started as a systemd user unit (not through an agent session that keeps running commands); the starting session ended its turn.

## Runs

{{RUN_TABLE}}

## Gates

{{GATE_TABLE}}

## Observations (owner/agent, after the campaign)

-

## End

{{END_SUMMARY}}
