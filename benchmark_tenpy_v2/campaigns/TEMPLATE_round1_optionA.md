# CAMPAIGN {{CAMPAIGN_ID}}: B2 round 1, option A (tenpy v1 vs tenpy v2 as shipped, no symmetry)

<!-- Written by harness/campaign.py from campaigns/TEMPLATE_round1_optionA.md (GUIDE 9.2 template, adapted).
     Fields in {{...}} are filled at campaign start; the run table is appended at the end.
     Sections marked (owner/agent) are filled by hand AFTER the campaign, never during it. -->

| | |
|---|---|
| Campaign ID | `{{CAMPAIGN_ID}}` |
| Phase | `{{PHASE}}` (preflight = G1 exactness; main = 3 interleaved rounds + v1 extension) |
| Plan | `B2.v2` + `EXEC_PLAN_round1_optionA.md` (owner decision 2026-12-02: option A) |
| Guide | `GUIDE.v1` (deviations: plan B2.v2 section 10 + EXEC_PLAN section 11, copied below before any result is looked at, R4) |
| Tier | `{{TIER}}` |
| Pin | `{{PIN_ID}}` (`{{PIN_FILE}}`, sha256 `{{PIN_SHA}}`) |
| Harness | `{{HARNESS_PATH}}` @ `{{HARNESS_SHA}}` (branch `{{HARNESS_BRANCH}}`, clean: {{HARNESS_CLEAN}}) |
| Params / matrix / config | `params_round1.json` sha256 `{{PARAMS_SHA}}`; `matrix_round1.json` sha256 `{{MATRIX_SHA}}`; `round1_config.json` sha256 `{{CONFIG_SHA}}` |
| Envs | v1 `{{ENV_V1}}` (lock sha256 `{{LOCK_V1_SHA}}`), v2 `{{ENV_V2}}` (lock sha256 `{{LOCK_V2_SHA}}`) |
| Code checks | {{CODE_CHECKS}} |
| Started (UTC) | {{START_UTC}} by `{{STARTED_BY}}` (pid {{PID}}), command: `{{COMMAND}}` |
| Not after (UTC) | {{NOT_AFTER}} |
| Results | `{{RESULTS_DIR}}` (run dirs `R-B2-*`, gates `gates/`, logs `campaign.log`, snapshots `hardware_*.json`) |
| Machine | the benchmark host; benchmark CPU 3 (sibling 11 kept free), harness on CPU 0; shield `{{SHIELD}}`; gate mode `{{GATE_MODE}}` (window {{GATE_WINDOW}} s) |

## What is measured (R5, copied from EXEC_PLAN section 2)

Wall time per plateau sweep of finite two-site DMRG (`engine.sweep(optimize=True, meas_E_trunc=False)`), open Heisenberg chain
L = 40, S = 1/2 and S = 1, no symmetry, identical D ladder, sweeps, k = 3 Lanczos and thresholds in both codes.
tenpy v2 runs **as shipped** (`v2_adaptations: none`): its `TwoSiteH` matvec has no explicit contraction order and builds the
full effective operator (cost chi^4 d^4 w per matvec, 05-investigation F1), and its spin MPO is complex128 (F2), so the
v2 MPS and all v2 kernels are complex. v1 contracts LP.theta, .W0, .W1, .RP (chi^3) in float64. The result therefore measures
"what a user of v2 at PIN gets today" against v1, not the cost of the v2 tensor layer at equal work (that is the matched-work
arm of a later campaign, EXEC_PLAN appendix B).

## Deviations (copied before results are looked at, R4)

{{DEVIATIONS}}

## Hardware / process snapshot at start

See `hardware_start.json`. Summary: {{HW_SUMMARY}}
Agent-tooling processes at start: {{AGENTS_START}}

## Protocol checklist (owner, before start; ticked by hand)

- [ ] Firefox closed, no Julia/Jupyter/builds; IDE/agent sessions idle (no agent issues commands until the campaign ends; marker `{{MARKER}}`).
- [ ] No other login running work (`who`, `top`).
- [ ] `/scratch` free >= 50 GB, MemAvailable >= 12 GiB.
- [ ] Started detached (`setsid nohup ... &`) from a plain terminal; the starting session ended its turn.

## Runs

{{RUN_TABLE}}

## Gates

{{GATE_TABLE}}

## Observations (owner/agent, after the campaign)

-

## End

{{END_SUMMARY}}
