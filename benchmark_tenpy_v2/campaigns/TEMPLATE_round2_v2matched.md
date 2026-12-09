# CAMPAIGN {{CAMPAIGN_ID}}: B2 round 2, B2.r2M (tenpy v1 vs tenpy v2-matched, no symmetry)

<!-- Written by harness/campaign.py from campaigns/TEMPLATE_round2_v2matched.md and rewritten after every run, at every
     interruption/resume and at the end. Fields in {{...}} are filled by the harness.
     Sections marked (owner/agent) are filled by hand AFTER the campaign, never during it. -->

| | |
|---|---|
| Campaign ID | `{{CAMPAIGN_ID}}` (scheme `C-<UTC>-b2r2M-<phase>`; dry runs `DRY-...`) |
| Phase | `{{PHASE}}` (preflight = G1 exactness; main = 3 interleaved rounds + reruns) |
| Plan | `B2.v2` + `EXEC_PLAN_round1_optionA.md` + `EXEC_PLAN_round2_v2matched.md` (owner decision 2026-12-03: matched-work round) |
| Guide | `GUIDE.v1` (deviations: plan B2.v2 section 10, EXEC_PLAN round 1 section 11 and round 2 section 9, copied below before any result is looked at, R4) |
| Tier | `{{TIER}}` |
| Pin | `{{PIN_ID}}` (`{{PIN_FILE}}`, sha256 `{{PIN_SHA}}`), same pin, envs and process environment as round 1 |
| Harness | `{{HARNESS_PATH}}` @ `{{HARNESS_SHA}}` (branch `{{HARNESS_BRANCH}}`, clean: {{HARNESS_CLEAN}}) |
| Params / matrix / config | `params_round2.json` sha256 `{{PARAMS_SHA}}`; `matrix_round2.json` sha256 `{{MATRIX_SHA}}`; `round2_config.json` sha256 `{{CONFIG_SHA}}` |
| Envs | v1 `{{ENV_V1}}` (lock sha256 `{{LOCK_V1_SHA}}`), v2-matched `{{ENV_V2}}` (lock sha256 `{{LOCK_V2_SHA}}`) |
| Code checks | {{CODE_CHECKS}} |
| Started (UTC) | {{START_UTC}} by `{{STARTED_BY}}`; commands of every segment: `{{COMMAND}}` |
| Not after (UTC) | {{NOT_AFTER}} |
| Results | `{{RESULTS_DIR}}` (run dirs `R-B2-*`, gates `gates/`, logs `campaign.log`, `runs.jsonl`, `campaign_state.json`, snapshots `hardware_*.json`) |
| Machine | the benchmark host; benchmark CPU 3 (sibling 11 kept free), harness on CPU 0; shield `{{SHIELD}}` (state persisted in `shield_state.json`); gate mode `{{GATE_MODE}}` (window {{GATE_WINDOW}} s) |

## What is measured (R5, copied from EXEC_PLAN_round2_v2matched section 2)

Wall time per plateau sweep of finite two-site DMRG (`engine.sweep(optimize=True, meas_E_trunc=False)`), open Heisenberg chain
L = 40, S = 1/2 and S = 1, no symmetry, identical D ladder (S = 1/2: 16 ... 1024, S = 1: 16 ... 512), sweeps, k = 3 Lanczos and
thresholds in both codes. tenpy v2 runs **matched** (`v2_adaptations: ["F1:explicit_order_v1", "F2:float64_mpo"]`): its
`TwoSiteH` matvec is contracted in v1's order theta.Lp, .W0, .W1, .Rp (cost chi^3 instead of the full-operator chi^4 d^4 w of the
shipped definition order, 05-investigation F1) and its MPO is cast to float64 after asserting max|Im W| == 0 exactly (F2), so the
MPS stays float64. Both adaptations use public lasyten/tenpy API plus one class attribute and the semi-private `model._H_MPO`;
G0 verifies them in every run (enforced). The result answers "what the v2 tensor layer costs at the same work as v1", **not**
"what a user of v2 at the pin gets today" (that is round 1, option A, with n = 3 at D <= 64 / 32).

## Deviations (copied before results are looked at, R4)

{{DEVIATIONS}}

## Hardware / process snapshot at start

See `hardware_start.json`. Summary: {{HW_SUMMARY}}
Agent-tooling processes at start: {{AGENTS_START}}

## Interruptions and resumes (written by the harness)

{{EVENTS}}

Resume command (exact, from the exec plan runbook): `systemd-run --user --unit=b2r2m-campaign-resume ... campaign.py --resume {{RESULTS_DIR}}`.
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
