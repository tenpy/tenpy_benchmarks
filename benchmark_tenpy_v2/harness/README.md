# harness/: benchmark harness (round-4 version; sections for rounds 1-4 below)

This directory is the round-4 version (U(1), thread sets, `status.py`; B3.r4U1 and B6.r4U1T). Rounds 1-3 (B2: no symmetry) were run with
an earlier version of the harness, which is kept in `../harness_b2/`: **use `../harness_b2/` for the B2 rounds 1-3 and this directory for
round 4.** The next section describes the round-1 setup, which the later rounds extend; the script table lists the roles of the files (B2 file names).

## Round 1 (B2.r1A: tenpy v1 vs tenpy v2 as shipped, no symmetry)

Full description, values and protocol: `local plan EXEC_PLAN_round1_optionA.md`. All scripts run with the pinned env pythons as
`<python> -I -B <script>` (no PYTHONPATH, no bytecode writes). Data never goes under home. Config JSON files contain `${BENCH_WORK}`, `${BENCH_ENV_V1}`,
`${BENCH_ENV_V2}`, `${BENCH_SCRATCH}` placeholders that are expanded from the environment (`common.expand_vars`); see the top-level README.

| Script | Role |
|---|---|
| `harness_b2/campaign.py` (round 1-3), `harness/campaign.py` (round 4) | runs the matrix (`benchmarks/B2/matrix_round1.json`) sequentially: G1 preflight, 3 rounds, v1 extension, reruns; shield, marker file, snapshots, `CAMPAIGN.md` |
| `harness/run_one.py` | one run: idle gate, driver under `taskset -c 3` in a clean env, 1 Hz monitor, timeout and memory guard, `result.json`, copy to results |
| `harness/machine.py` | idle gate, agent/deny-list process checks, CPU shield |
| `harness/common.py` | IDs, UTC, write-once JSON, /proc readers, hardware snapshot, progress assembly |
| `benchmarks/B2/driver.py` | code-agnostic driver (warm-up miniature, G0, ladder, timed `engine.sweep`, level blocks) |
| `benchmarks/B2/adapter_v1.py`, `adapter_v2.py` | API translation; v2 verifies `v2_adaptations: none` |
| `benchmarks/B2/gate.py` | ED, G1, G2, G4 |
| `benchmarks/B2/params_round1.json`, `matrix_round1.json`, `round1_config.json` | problem/engine/schedule; run matrix; code paths and process env |
| `analysis/b2_report.py` | F-tables and figures with run-ID sidecars |
| `campaigns/TEMPLATE_round1_optionA.md`, `DEVIATIONS_round1_optionA.md` | campaign log template and the deviation list copied into it |

Dry run (seconds, L <= 10, record-only gates, results under `.../b2r1/results/dryrun/`):
`$BENCH_ENV_V2/bin/python -I -B harness_b2/campaign.py --dry --phase all --config benchmarks/B2/round1_config.json --params benchmarks/B2/params_round1.json --matrix benchmarks/B2/matrix_round1.json`
(from `benchmark_tenpy_v2/`; round 1 needs `harness_b2/`; round 4: `harness/campaign.py --dry --phase all` with its defaults)

Stopping a running campaign: `kill -TERM <pid>` (pid is in `.../b2r1/MEASUREMENT_ACTIVE`). campaign.py forwards SIGTERM to
run_one.py, which kills the driver's process group (status `interrupted`, finished levels kept); the shield is then restored
and the marker removed. Never use `kill -9` on campaign.py: the shield would not be restored and the marker would stay.
Idle-gate thresholds can be overridden per campaign with `--gate-threshold KEY=VALUE` (e.g. `swap_pages_max=64`); the
values used are recorded in every `gate_pre.json`. Defaults are the plan values (EXEC_PLAN section 6).

## Round 2 (B2.r2M: tenpy v1 vs tenpy v2-matched) additions

Plan: `local plan EXEC_PLAN_round2_v2matched.md`. Defaults of
`campaign.py` are now the round-2 files (`params_round2.json`, `matrix_round2.json`, `round2_config.json`; round 1 stays reproducible
with `--config/--params/--matrix` of round 1).

- `benchmarks/B2/adapter_v2m.py`: arm `v2m` (F1 explicit contraction order, F2 float64 MPO); enforced G0 via `g0_enforced()` / `level_check()`.
- Resume: `campaign.py --resume <campaign dir>`; `--supervise` restarts the campaign with `--resume` after an abnormal death (max 3).
  State: `campaign_state.json`, `runs.jsonl`, `shield_state.json` (persisted CPU masks; manual restore: `python -I -B harness/machine.py restore-shield <file>`).
- `analysis/plots/b2r2_plots.py`: figure set `PLOT-B2r2M-<date>-1` into `$BENCH_PLOTS/<folder>/` (plots are not published) (+ INDEX.md row).
- Stopping: `kill -TERM <pid>` is clean and resumable; `kill -9` leaves a stale marker and possibly orphans, which the next `--resume` repairs.

## Round 4 (B3.r4U1 stage 1 single core, B6.r4U1T stage 2 threads: U(1), arms v1u / v2a / v2f)

Plan: `local plan BENCH_PLAN_round4_U1.md`; runbook (launch, resume, status, stop): `local plan EXEC_PLAN_round4.md`. Defaults of `campaign.py` are now the round-4 files
(`benchmarks/B3/params_round4.json`, `round4_config.json`, `matrix_round4_s1.json`; stage 2 `--matrix .../matrix_round4_s2.json`, Phase D `matrix_round4_phaseD.json`).
- Thread sets per N (`round4_config.json: thread_sets`): CPU set, harness CPU, idle-gate CPUs, shield per N; `--dry` uses `dry_thread_sets` (never a benchmark CPU).
- `benchmarks/B3/`: driver, gate (`g1 g2u eq gt g4 ed`), adapters `v1u`, `v2u` (v2a, v2f), `make_params.py`, `make_matrices.py`.
- `harness/status.py <campaign dir> [--light]`: read-only status for the 15-min post.
- The config schema of round 4 (`thread_sets`) differs from rounds 1-3; those are run with `../harness_b2/` (the round-3 harness).
