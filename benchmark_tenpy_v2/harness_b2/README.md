# harness_b2/: harness version of B2 rounds 1-3

`campaign.py`, `run_one.py`, `machine.py`, `common.py` in the state of B2 round 3 (the final B2 version; rounds 1 and 2 ran with its predecessors, round-3 changes are additive: resume/supervise, 3-arm blocks) (single benchmark CPU 3, one benchmark process
at a time; configs `benchmarks/B2/round{1,2,3}_config.json`), with the same path scrubbing as `../harness/` (config `${BENCH_*}` placeholders,
`BENCH_SCRATCH`, home check). The harness in `../harness/` is the later round-4 version (multi-CPU thread sets, `status.py`); its configs have a
different schema (`thread_sets`), so **rounds 1-3 are run with this directory**, round 4 with `../harness/`.
The defaults of `campaign.py` here are the round-3 files (`params_round3.json`, `matrix_round3.json`, `round3_config.json`); pass
`--config/--params/--matrix` of round 1 or 2 for those. Behaviour, options, exit codes and the stop/resume rules are those of `../harness/README.md`
(sections "Round 1" and "Round 2"); plans: `local plan EXEC_PLAN_round{1,2,3}_*.md`.

```bash
export BENCH_WORK=... BENCH_ENV_V1=... BENCH_ENV_V2=... BENCH_SCRATCH=...     # see ../README.md
nice -n 19 $BENCH_ENV_V2/bin/python -I -B harness_b2/campaign.py --dry --phase all     # from `benchmark_tenpy_v2/`; seconds, L <= 10
```
