# env/v1, env/v2: B2.v2 Phase B1/B2 tooling

See `../../pins/PIN-20261201-1.md` for the pin set. The build log of the original env build is not published.
Sequence: `create_env_v1.sh` -> `build_tenpy_v1.sh` -> `verify_v1.sh` -> `lock_env_v1.sh`, then `../collect_logs.sh`.

- `env/v1/environment-v1.yml`: spec of env `tenpyv1bench` (exact pins copied from `ENV-20261201-1`, plus the compiler activation packages).
- `env/v1/{create_env_v1,build_tenpy_v1,verify_v1,lock_env_v1}.sh`, `env/v1/compare_envs.py`: B1 steps.
- `env/v2/{clone_tenpy_v2,verify_v2}.sh`, `env/lasyten_campaign_build.sh`, `env/v2/lasytenconfig.yaml`: B2 steps.
- `env/b2_common.sh` (guard, audit wrapper, pins), `env/verify_b2_env.py` (verification + smoke), `env/collect_logs.sh`, `env/diag/` (probes behind finding F1).
- Every script writes its full log to `<work dir>/logs/` (`tenpyv1bench_work`, `tenpyv2bench_work`); `env/collect_logs.sh` copies them to `builds/logs/`.
