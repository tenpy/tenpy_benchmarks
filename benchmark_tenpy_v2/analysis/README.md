# analysis/

Report and plot-making code. **No plots, figures or result data are published in this repository.** Every script reads a campaign directory
that you produced with `harness/campaign.py` and writes tables / figures / manifests (with sha256 of every source file) to an output directory
outside the repository (`--out-dir`, default `$BENCH_PLOTS/<set>`, default root `./benchmark_plots`); nothing is embedded in the scripts.

| Script | Input | Output |
|---|---|---|
| `b2_report.py` | B2 campaign dir (rounds 1-3) | F-tables and figures with run-ID sidecars under `<campaign>/analysis/<UTC>/` |
| `plots/b2r2_plots.py`, `plots/b2r3_plots.py` | round-2 / round-3 campaign dir | figure set `PLOT-B2r2M-<date>-1` / `PLOT-B2r3Mirror-<date>-1` |
| `b3_report.py` | round-4 stage-1 campaign dir (B3.r4U1) | stage-1 tables, figure set `PLOT-B3r4U1-<date>-1`, manifest |
| `b6_report.py` | round-4 stage-2 campaign dir (B6.r4U1T) | thread-scaling tables, figure set `PLOT-B6r4U1T-<date>-1` |

Usage: `python3 -I -B analysis/<script>.py --campaign-dir <dir> --date YYYYMMDD [...]` (docstrings list all options; needs numpy, matplotlib).
`b3_report.py` / `b6_report.py` can re-derive gate outcomes under a rule written after seeing the data (`--regate`, `--derive-regate`; see
the rules r4-16 / r4-17 are summarised in the docstrings of the two scripts). `--regate` takes a gate re-derivation file; `b6_report.py --derive-regate` writes the r4-17 one, the r4-16 file for stage 1 was produced by a local script that is not included. Both files are optional: without `--regate` the stored gate files are used. The DEVIATIONS logs named in the configs are not provided either (the harness shows `(missing)`). Figures and per-campaign outputs are never committed (`.gitignore`). The round-1 plot script of the original work is not included (`b2_report.py` makes the round-1 tables and figures).
