# Re-scoring an LLM-driven trading-strategy evolution a year later

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24819365.svg)](https://doi.org/10.5281/zenodo.24819365)

Two [ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve) runs from November 2025 evolved a
3×-leveraged BTC/ETH/SOL perpetual-futures strategy on one three-month window of hourly OKX data.
This repository re-scores **every generation**, unchanged, on the four three-month windows that
followed (Nov 2025 → Oct 2026), after reproducing the original evaluator against the fitness recorded
at search time.

| | Run 1 | Run 2 |
|---|---|---|
| In-sample fitness, seed → champion | 3.25 → 16.53 (×5.1) | 1.03 → 9.93 (×9.6) |
| Champion: later windows with a loss | 3 of 4 | 3 of 4 |
| Compounded 4-window return, seed / champion | −42.9% / −15.8% | −25.5% / −32.2% |
| Spearman(IS return, compounded OOS return) | −0.03 | −0.28 |
| Known-answer control (median rel. error of IS fitness) | 0.52% | 0.83% |

Paper: [`paper/main.pdf`](paper/main.pdf) (source `paper/main.tex`), also archived as a preprint: [doi:10.5281/zenodo.24822021](https://doi.org/10.5281/zenodo.24822021). Lab notes with every run and dead end:
[`JOURNAL.md`](JOURNAL.md).

## Contents

| Path | What |
|---|---|
| `runs/<run>/gen_N/` | Each generation's program (`main.py`), the LLM's patch (`edit.diff`) and the metrics Shinka recorded (`results/metrics.json`) |
| `runs/<run>/experiment_config.yaml`, `meta_*.txt` | Search configuration and Shinka's meta-recommendations |
| `evaluator/current`, `evaluator/547b7f8` | The evaluator as used by run 1 and run 2 (run 2's predates the slippage model) |
| `rescore.py` | Re-runs the original evaluator on any 3-month window (freezes `now`, cuts data at the end) |
| `analyze.py`, `stats2.py` | Champion trajectories, rank correlations, compounded returns, funding-substitution statistics |
| `out/`, `out_r2old/` | All re-scored metrics (run 1, run 2), per window, plus funding substitutions (`pert_*`) |
| `fetch_okx_funding.py` | Downloads OKX's public monthly funding-rate archive (OKX's API keeps only ~3 months) |

## Reproduce

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python fetch_okx_funding.py              # funding archive → okx_funding/
FUNDING=okx .venv/bin/python -I rescore.py runs/2025.11.02102511_portfolio_3x 2025-11-02T01:00:00 ka.json gen_0 gen_91
# gen_0 fitness 3.25, gen_91 16.53 (recorded: 3.268, 16.553)
./runall.sh && ./run2.sh                           # all generations, all windows (~30 min, 5 processes)
.venv/bin/python -I stats2.py
```

OHLCV is re-fetched from OKX through `ccxt`; candles can differ in the last digits from the
November 2025 fetch, which is the residual in the control.

## License

Code: MIT. Data and paper: CC BY 4.0. The search framework is ShinkaEvolve (Sakana AI, Apache 2.0).

## Cite

See `CITATION.cff`.
