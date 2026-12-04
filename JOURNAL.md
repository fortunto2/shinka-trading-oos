# evo-oos — does out-of-sample follow in-sample along a Shinka trajectory?

Material: ShinkaEvolve-Private-Repo@feature/crypto-portfolio-3x,
`results/shinka_btc_portfolio_3x/2025.11.02102511_portfolio_3x` (100 generations, 84 with metrics,
evaluator `examples/btc_aggressive_3x/evaluate_portfolio.py`, vectorbt, BTC/ETH/SOL perps 1h, OKX data,
window 2025-08-04 00:00 → 2025-11-02 01:00 UTC, 2162 bars).

## 2026-12-04 — harness and known-answer control

What: `rescore.py` re-runs the original evaluator on any 3-month window by freezing `datetime.now`
in the data loader and cutting the data at the window end. Env: python 3.12, numpy 1.26.4,
pandas 2.1.4, vectorbt 0.27.3, pyarrow<18 (pandas 3 / numpy 2 break the Nov-2025 code).
Window reproduced exactly: 2162 bars, same start and end.

Blocker: OKX `funding-rate-history` returns only the last ~3 months (fetched range 2026-09-02 →
2026-12-04), so the 2025 window gets no OKX funding. The funding parquets in the repo are LFS
pointers, not data. Ran two substitutes.

Result (portfolio Sharpe / APR % / max DD %), IS window:

| gen | original (OKX funding, Nov 2025) | Binance funding | no funding |
|---|---|---|---|
| 0  | 1.779 / 66.7 / −10.75 | 1.758 / 66.7 / −10.67 | 1.742 / 66.3 / −10.73 |
| 45 | 2.973 / 91.6 / −9.47  | 2.411 / 69.2 / −9.72  | 2.679 / 78.9 / −9.47  |
| 91 | 3.534 / 99.0 / −5.87  | 2.547 / 62.3 / −6.81  | 2.306 / 55.3 / −8.14  |

Conclusion: the seed reproduces within 1–2% under either substitute, so OHLCV and the evaluator
are reproduced. The evolved generations do not: gen_91 loses 37% of its APR when the funding series
is swapped for the same quantity from another venue. Known-answer control is NOT passed for evolved
programs; that gap is itself evidence that evolution fitted the exact OKX funding series.

Next: get OKX 2025 funding history (OKX historical data download, monthly CSV) to pass the control;
then re-score all 84 generations on the IS window and on 4–5 later 3-month windows (Nov 2025 → Nov
2026) with identical code; measure Spearman(IS, OOS) along the trajectory and per-generation OOS.

## 2026-12-04 — OKX archive funding: known-answer control passed

What: OKX's historical-data page serves monthly funding CSVs from a public endpoint
(`POST /priapi/v5/broker/public/trade-data/download-link`, body `{"module":"3","instType":"SWAP",
"instQueryParam":{"instFamilyList":[...]},"dateQuery":{"dateAggrType":"monthly","begin":ms,"end":ms}}`,
max 6 months per call; files at `static.okx.com/cdn/okex/traderecords/swaprates/monthly/`).
Downloaded BTC/ETH/SOL-USDT-SWAP 2025-07 → 2026-11 (51 files, list in `okx_links.json`).
`rescore.py` gets `FUNDING=okx`. It also recomputes the evaluator's own fitness
(`calculate_robust_calmar_hybrid`, extracted from the evaluator source, not retyped).

Result, IS window (Sharpe / APR / DD, fitness):

| gen | recorded Nov 2025 | re-scored, OKX archive |
|---|---|---|
| 0  | 1.779 / 66.70 / −10.75, fit 3.268  | 1.772 / 66.34 / −10.75, fit 3.250 |
| 45 | 2.973 / 91.63 / −9.47, fit 9.498   | 2.966 / 91.32 / −9.47, fit 9.465 |
| 68 | 3.234 / 77.93 / −6.67              | 3.227 / 77.71 / −6.67 |
| 91 | 3.534 / 99.02 / −5.87, fit 16.553  | 3.531 / 98.91 / −5.87, fit 16.534 |

Over all 84 generations of run 2025.11.02102511: fitness relative error median 0.52%, p90 2.5%,
max 19% (one generation). Control passed. The residual is the OHLCV refetch (candles differ in the
last digits), not the funding.

Conclusion: the funding-sensitivity in the previous entry is real, not a harness bug: with the
exact OKX series gen_91 is 98.9% APR, with Binance's series for the same contracts 62.3%.

## 2026-12-04 — run 1 (2025.11.02102511): IS vs 4 OOS windows

What: all generations re-scored on IS (2025-08-04 → 11-02) and four consecutive, non-overlapping
3-month windows after it (→ 2026-01-31, → 05-01, → 07-30, → 10-28), 2162 bars each, same code,
OKX funding. 84 of 100 generations evaluate on every window. `analyze.py out 2025.11.02102511`.

Result:
- Champion trajectory (best-so-far IS fitness): gen 0 → 18 → 38 → 45 → 47 → 68 → 91,
  IS fitness 3.25 → 16.53 (5.1×).
- Every champion has negative OOS fitness (−100 = loss) in at least 2 of 4 windows; gen_91 in 3 of 4.
- gen_91 vs seed gen_0, OOS Sharpe per window: −0.69/−1.27/+1.42/−2.65 vs −2.28/−1.96/−0.55/−1.15.
  APR: −15.9/−28.0/+28.2/−35.9 vs −57.3/−58.0/−19.1/−28.9. The champion loses less than the seed
  (drawdown roughly halved) but loses money in 3 of 4 windows.
- Spearman(IS, OOS) over the 84 generations, fitness: +0.12, +0.02, +0.45 (p 2e-5), +0.17;
  Sharpe: +0.15, −0.34 (p 0.001), +0.55, +0.08. Mean-of-OOS fitness vs IS: +0.45 (p 2e-5);
  mean-of-OOS Sharpe vs IS: +0.16 (p 0.15).
- Rank of IS champion among 84 by OOS fitness: 8, 3, 2, 6 (seed: 8, 3, 22, 6; ties at −100 inflate
  both).

Conclusion: IS fitness grew 5× along the trajectory; OOS stayed negative in most windows. The
positive rank correlation is driven by one window (May–Jul 2026) and by the drawdown term: evolved
programs trade less aggressively and lose less, which the fitness rewards, without becoming profitable.

Next: run 2 (2025.11.02040558) as replicate. Its evaluator version is 547b7f8 (no slippage), so it
must be re-scored with that version (checked: gen_0 1.028 vs recorded 1.008, gen_1 3.331 vs 3.314).

## 2026-12-04 — run 2 (2025.11.02040558) with its own evaluator; funding substitution on both runs

What: run 2 re-scored with evaluator commit 547b7f8 (`EVAL_DIR`), 5 windows. Both runs re-scored on
IS with `FUNDING=binance` and `FUNDING=none`. Outputs: `out/`, `out_r2old/`.

Result:
- Run 2 control: 75 gens, fitness rel. error median 0.83%, p90 1.4%, max 14%. Passed.
- Run 2 champion gen_14, IS fitness 1.03 → 9.93 (APR 36.8 → 127.8%), never improved after gen 14.
  OOS APR −54.9/−52.9/+28.3/−24.0 vs seed −79.1/+58.0/+15.6/−20.6.
- Mean OOS APR seed/champion: run 1 −40.8/−12.9 (champion rank 10/84), run 2 −6.5/−25.9 (rank 58/75).
  Sign of the OOS effect of evolution differs between runs; IS gain does not.
- Share of generations profitable: IS 75%/80%; OOS windows run 1 8/2/25/6%, run 2 19/11/51/17%.
  Profitable in ≥3 of 4 OOS windows: run 1 gen 37, 38; run 2 gen 30, 80. None was selected.
- Spearman(IS, OOS) run 2: fitness −0.18/−0.03/+0.46/−0.15, mean-of-OOS +0.24 (p 0.04).
- Funding substitution: seeds move ≤0.4 pp APR in all four cases. ρ(IS fitness, APR loss):
  run 1 binance +0.24 (p 0.027), none +0.29 (p 0.007); run 2 binance +0.26 (p 0.024), none +0.21
  (p 0.073). Champion APR: run 1 98.9 → 62.3 / 55.3; run 2 127.8 → 117.6 / 112.8. Under every
  substitute a different generation is IS champion.
- Buy-and-hold EW: IS +5.7%, OOS −30.0/−18.0/−14.1/+30.0%.

Conclusion: in-sample progress of the evolution is not a learning curve. The funding test is a weak but
in-sample-only signal (|ρ|≈0.25, same in both runs).

Next: paper draft `paper/main.tex` (builds clean with tectonic), adversarial review, then the user
decides on public release (repo is private) and arXiv.

## 2026-12-04 — adversarial review, second-pass statistics (`stats2.py`)

What: hostile review of the draft found the fitness-based OOS correlations driven by −100 ties
(run 1: 77/82/63/79 of 84 per OOS window), annualised APR misused for comparisons, and the funding
diagnostic confounded by return level. Recomputed on raw 3-month returns, compounded over OOS1–4.

Result:
- Compounded OOS, seed/champion: run 1 −42.9/−15.8% (champion 89th pct), run 2 −25.5/−32.2% (13th).
  Buy-and-hold EW compounded −35.9%.
- ρ(IS return, compounded OOS): run 1 −0.03 (p 0.77), run 2 −0.28 (p 0.016).
  ρ(IS fitness, compounded OOS): run 1 +0.26 (p 0.015), run 2 +0.06 (p 0.61).
- Top IS-fitness decile, median compounded OOS: run 1 −19.6% vs all −41.0%; run 2 −33.0% vs −21.3%.
- Profitable in ≥3 of 4 OOS: run 1 two gens vs permutation null 0.18 (P 0.009); run 2 two vs 2.56.
- Funding substitution: partial ρ(IS fitness, loss | IS return) −0.16…+0.03, none significant;
  ρ(loss, compounded OOS) |≤0.14|. Diagnostic fails at population level; only run 1's champion is
  clearly sensitive (−5.8 / −7.0 pp of 18.5% IS return).
- Gençay 2608.27734 abstract read: it traces best IS Sharpe vs a deflation threshold per trial and
  reports OOS collapse. Closer than its title suggested; positioned as the closest work.

Conclusion: the paper's claim is narrowed to "in-sample progress did not predict OOS returns in these
two runs"; funding test reported as a negative result. Draft rewritten.
