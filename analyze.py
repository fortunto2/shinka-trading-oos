"""Turn the re-scored generations into the paper's numbers and figure.

Usage: analyze.py <out_dir> <run_prefix> [orig_results_dir]
Prints a table per window and the in-sample/out-of-sample statistics.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

out_dir, run = Path(sys.argv[1]), sys.argv[2]
orig = Path(sys.argv[3]) if len(sys.argv) > 3 else None
files = sorted(out_dir.glob(f"{run}_*.json"))
W = {f.stem.split("_")[1]: json.loads(f.read_text()) for f in files}
ends = sorted(W)
IS = ends[0]


def gnum(g):
    return int(g.split("_")[1])


gens = sorted(W[IS]["gens"], key=gnum)
valid = [g for g in gens if all("error" not in W[e]["gens"].get(g, {"error": 1}) for e in ends)]
print(f"run {run}: {len(gens)} generations with code, {len(valid)} evaluate on every window")
for e in ends:
    print(f"  window {e}: {W[e]['window'][0][:10]} → {W[e]['window'][1][:10]} ({W[e]['window'][2]} bars)")

# Agreement with the fitness Shinka recorded at the time (known-answer control over all generations)
if orig:
    diffs = []
    for g in valid:
        mf = orig / g / "results" / "metrics.json"
        if mf.exists():
            rec = json.loads(mf.read_text()).get("combined_score")
            if isinstance(rec, (int, float)) and abs(rec) > 1e-9:
                diffs.append(abs(W[IS]["gens"][g]["fitness"] - rec) / abs(rec))
    if diffs:
        d = np.array(diffs)
        print(f"known-answer: {len(d)} gens with recorded fitness; rel. error median {np.median(d):.4f}, "
              f"p90 {np.percentile(d, 90):.4f}, max {d.max():.4f}")


def col(e, key):
    return np.array([W[e]["gens"][g][key] for g in valid], dtype=float)


fit_is = col(IS, "fitness")
sh_is = col(IS, "portfolio_sharpe")
# best-so-far (the champion Shinka would report) by generation index
order = np.argsort([gnum(g) for g in valid])
champ_idx = []
best = -np.inf
for i in order:
    if fit_is[i] > best:
        best = fit_is[i]
        champ_idx.append(i)
print("\nchampion trajectory (generation: IS fitness | OOS fitness per window | OOS Sharpe per window)")
for i in champ_idx:
    oos_f = " ".join(f"{col(e, 'fitness')[i]:7.2f}" for e in ends[1:])
    oos_s = " ".join(f"{col(e, 'portfolio_sharpe')[i]:6.2f}" for e in ends[1:])
    print(f"  {valid[i]:>7}: {fit_is[i]:7.2f} | {oos_f} | {oos_s}")

print("\nSpearman(IS, OOS) across all valid generations")
for e in ends[1:]:
    for key in ("fitness", "portfolio_sharpe"):
        r, p = spearmanr(col(IS, key), col(e, key))
        print(f"  {e} {key:17s} rho={r:+.3f} p={p:.3g}")
oos_mean_sh = np.mean([col(e, "portfolio_sharpe") for e in ends[1:]], axis=0)
r, p = spearmanr(sh_is, oos_mean_sh)
print(f"  mean-of-OOS Sharpe vs IS Sharpe rho={r:+.3f} p={p:.3g}")
r, p = spearmanr(fit_is, np.mean([col(e, "fitness") for e in ends[1:]], axis=0))
print(f"  mean-of-OOS fitness vs IS fitness rho={r:+.3f} p={p:.3g}")

seed = valid.index("gen_0") if "gen_0" in valid else None
top = int(np.argmax(fit_is))
print(f"\nseed gen_0 vs IS champion {valid[top]}:")
for e in ends:
    print(f"  {e}: fitness {col(e, 'fitness')[seed]:7.2f} vs {col(e, 'fitness')[top]:7.2f} | "
          f"Sharpe {col(e, 'portfolio_sharpe')[seed]:5.2f} vs {col(e, 'portfolio_sharpe')[top]:5.2f} | "
          f"APR {col(e, 'portfolio_annual_return_pct')[seed]:7.1f} vs {col(e, 'portfolio_annual_return_pct')[top]:7.1f} | "
          f"DD {col(e, 'portfolio_max_dd_pct')[seed]:6.1f} vs {col(e, 'portfolio_max_dd_pct')[top]:6.1f}")

# rank of the IS champion among all generations, per OOS window
print("\nrank of IS champion among valid generations (1 = best) per OOS window, fitness:")
for e in ends[1:]:
    f = col(e, "fitness")
    print(f"  {e}: {int((f > f[top]).sum()) + 1} / {len(f)}; seed rank {int((f > f[seed]).sum()) + 1}")

json.dump({"valid": valid, "ends": ends,
           "fitness": {e: col(e, "fitness").tolist() for e in ends},
           "sharpe": {e: col(e, "portfolio_sharpe").tolist() for e in ends}},
          open(out_dir / f"{run}_summary.json", "w"))
