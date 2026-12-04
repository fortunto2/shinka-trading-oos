"""Second-pass statistics after review: raw 3-month returns, compounding, nulls, partial correlations."""
import json, sys
import numpy as np
from scipy.stats import spearmanr, rankdata, pearsonr
ends = ['2025-11-02','2026-01-31','2026-05-01','2026-07-30','2026-10-28']
rng = np.random.default_rng(0)
def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz); ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    return pearsonr(ex, ey)
for run, od in [('2025.11.02102511','out'),('2025.11.02040558','out_r2old')]:
    W = {e: json.load(open(f'{od}/{run}_{e}.json'))['gens'] for e in ends}
    gs = sorted([g for g in W[ends[0]] if all('error' not in W[e].get(g, {'error':1}) for e in ends)], key=lambda g:int(g.split('_')[1]))
    tr = {e: np.array([W[e][g]['portfolio_total_return_pct'] for g in gs]) for e in ends}
    fit = {e: np.array([W[e][g]['fitness'] for g in gs]) for e in ends}
    comp = (np.prod([1 + tr[e]/100 for e in ends[1:]], axis=0) - 1) * 100
    fis = fit[ends[0]]; top = int(np.argmax(fis)); s = gs.index('gen_0')
    print(f'== {run} n={len(gs)}')
    print('  -100 ties per window:', [int((fit[e] <= -99.999).sum()) for e in ends])
    print('  IS 3m return seed/champ', round(tr[ends[0]][s],1), round(tr[ends[0]][top],1))
    print('  OOS 3m return seed ', [round(tr[e][s],1) for e in ends[1:]], 'compounded', round(comp[s],1))
    print('  OOS 3m return champ', [round(tr[e][top],1) for e in ends[1:]], 'compounded', round(comp[top],1))
    print('  compounded OOS: median gen', round(np.median(comp),1), 'champ percentile', round((comp < comp[top]).mean()*100), 'seed percentile', round((comp < comp[s]).mean()*100))
    for key, isv in [('IS return', tr[ends[0]]), ('IS fitness', fis)]:
        r, p = spearmanr(isv, comp); print(f'  rho({key}, compounded OOS return) = {r:+.3f} p={p:.3g}')
        print('    per window:', ' '.join(f'{spearmanr(isv, tr[e])[0]:+.2f}(p{spearmanr(isv, tr[e])[1]:.2g})' for e in ends[1:]))
    # null for "profitable in >=3 of 4 OOS windows": shuffle generations independently per window
    prof = np.array([tr[e] > 0 for e in ends[1:]])
    obs = int((prof.sum(0) >= 3).sum())
    null = [int((np.array([rng.permutation(row) for row in prof]).sum(0) >= 3).sum()) for _ in range(20000)]
    print(f'  gens profitable in >=3/4 OOS: {obs}; null mean {np.mean(null):.2f}, P(null>=obs)={np.mean(np.array(null)>=obs):.3f}')
    # champion vs random generation at similar or better IS fitness: placebo
    better = comp[fis >= np.quantile(fis, 0.9)]
    print(f'  compounded OOS of top-decile IS fitness gens: median {np.median(better):.1f} (n={len(better)}), all gens median {np.median(comp):.1f}')
    for F in ['binance','none']:
        p = json.load(open(f'{od}/pert_{F}_{run}.json'))['gens']
        b = tr[ends[0]]; q = np.array([p[g]['portfolio_total_return_pct'] for g in gs])
        loss = b - q
        r1 = spearmanr(fis, loss); r2 = partial_spearman(fis, loss, b)
        print(f'  funding {F}: median loss {np.median(loss):+.2f}pp (3m); rho(IS fit, loss)={r1[0]:+.2f} p={r1[1]:.2g}; partial|IS return={r2[0]:+.2f} p={r2[1]:.2g}; '
              f'rho(loss, compounded OOS)={spearmanr(loss, comp)[0]:+.2f} p={spearmanr(loss, comp)[1]:.2g}; seed loss {loss[s]:+.2f} champ loss {loss[top]:+.2f}')
