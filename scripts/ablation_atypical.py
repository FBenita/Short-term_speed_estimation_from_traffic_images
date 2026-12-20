"""Split ablation errors into typical/atypical intervals (|profile error| > 10 km/h) and run DM tests.

Usage: python ablation_atypical.py <ablation_dir> <bench_dir>
"""
import os, sys
import numpy as np
import pandas as pd
from scipy import stats

A, B = sys.argv[1], sys.argv[2]


def dm_test(e1, e2):
    d = np.square(e1) - np.square(e2); n = len(d); dc = d - d.mean()
    lag = int(np.floor(4 * (n / 100) ** (2 / 9)))
    lrv = np.dot(dc, dc) / n
    for k in range(1, lag + 1):
        lrv += 2 * (1 - k / (lag + 1)) * np.dot(dc[k:], dc[:-k]) / n
    s = d.mean() / np.sqrt(lrv / n)
    return float(s), float(2 * (1 - stats.norm.cdf(abs(s))))


rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))
P = pd.read_csv(os.path.join(A, 'ablation_predictions.csv'), parse_dates=['Timestamp'])
P['detector'] = P.detector.map({'maskrcnn': 'Mask R-CNN', 'detr': 'DETR'})
P['direction'] = P.route.map({'b_Woodlands': 'North', 'b_PIE': 'South'})
bench = pd.read_csv(os.path.join(B, 'test_week_current_speed.csv'), parse_dates=['Timestamp'])
bench = bench[['detector', 'direction', 'Timestamp', 'Camera_id', 'observed', 'profile', 'xgb']]
M = P.merge(bench, on=['detector', 'direction', 'Timestamp', 'Camera_id'], how='inner')

rows, tests = [], []
for (det, dirn), g in M.groupby(['detector', 'direction'], sort=False):
    full = g[g.variant == 'full_m2'].sort_values(['Camera_id', 'Timestamp'])
    print(f'{det} {dirn}: n={len(full)} of {len(P[(P.detector==det)&(P.direction==dirn)&(P.variant=="full_m2")])}; '
          f'y==observed {np.mean(full.y == full.observed):.3f}; pred==saved xgb {np.mean(full.pred == full.xgb):.3f}; '
          f'|pred-saved|>2 share {np.mean(np.abs(full.pred - full.xgb) > 2):.3f}')
    ep = (full.observed - full.profile).values
    atyp = np.abs(ep) > 10
    rows.append(dict(detector=det, direction=dirn, variant='profile', rmse_all=rmse(ep), rmse_typ=rmse(ep[~atyp]),
                     rmse_atyp=rmse(ep[atyp]), n_atyp=int(atyp.sum())))
    errs = {}
    for v, gv in g.groupby('variant', sort=False):
        gv = gv.sort_values(['Camera_id', 'Timestamp'])
        e = (gv.y - gv.pred).values; errs[v] = e
        rows.append(dict(detector=det, direction=dirn, variant=v, rmse_all=rmse(e), mae_all=float(np.mean(np.abs(e))),
                         rmse_typ=rmse(e[~atyp]), rmse_atyp=rmse(e[atyp]), n_atyp=int(atyp.sum())))
    for a, b in (('location', 'full_m2'), ('location', 'counts'), ('density', 'full_m2'), ('image_only', 'location')):
        s, p = dm_test(errs[b], errs[a])
        tests.append(dict(detector=det, direction=dirn, test=f'{b} vs {a}', stat=s, p=p))
    s, p = dm_test(errs['location'], ep)
    tests.append(dict(detector=det, direction=dirn, test='location vs profile', stat=s, p=p))

R, T = pd.DataFrame(rows), pd.DataFrame(tests)
R.to_csv(os.path.join(A, 'ablation_typical_atypical.csv'), index=False)
T.to_csv(os.path.join(A, 'ablation_dm_tests.csv'), index=False)
pd.set_option('display.width', 220)
print(R.round(2).to_string()); print(T.round(4).to_string())
