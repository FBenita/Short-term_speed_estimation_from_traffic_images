"""DM tests for the held-out corridor test (squared loss, Newey-West, as benchmarks.py).
Usage: python transfer_dm.py <out_dir>"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats

OUT = sys.argv[1]


def dm_test(e1, e2):
    d = np.square(e1) - np.square(e2); n = len(d); dc = d - d.mean()
    lag = int(np.floor(4 * (n / 100) ** (2 / 9)))
    lrv = np.dot(dc, dc) / n
    for k in range(1, lag + 1):
        lrv += 2 * (1 - k / (lag + 1)) * np.dot(dc[k:], dc[:-k]) / n
    s = d.mean() / np.sqrt(lrv / n)
    return float(s), float(2 * (1 - stats.norm.cdf(abs(s))))


p = pd.read_csv(os.path.join(OUT, 'transfer_predictions.csv'))
p = p[p.scored]  # cameras with unverified masks are not scored
rows = []
for tgt, g in p.groupby('target', sort=False):
    err = {(m, s): (x.pred - x.y).to_numpy(float) for (m, s), x in g.groupby(['method', 'source'])}
    prof = err[('profile_target', '-')]
    for s in ('North', 'South'):
        for a, b in ((('local_full', s), ('profile_target', '-')),
                     (('transfer_full', s), ('profile_target', '-')),
                     (('transfer_full', s), ('transfer_cal', s)),
                     (('transfer_full', s), ('profile_source', s))):
            st, pv = dm_test(err[a], err[b])
            rows.append(dict(target=tgt, source=s, A=a[0], B=b[0], rmse_A=np.sqrt(np.mean(err[a] ** 2)),
                             rmse_B=np.sqrt(np.mean(err[b] ** 2)), dm=st, p=pv))
r = pd.DataFrame(rows)
r.to_csv(os.path.join(OUT, 'transfer_dm_tests.csv'), index=False)
pd.set_option('display.width', 200)
print(r.round(3).to_string(index=False))
