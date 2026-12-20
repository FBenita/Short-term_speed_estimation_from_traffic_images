"""Compare leave-one-pair-out estimates with the full model, the pair's own profile and the profile borrowed
from the donor pair. Usage: python lopo_compare.py <ablation_dir> <bench_dir>"""
import os, sys
import numpy as np
import pandas as pd
from scipy import stats

A, B = sys.argv[1], sys.argv[2]


def dm(e1, e2):
    d = np.square(e1) - np.square(e2); n = len(d); dc = d - d.mean()
    lag = int(np.floor(4 * (n / 100) ** (2 / 9))); lrv = dc @ dc / n
    for k in range(1, lag + 1):
        lrv += 2 * (1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / n
    s = d.mean() / np.sqrt(lrv / n); return float(s), float(2 * (1 - stats.norm.cdf(abs(s))))


rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))
mae = lambda e: float(np.mean(np.abs(e)))
L = pd.read_csv(os.path.join(A, 'lopo_predictions.csv'), parse_dates=['Timestamp'])
F = pd.read_csv(os.path.join(A, 'ablation_predictions.csv'), parse_dates=['Timestamp'])
F = F[F.variant == 'full_m2'][['detector', 'route', 'Timestamp', 'Camera_id', 'pred']].rename(columns={'pred': 'full'})
Bn = pd.read_csv(os.path.join(B, 'test_week_current_speed.csv'), parse_dates=['Timestamp'])
Bn['detector'] = Bn.detector.map({'Mask R-CNN': 'maskrcnn', 'DETR': 'detr'})
Bn['route'] = Bn.direction.map({'North': 'b_Woodlands', 'South': 'b_PIE'})
prof = Bn[['detector', 'route', 'Timestamp', 'Camera_id', 'profile', 'observed']]

W = L.pivot_table(index=['detector', 'route', 'left_out', 'donor', 'Timestamp', 'Camera_id', 'y'],
                  columns='treatment', values='pred').reset_index()
W = W.merge(F, on=['detector', 'route', 'Timestamp', 'Camera_id'])
W = W.merge(prof, on=['detector', 'route', 'Timestamp', 'Camera_id'])
donor = prof.rename(columns={'Camera_id': 'donor', 'profile': 'donor_profile', 'observed': 'donor_obs'})
W = W.merge(donor, on=['detector', 'route', 'Timestamp', 'donor'])
assert np.allclose(W.y, W.observed), 'reference mismatch'

rows, tests = [], []
for (det, route, cam), g in W.groupby(['detector', 'route', 'left_out'], sort=False):
    g = g.sort_values('Timestamp'); y = g.y.values
    atyp = np.abs(y - g.profile.values) > 10
    r = dict(detector=det, route=route, left_out=cam, donor=g.donor.iloc[0], n=len(g), n_atyp=int(atyp.sum()),
             mean_speed=y.mean(), donor_mean_speed=g.donor_obs.mean())
    for name, p in (('lopo_nearest', g.nearest), ('lopo_noloc', g.noloc), ('full', g.full),
                    ('own_profile', g.profile), ('donor_profile', g.donor_profile)):
        e = y - p.values
        r[f'{name}_rmse'] = rmse(e); r[f'{name}_mae'] = mae(e); r[f'{name}_bias'] = float(np.mean(p.values - y))
        r[f'{name}_rmse_atyp'] = rmse(e[atyp]) if atyp.any() else np.nan
    rows.append(r)
    for a in ('lopo_nearest', 'lopo_noloc'):
        ea = y - g[a.split('_')[1]].values
        s, p = dm(ea, y - g.donor_profile.values)
        tests.append(dict(detector=det, route=route, left_out=cam, test=f'{a} vs donor_profile', stat=s, p=p))
        s, p = dm(ea, y - g.full.values)
        tests.append(dict(detector=det, route=route, left_out=cam, test=f'{a} vs full', stat=s, p=p))

R, T = pd.DataFrame(rows), pd.DataFrame(tests)
R.to_csv(os.path.join(A, 'lopo_summary.csv'), index=False); T.to_csv(os.path.join(A, 'lopo_dm_tests.csv'), index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
cols = ['detector', 'route', 'left_out', 'donor', 'mean_speed', 'donor_mean_speed'] + \
       [f'{m}_rmse' for m in ('lopo_nearest', 'lopo_noloc', 'full', 'own_profile', 'donor_profile')]
print(R[cols].round(2).to_string())
print(R[['detector', 'route', 'left_out'] + [f'{m}_bias' for m in ('lopo_nearest', 'lopo_noloc', 'full', 'donor_profile')] +
        [f'{m}_rmse_atyp' for m in ('lopo_nearest', 'full', 'own_profile', 'donor_profile')] + ['n_atyp']].round(2).to_string())
print(T.round(4).to_string())
