"""Propagation of detection errors: perturb the test-week image features of the trained M2 XGB model.

For each image (row) and each camera group (own, upstream neighbour, downstream neighbour), the count is
multiplied by (1 + e), e ~ N(0, s^2), truncated at zero and rounded to a whole vehicle; the density of the same
camera is multiplied by the same factor. The model is trained on unperturbed data (original split and
hyperparameters); only the June test features are perturbed. 20 draws per level s.
Atypical intervals: |observed - historical profile| > 10 km/h.

Usage: python perturb.py <repo_root> <out_dir> <bench_dir>
"""
import os, sys, warnings
warnings.filterwarnings('ignore')
REPO, OUT, BENCH = sys.argv[1], sys.argv[2], sys.argv[3]
sys.argv = [sys.argv[0], REPO, OUT]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablation as A
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import MinMaxScaler

GROUPS = [('X1_Vehicles_no_filter', 'X3_bbratio_no_filter'),
          ('X6_Vehicles_no_filter_cam_idPlus1', 'X8_bbratio_no_filter_cam_idPlus1'),
          ('X10_Vehicles_no_filter_cam_idMinus1', 'X12_bbratio_no_filter_cam_idMinus1')]
LEVELS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]
DRAWS = 20
rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))

bench = pd.read_csv(os.path.join(BENCH, 'test_week_current_speed.csv'), parse_dates=['Timestamp'])
bench['detector'] = bench.detector.map({'Mask R-CNN': 'maskrcnn', 'DETR': 'detr'})
bench['route'] = bench.direction.map({'North': 'b_Woodlands', 'South': 'b_PIE'})

rows = []
for det in ('maskrcnn', 'detr'):
    for route in ('b_Woodlands', 'b_PIE'):
        d = A.load(det, route)
        tr, va, te = d[d.X14_Month < 5], d[d.X14_Month == 5], d[d.X14_Month == 6]
        cats = {c: sorted(tr[c].unique()) for c in A.COLS_TO_OHE}
        enc = {n: A.encode(v, cats) for n, v in (('tr', tr), ('va', va), ('te', te))}
        xcols = [c for c in enc['tr'].columns if c not in ('Timestamp', 'Y_Speed')]
        sx, sy = MinMaxScaler(), MinMaxScaler()
        sx.fit(enc['tr'][xcols].astype(float)); sy.fit(enc['tr'][['Y_Speed']].astype(float))

        def sup(e):
            X = pd.DataFrame(sx.transform(e[xcols].astype(float)), columns=xcols)
            Y = pd.DataFrame(sy.transform(e[['Y_Speed']].astype(float)), columns=['Y_Speed'])
            return A.supervised(X, Y, xcols, A.IMG)

        Str, Sva = sup(enc['tr']), sup(enc['va'])
        m = xgb.XGBRegressor(**A.params_for(det, route), random_state=0)
        m.fit(Str[0], Str[1], eval_set=[Str, Sva], eval_metric='rmse', early_stopping_rounds=10, verbose=False)

        ter = te.reset_index(drop=True).iloc[A.LAG:][['Timestamp', 'Camera_id']]
        b = bench[(bench.detector == det) & (bench.route == route)]
        ter = ter.merge(b[['Timestamp', 'Camera_id', 'profile', 'observed']], on=['Timestamp', 'Camera_id'], how='left')
        assert not ter.profile.isna().any()
        prof = ter.profile.values
        rng = np.random.default_rng(2026)
        for s in LEVELS:
            for k in range(DRAWS if s > 0 else 1):
                e = enc['te'].copy()
                if s > 0:
                    for cnt, den in GROUPS:
                        f = np.clip(1 + rng.normal(0, s, len(e)), 0, None)
                        e[cnt] = np.round(e[cnt] * f); e[den] = e[den] * f
                Xs, Ys = sup(e)
                p = sy.inverse_transform(m.predict(Xs).reshape(-1, 1)).astype(int).ravel()
                y = np.round(sy.inverse_transform(Ys.values.reshape(-1, 1)).ravel())
                assert np.allclose(y, ter.observed.values)
                atyp = np.abs(y - prof) > 10
                ea = y - 0.5 * (p + prof)
                rows.append(dict(detector=det, route=route, level=s, draw=k, rmse=rmse(y - p),
                                 rmse_typ=rmse((y - p)[~atyp]), rmse_atyp=rmse((y - p)[atyp]),
                                 avg_rmse=rmse(ea), avg_rmse_atyp=rmse(ea[atyp]),
                                 profile_rmse=rmse(y - prof), profile_rmse_atyp=rmse((y - prof)[atyp])))
            r = pd.DataFrame(rows); r = r[(r.detector == det) & (r.route == route) & (r.level == s)]
            print(f'{det:8s} {route:12s} s={s:<4} RMSE {r.rmse.mean():.2f} atyp {r.rmse_atyp.mean():.2f} '
                  f'(profile {r.profile_rmse.iloc[0]:.2f}, atyp {r.profile_rmse_atyp.iloc[0]:.2f}) '
                  f'avg {r.avg_rmse.mean():.2f}', flush=True)

R = pd.DataFrame(rows)
R.to_csv(os.path.join(OUT, 'perturbation_draws.csv'), index=False)
S = R.groupby(['detector', 'route', 'level']).agg(['mean', 'std']).drop(columns='draw', level=0)
S.to_csv(os.path.join(OUT, 'perturbation_summary.csv'))
