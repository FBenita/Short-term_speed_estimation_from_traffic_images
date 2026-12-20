"""Sensitivity of the M2 XGB estimate of current speed to the imputation of missing image features.

  original  - forward then backward fill by camera (as in the notebooks; Table 6)
  ffill_nogap - forward fill only; time stamps of a direction within a gap of one hour or more at any of its
                cameras (plus the two following lags) removed from training and validation
  missing   - no imputation; missing features left missing and handled by XGB's default split direction
Train March-April, validate May, test June (unchanged test rows). Hyperparameters of xgb_m2.

Usage: python imputation.py <repo_root> <out_dir>
"""
import os, sys, warnings
warnings.filterwarnings('ignore')
REPO, OUT = sys.argv[1], sys.argv[2]
sys.argv = [sys.argv[0], REPO, OUT]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablation as A
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats
from sklearn.preprocessing import MinMaxScaler

FEAT = [c for c in ['X1_Vehicles_no_filter', 'X3_bbratio_no_filter', 'X6_Vehicles_no_filter_cam_idPlus1',
                    'X8_bbratio_no_filter_cam_idPlus1', 'X10_Vehicles_no_filter_cam_idMinus1',
                    'X12_bbratio_no_filter_cam_idMinus1']]


def dm(e1, e2):
    d = np.square(e1) - np.square(e2); n = len(d); dc = d - d.mean()
    lag = int(np.floor(4 * (n / 100) ** (2 / 9))); lrv = dc @ dc / n
    for k in range(1, lag + 1):
        lrv += 2 * (1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / n
    s = d.mean() / np.sqrt(lrv / n); return float(s), float(2 * (1 - stats.norm.cdf(abs(s))))


def load(det, route, mode):
    d = pd.read_csv(A.FILES[det])
    d = d[d.Route == route].copy()
    d['Timestamp'] = pd.to_datetime(d['Timestamp'])
    # long gaps (>= 12 consecutive missing time stamps) at any camera of this direction, before filling
    gap_ts = set()
    for cam, g in d.sort_values('Timestamp').groupby('Camera_id'):
        na, ts = g.X1_Vehicles_no_filter.isna().values, g.Timestamp.values
        i = 0
        while i < len(na):
            if na[i]:
                j = i
                while j < len(na) and na[j]:
                    j += 1
                if j - i >= 12:
                    gap_ts.update(pd.to_datetime(ts[i:j]))
                    gap_ts.update(pd.to_datetime(ts[j - 1]) + pd.Timedelta(minutes=5 * k) for k in (1, 2))
                i = j
            else:
                i += 1
    num = [c for c in d.columns if c not in ('Route', 'Camera_id', 'Timestamp', 'X5_Day_name')]
    if mode in ('original', 'ffill_nogap'):
        d[num] = d.groupby('Camera_id')[num].ffill()
    if mode == 'original':
        d[num] = d.groupby('Camera_id')[num].bfill()
    d['hour'] = d.Timestamp.dt.hour
    d['minute'] = d.Timestamp.dt.minute
    d['Y_Speed'] = (d['Y_Speed'] * 3.6).astype(int)
    return d, gap_ts


rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))
rows, tests = [], []
for det in ('maskrcnn', 'detr'):
    for route in ('b_Woodlands', 'b_PIE'):
        hp = A.params_for(det, route)
        errs = {}
        for mode in ('original', 'ffill_nogap', 'missing'):
            d, gap_ts = load(det, route, mode)
            tr, va, te = d[d.X14_Month < 5], d[d.X14_Month == 5], d[d.X14_Month == 6]
            cats = {c: sorted(tr[c].unique()) for c in A.COLS_TO_OHE}
            enc = {n: A.encode(v, cats) for n, v in (('tr', tr), ('va', va), ('te', te))}
            xcols = [c for c in enc['tr'].columns if c not in ('Timestamp', 'Y_Speed')]
            sx, sy = MinMaxScaler(), MinMaxScaler()
            sx.fit(enc['tr'][xcols].astype(float)); sy.fit(enc['tr'][['Y_Speed']].astype(float))
            S = {}
            for n, e in enc.items():
                X = pd.DataFrame(sx.transform(e[xcols].astype(float)), columns=xcols)
                Y = pd.DataFrame(sy.transform(e[['Y_Speed']].astype(float)), columns=['Y_Speed'])
                Xs, Ys = A.supervised(X, Y, xcols, A.IMG)
                ts = e['Timestamp'].iloc[A.LAG:].values
                if mode == 'ffill_nogap' and n in ('tr', 'va'):
                    keep = ~pd.Series(pd.to_datetime(ts)).isin(gap_ts).values
                    Xs, Ys = Xs[keep], Ys[keep]
                S[n] = (Xs, Ys)
            m = xgb.XGBRegressor(**hp, random_state=0)
            m.fit(S['tr'][0], S['tr'][1], eval_set=[(S['tr'][0], S['tr'][1]), (S['va'][0], S['va'][1])],
                  eval_metric='rmse', early_stopping_rounds=10, verbose=False)
            p = sy.inverse_transform(m.predict(S['te'][0]).reshape(-1, 1)).astype(int).ravel()
            y = np.round(sy.inverse_transform(S['te'][1].values.reshape(-1, 1)).ravel())
            e = y - p; errs[mode] = e
            rows.append(dict(detector=det, route=route, mode=mode, n_train=len(S['tr'][0]), n_val=len(S['va'][0]),
                             n_test=len(e), test_rmse=rmse(e), test_mae=float(np.mean(np.abs(e))),
                             n_gap_ts=len(gap_ts)))
            print(f'{det:8s} {route:12s} {mode:12s} train {len(S["tr"][0])} val {len(S["va"][0])} '
                  f'test RMSE {rmse(e):.2f} MAE {np.mean(np.abs(e)):.2f}', flush=True)
        for mode in ('ffill_nogap', 'missing'):
            s, pv = dm(errs[mode], errs['original'])
            tests.append(dict(detector=det, route=route, test=f'{mode} vs original', stat=s, p=pv))

R, T = pd.DataFrame(rows), pd.DataFrame(tests)
R.to_csv(os.path.join(OUT, 'imputation_results.csv'), index=False)
T.to_csv(os.path.join(OUT, 'imputation_dm_tests.csv'), index=False)
print(T.round(4).to_string())
