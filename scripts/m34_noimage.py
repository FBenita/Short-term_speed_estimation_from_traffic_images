"""Open-loop XGB M3/M4 versus the same model without image features (lagged speeds, time and location only).

Shows what the images add when a live speed feed is available. Usage: python m34_noimage.py <repo_root> <out_dir>
"""
import os, sys, ast, warnings
warnings.filterwarnings('ignore')
REPO, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablation as A
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import MinMaxScaler
from scipy import stats

rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))


def dm(e1, e2):
    d = np.square(e1) - np.square(e2); n = len(d); dc = d - d.mean()
    lag = int(np.floor(4 * (n / 100) ** (2 / 9))); lrv = dc @ dc / n
    for k in range(1, lag + 1):
        lrv += 2 * (1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / n
    s = d.mean() / np.sqrt(lrv / n); return float(s), float(2 * (1 - stats.norm.cdf(abs(s))))

rows = []
for det in ('maskrcnn', 'detr'):
    for route, dirn in (('b_Woodlands', 'North'), ('b_PIE', 'South')):
        d = A.load(det, route)
        tr, va, te = d[d.X14_Month < 5], d[d.X14_Month == 5], d[d.X14_Month == 6]
        cats = {c: sorted(tr[c].unique()) for c in A.COLS_TO_OHE}
        enc = {n: A.encode(v, cats) for n, v in (('tr', tr), ('va', va), ('te', te))}
        xcols = [c for c in enc['tr'].columns if c not in ('Timestamp', 'Y_Speed')]
        img_all = [c for c in xcols if c.split('_')[0] in ('X1', 'X3', 'X6', 'X8', 'X10', 'X12')]
        ctx = [c for c in xcols if c not in img_all]
        sx, sy = MinMaxScaler(), MinMaxScaler()
        sx.fit(enc['tr'][xcols].astype(float)); sy.fit(enc['tr'][['Y_Speed']].astype(float))
        un = lambda v: sy.inverse_transform(np.asarray(v, float).reshape(-1, 1)).ravel()

        def build(e, spec):
            X = pd.DataFrame(sx.transform(e[xcols].astype(float)), columns=xcols)
            Y = pd.Series(sy.transform(e[['Y_Speed']].astype(float)).ravel())
            parts = {'M3': [X[xcols].shift(2), X[A.IMG].shift(1)],
                     'M4': [X[xcols].shift(2), X[A.IMG].shift(1), X[A.IMG]],
                     'lags only': [X[ctx].shift(2)]}[spec]
            F = np.hstack([pd.concat(parts, axis=1).values, np.column_stack([Y.shift(1), Y.shift(2)])])
            return F[A.LAG:], Y.values[A.LAG:]

        p = pd.read_csv(os.path.join(A.NB, f'models_{det}', f'{route}_best_models', 'model_params.csv'))
        preds = {}
        for spec in ('M3', 'M4', 'lags only'):
            hp = ast.literal_eval(p.loc[p['Model Name'] == ('xgb_m4' if spec == 'M4' else 'xgb_m3'), 'Best Params'].iloc[0])
            (Xtr, ytr), (Xva, yva), (Xte, yte) = (build(enc[n], spec) for n in ('tr', 'va', 'te'))
            m = xgb.XGBRegressor(**hp, random_state=0)
            m.fit(Xtr, ytr, eval_set=[(Xtr, ytr), (Xva, yva)], eval_metric='rmse', early_stopping_rounds=10, verbose=False)
            preds[spec] = un(m.predict(Xte)).astype(int)
            y = np.round(un(yte))
        persist = np.round(un(Xte[:, -2]))
        for spec, pr in preds.items():
            e = y - pr
            row = dict(detector=det, direction=dirn, spec=spec, rmse=rmse(e), mae=float(np.mean(np.abs(e))))
            if spec != 'lags only':
                row['dm_vs_lags_only'], row['p_vs_lags_only'] = dm(e, y - preds['lags only'])
            else:
                row['dm_vs_persistence'], row['p_vs_persistence'] = dm(e, y - persist)
            rows.append(row)
            print(row, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'm34_noimage.csv'), index=False)
