"""Rotating evaluation: each labelled week (March, April, May, June) is the test week once.

Of the remaining three weeks the latest is the validation week (early stopping) and the other two train the
model and build the historical profile (mean speed by pair, day type and five-minute slot, with weekdays pooled).
The June rotation is the original split. M2 XGB with the xgb_m2 hyperparameters of each notebook.

Usage: python rotate.py <repo_root> <out_dir>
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

MONTHS = [3, 4, 5, 6]


def dm(e1, e2):
    d = np.square(e1) - np.square(e2); n = len(d); dc = d - d.mean()
    lag = int(np.floor(4 * (n / 100) ** (2 / 9))); lrv = dc @ dc / n
    for k in range(1, lag + 1):
        lrv += 2 * (1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / n
    s = d.mean() / np.sqrt(lrv / n); return float(s), float(2 * (1 - stats.norm.cdf(abs(s))))


rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))
mae = lambda e: float(np.mean(np.abs(e)))


def keys(df):
    df = df.copy()
    df['slot'] = df.Timestamp.dt.strftime('%H:%M')
    dow = df.Timestamp.dt.day_name()
    df['daytype'] = np.where(dow.isin(['Saturday', 'Sunday']), dow, 'Weekday')
    return df


rows, tests, preds = [], [], []
for det in ('maskrcnn', 'detr'):
    for route in ('b_Woodlands', 'b_PIE'):
        d = A.load(det, route)
        hp = A.params_for(det, route)
        for test_m in MONTHS:
            rest = [m for m in MONTHS if m != test_m]
            val_m, train_m = rest[-1], rest[:-1]
            tr, va, te = d[d.X14_Month.isin(train_m)], d[d.X14_Month == val_m], d[d.X14_Month == test_m]
            cats = {c: sorted(tr[c].unique()) for c in A.COLS_TO_OHE}
            enc = {n: A.encode(v, cats) for n, v in (('tr', tr), ('va', va), ('te', te))}
            xcols = [c for c in enc['tr'].columns if c not in ('Timestamp', 'Y_Speed')]
            sx, sy = MinMaxScaler(), MinMaxScaler()
            sx.fit(enc['tr'][xcols].astype(float)); sy.fit(enc['tr'][['Y_Speed']].astype(float))
            S = {}
            for n, e in enc.items():
                X = pd.DataFrame(sx.transform(e[xcols].astype(float)), columns=xcols)
                Y = pd.DataFrame(sy.transform(e[['Y_Speed']].astype(float)), columns=['Y_Speed'])
                S[n] = A.supervised(X, Y, xcols, A.IMG)
            m = xgb.XGBRegressor(**hp, random_state=0)
            m.fit(S['tr'][0], S['tr'][1], eval_set=[(S['tr'][0], S['tr'][1]), (S['va'][0], S['va'][1])],
                  eval_metric='rmse', early_stopping_rounds=10, verbose=False)
            p = sy.inverse_transform(m.predict(S['te'][0]).reshape(-1, 1)).astype(int).ravel()
            ter = keys(te.reset_index(drop=True).iloc[A.LAG:])
            prof = keys(tr).groupby(['Camera_id', 'daytype', 'slot']).Y_Speed.mean().rename('profile').reset_index()
            ter = ter.merge(prof, on=['Camera_id', 'daytype', 'slot'], how='left')
            assert not ter.profile.isna().any()
            y, h = ter.Y_Speed.values.astype(float), ter.profile.values
            assert np.allclose(y, np.round(sy.inverse_transform(S['te'][1].values.reshape(-1, 1)).ravel()))
            avg = 0.5 * (p + h)
            ex, eh, ea = y - p, y - h, y - avg
            atyp = np.abs(eh) > 10
            hol = (ter.Timestamp.dt.date == pd.Timestamp('2022-04-15').date()).values
            r = dict(detector=det, route=route, test_month=test_m, val_month=val_m, train_months=str(train_m),
                     n=len(y), share_atyp=atyp.mean(), best_iter=m.best_iteration + 1)
            for nm, e in (('xgb', ex), ('profile', eh), ('avg', ea)):
                r[f'{nm}_rmse'] = rmse(e); r[f'{nm}_mae'] = mae(e)
                r[f'{nm}_rmse_typ'] = rmse(e[~atyp]); r[f'{nm}_rmse_atyp'] = rmse(e[atyp]) if atyp.any() else np.nan
                if hol.any():
                    r[f'{nm}_rmse_goodfriday'] = rmse(e[hol])
            rows.append(r)
            for nm, e in (('xgb vs profile', ex), ('avg vs profile', ea), ('avg vs xgb', None)):
                s, pv = dm(ea, ex) if e is None else dm(e, eh)
                tests.append(dict(detector=det, route=route, test_month=test_m, test=nm, stat=s, p=pv))
            preds.append(pd.DataFrame(dict(detector=det, route=route, test_month=test_m, Timestamp=ter.Timestamp,
                                           Camera_id=ter.Camera_id, y=y, xgb=p, profile=h)))
            print(f'{det:8s} {route:12s} test {test_m} (val {val_m}, train {train_m}) XGB {rmse(ex):.2f} '
                  f'profile {rmse(eh):.2f} avg {rmse(ea):.2f} atyp share {atyp.mean():.3f}', flush=True)

R, T = pd.DataFrame(rows), pd.DataFrame(tests)
R.to_csv(os.path.join(OUT, 'rotation_summary.csv'), index=False)
T.to_csv(os.path.join(OUT, 'rotation_dm_tests.csv'), index=False)
pd.concat(preds).to_csv(os.path.join(OUT, 'rotation_predictions.csv'), index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
print(R.round(2).to_string()); print(T.round(4).to_string())
