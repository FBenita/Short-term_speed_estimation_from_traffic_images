"""Closed-loop and open-loop evaluation of M3 and M4 (RF, SVR, XGB) on the June test week.

M3: all inputs at t-2, image features at t-1, speeds at t-1 and t-2 (target: speed at t).
M4: as M3 plus image features at t.
Training and validation use observed lagged speeds (as in the notebooks). Testing:
  closed - each model's own previous predictions replace the lagged speeds, starting from the mean training
           speeds at 04:50 and 04:55 and running through the stacked test week without reset (notebook design)
  open   - observed lagged speeds (a live speed feed)
Hyperparameters: model_params.csv of each notebook. Benchmarks: persistence (observed speed at t-1) and the
historical profile.

Usage: python m34_openloop.py <repo_root> <out_dir> <bench_dir>
"""
import os, sys, ast, warnings
warnings.filterwarnings('ignore')
REPO, OUT, BENCH = sys.argv[1], sys.argv[2], sys.argv[3]
ONLY = (sys.argv[4], sys.argv[5]) if len(sys.argv) > 5 else None   # optional: detector route, to run in parallel
sys.argv = [sys.argv[0], REPO, OUT]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablation as A
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import MinMaxScaler

rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))


def dm(e1, e2):
    d = np.square(e1) - np.square(e2); n = len(d); dc = d - d.mean()
    lag = int(np.floor(4 * (n / 100) ** (2 / 9))); lrv = dc @ dc / n
    for k in range(1, lag + 1):
        lrv += 2 * (1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / n
    s = d.mean() / np.sqrt(lrv / n); return float(s), float(2 * (1 - stats.norm.cdf(abs(s))))


def design(X, Y, xcols, spec):
    parts = [X[xcols].shift(2), X[A.IMG].shift(1)]
    if spec == 'm4':
        parts.append(X[A.IMG])
    F = pd.concat(parts, axis=1).values
    lags = np.column_stack([Y.Y_Speed.shift(1).values, Y.Y_Speed.shift(2).values])
    return F[A.LAG:], lags[A.LAG:], Y.Y_Speed.values[A.LAG:]


def params(det, route, name):
    p = pd.read_csv(os.path.join(A.NB, f'models_{det}', f'{route}_best_models', 'model_params.csv'))
    return ast.literal_eval(p.loc[p['Model Name'] == name, 'Best Params'].iloc[0])


def published(det, route, name):
    p = pd.read_csv(os.path.join(A.NB, f'models_{det}', f'{route}_best_models', 'model_rmse.csv'))
    return float(p.loc[p['Model Name'] == name, 'Testing RMSE'].iloc[0])


bench = pd.read_csv(os.path.join(BENCH, 'test_week_current_speed.csv'), parse_dates=['Timestamp'])
rows, tests = [], []
for det in ('maskrcnn', 'detr'):
    for route, dirn in (('b_Woodlands', 'North'), ('b_PIE', 'South')):
        if ONLY and (det, route) != ONLY:
            continue
        d = A.load(det, route)
        tr, va, te = d[d.X14_Month < 5], d[d.X14_Month == 5], d[d.X14_Month == 6]
        init = [int(tr.loc[(tr.hour == 4) & (tr.minute == m), 'Y_Speed'].mean()) for m in (50, 55)]
        cats = {c: sorted(tr[c].unique()) for c in A.COLS_TO_OHE}
        enc = {n: A.encode(v, cats) for n, v in (('tr', tr), ('va', va), ('te', te))}
        xcols = [c for c in enc['tr'].columns if c not in ('Timestamp', 'Y_Speed')]
        sx, sy = MinMaxScaler(), MinMaxScaler()
        sx.fit(enc['tr'][xcols].astype(float)); sy.fit(enc['tr'][['Y_Speed']].astype(float))
        sc = lambda v: sy.transform(np.asarray(v, float).reshape(-1, 1)).ravel()
        un = lambda v: sy.inverse_transform(np.asarray(v, float).reshape(-1, 1)).ravel()
        D = {}
        for n, e in enc.items():
            X = pd.DataFrame(sx.transform(e[xcols].astype(float)), columns=xcols)
            Y = pd.DataFrame(sy.transform(e[['Y_Speed']].astype(float)), columns=['Y_Speed'])
            D[n] = {s: design(X, Y, xcols, s) for s in ('m3', 'm4')}
        ter = te.reset_index(drop=True).iloc[A.LAG:][['Timestamp', 'Camera_id']]
        b = bench[(bench.detector == 'Mask R-CNN') & (bench.direction == dirn)]
        prof = ter.merge(b[['Timestamp', 'Camera_id', 'profile']], on=['Timestamp', 'Camera_id']).profile.values
        y = np.round(un(D['te']['m3'][2]))
        persist = np.round(un(D['te']['m3'][1][:, 0]))
        e_pers, e_prof = y - persist, y - prof
        for spec in ('m3', 'm4'):
            Ftr, Ltr, Ytr = D['tr'][spec]; Fva, Lva, Yva = D['va'][spec]; Fte, Lte, _ = D['te'][spec]
            Xtr, Xva = np.hstack([Ftr, Ltr]), np.hstack([Fva, Lva])
            for mname in ('rf', 'svr', 'xgb'):
                hp = params(det, route, f'{mname}_{spec}')
                if mname == 'xgb':
                    m = xgb.XGBRegressor(**hp, random_state=0)
                    m.fit(Xtr, Ytr, eval_set=[(Xtr, Ytr), (Xva, Yva)], eval_metric='rmse', early_stopping_rounds=10, verbose=False)
                    one = lambda x: float(m.get_booster().inplace_predict(x.reshape(1, -1), iteration_range=(0, m.best_iteration + 1))[0])
                elif mname == 'rf':
                    m = RandomForestRegressor(**hp, random_state=42, n_jobs=-1).fit(Xtr, Ytr)
                    m.set_params(n_jobs=1)
                    one = lambda x: float(m.predict(x.reshape(1, -1))[0])
                else:
                    m = SVR(**hp).fit(Xtr, Ytr)
                    one = lambda x: float(m.predict(x.reshape(1, -1))[0])
                p_open = un(m.predict(np.hstack([Fte, Lte]))).astype(int)
                l1, l2 = sc([init[1]])[0], sc([init[0]])[0]
                pc = np.empty(len(Fte))
                for i in range(len(Fte)):
                    pc[i] = one(np.concatenate([Fte[i], [l1, l2]]))
                    l2, l1 = l1, pc[i]
                p_closed = un(pc).astype(int)
                for mode, p in (('closed', p_closed), ('open', p_open)):
                    e = y - p
                    rows.append(dict(detector=det, direction=dirn, spec=spec.upper(), model=mname.upper(), mode=mode,
                                     rmse=rmse(e), mae=float(np.mean(np.abs(e))), evs=float(1 - np.var(e) / np.var(y)),
                                     published_closed_rmse=published(det, route, f'{mname}_{spec}')))
                e_open = y - p_open
                s1, p1 = dm(e_open, e_pers); s2, p2 = dm(e_open, e_prof)
                tests.append(dict(detector=det, direction=dirn, spec=spec.upper(), model=mname.upper(),
                                  dm_vs_persistence=s1, p_vs_persistence=p1, dm_vs_profile=s2, p_vs_profile=p2))
                print(f'{det:8s} {dirn} {spec} {mname:3s} closed {rmse(y - p_closed):6.2f} (published '
                      f'{published(det, route, f"{mname}_{spec}"):.2f})  open {rmse(e_open):5.2f}  '
                      f'persistence {rmse(e_pers):.2f}  profile {rmse(e_prof):.2f}', flush=True)
        for nm, e in (('persistence', e_pers), ('profile', e_prof)):
            rows.append(dict(detector=det, direction=dirn, spec='-', model=nm, mode='benchmark', rmse=rmse(e),
                             mae=float(np.mean(np.abs(e))), evs=float(1 - np.var(e) / np.var(y))))

suffix = f'_{ONLY[0]}_{ONLY[1]}' if ONLY else ''
pd.DataFrame(rows).to_csv(os.path.join(OUT, f'm34_results{suffix}.csv'), index=False)
pd.DataFrame(tests).to_csv(os.path.join(OUT, f'm34_dm_tests{suffix}.csv'), index=False)
