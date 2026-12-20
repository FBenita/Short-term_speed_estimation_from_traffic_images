"""M2 XGB with Mask R-CNN features built from detections scored above 0.3 (columns *_acc_more_than_30),
compared with all returned detections (score >= 0.05) and with DETR (score >= 0.5).
Hyperparameters of xgb_m2; train March-April, validate May, test June.

Usage: python cutoff03.py <repo_root> <out_dir> <bench_dir>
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
from scipy import stats
from sklearn.preprocessing import MinMaxScaler

SWAP = {'X1_Vehicles_no_filter': 'X2_Vehicles_acc_more_than_30', 'X3_bbratio_no_filter': 'X4_bbratio_acc_more_than_30',
        'X6_Vehicles_no_filter_cam_idPlus1': 'X7_Vehicles_acc_more_than_30_cam_idPlus1',
        'X8_bbratio_no_filter_cam_idPlus1': 'X9_bbratio_acc_more_than_30_cam_idPlus1',
        'X10_Vehicles_no_filter_cam_idMinus1': 'X11_Vehicles_acc_more_than_30_cam_idMinus1',
        'X12_bbratio_no_filter_cam_idMinus1': 'X13_bbratio_acc_more_than_30_cam_idMinus1'}


def dm(e1, e2):
    d = np.square(e1) - np.square(e2); n = len(d); dc = d - d.mean()
    lag = int(np.floor(4 * (n / 100) ** (2 / 9))); lrv = dc @ dc / n
    for k in range(1, lag + 1):
        lrv += 2 * (1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / n
    s = d.mean() / np.sqrt(lrv / n); return float(s), float(2 * (1 - stats.norm.cdf(abs(s))))


rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))
bench = pd.read_csv(os.path.join(BENCH, 'test_week_current_speed.csv'), parse_dates=['Timestamp'])
rows = []
for route, dirn in (('b_Woodlands', 'North'), ('b_PIE', 'South')):
    errs = {}
    for variant in ('mask_005', 'mask_03', 'detr_05'):
        det = 'detr' if variant == 'detr_05' else 'maskrcnn'
        d = A.load(det, route)
        if variant == 'mask_03':
            for new, old in SWAP.items():
                d[new] = d[old]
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
            S[n] = A.supervised(X, Y, xcols, A.IMG)
        m = xgb.XGBRegressor(**A.params_for(det, route), random_state=0)
        m.fit(S['tr'][0], S['tr'][1], eval_set=[S['tr'], S['va']], eval_metric='rmse', early_stopping_rounds=10, verbose=False)
        p = sy.inverse_transform(m.predict(S['te'][0]).reshape(-1, 1)).astype(int).ravel()
        y = np.round(sy.inverse_transform(S['te'][1].values.reshape(-1, 1)).ravel())
        ter = te.reset_index(drop=True).iloc[A.LAG:][['Timestamp', 'Camera_id']]
        b = bench[(bench.detector == 'Mask R-CNN') & (bench.direction == dirn)]
        prof = ter.merge(b[['Timestamp', 'Camera_id', 'profile']], on=['Timestamp', 'Camera_id']).profile.values
        atyp = np.abs(y - prof) > 10
        e = y - p; errs[variant] = e
        rows.append(dict(direction=dirn, variant=variant, rmse=rmse(e), mae=float(np.mean(np.abs(e))),
                         rmse_typ=rmse(e[~atyp]), rmse_atyp=rmse(e[atyp])))
        print(f'{dirn} {variant:9s} RMSE {rmse(e):.2f} MAE {np.mean(np.abs(e)):.2f} typ {rmse(e[~atyp]):.2f} atyp {rmse(e[atyp]):.2f}', flush=True)
    for a, b_ in (('mask_03', 'mask_005'), ('mask_03', 'detr_05'), ('detr_05', 'mask_005')):
        s, pv = dm(errs[a], errs[b_])
        print(f'  DM {a} vs {b_}: stat {s:.2f} p {pv:.4f}')
        rows.append(dict(direction=dirn, variant=f'DM {a} vs {b_}', rmse=s, mae=pv))
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'cutoff03_results.csv'), index=False)
