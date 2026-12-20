"""Leave-one-pair-out evaluation of the M2 XGB estimate of current speed.

Each camera-direction pair is removed from training and validation in turn; XGB (hyperparameters of xgb_m2,
early stopping on May) is trained on the remaining pairs of the same direction and tested on the removed pair
in the June week. The removed pair keeps its own image features (its camera still exists); only its speed
reference is withheld. Two treatments of its location indicators:
  'nearest' - route order and first/last-camera flags of the adjacent position (upstream; downstream for the first)
  'noloc'   - model fitted without location indicators.

Usage: python lopo.py <repo_root> <out_dir>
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
from sklearn.preprocessing import MinMaxScaler

LOC_RAW = ['route_order', 'First_camera', 'Last_camera']


def run(det, route):
    d = A.load(det, route)
    order = d.groupby('Camera_id').route_order.first().sort_values()
    cams = list(order.index)
    hp = A.params_for(det, route)
    out = []
    for k, cam in enumerate(cams):
        donor = cams[k - 1] if k > 0 else cams[1]
        tr = d[(d.X14_Month < 5) & (d.Camera_id != cam)]
        va = d[(d.X14_Month == 5) & (d.Camera_id != cam)]
        te = d[d.X14_Month == 6].copy()
        donor_loc = d.loc[d.Camera_id == donor, LOC_RAW].iloc[0]
        for c in LOC_RAW:
            te.loc[te.Camera_id == cam, c] = donor_loc[c]
        cats = {c: sorted(tr[c].unique()) for c in A.COLS_TO_OHE}
        enc = {n: A.encode(v, cats) for n, v in (('tr', tr), ('va', va), ('te', te))}
        te_cam = te.reset_index(drop=True).Camera_id.values
        te_ts = te.reset_index(drop=True).Timestamp.values
        xall = [c for c in enc['tr'].columns if c not in ('Timestamp', 'Y_Speed')]
        for treat in ('nearest', 'noloc'):
            xcols = xall if treat == 'nearest' else [c for c in xall if not c.startswith('route_order_')
                                                      and c not in ('First_camera', 'Last_camera')]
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
            y = np.round(sy.inverse_transform(S['te'][1].values.reshape(-1, 1)).ravel())
            sel = te_cam[A.LAG:] == cam
            out.append(pd.DataFrame(dict(detector=det, route=route, left_out=cam, donor=donor, treatment=treat,
                                         Timestamp=te_ts[A.LAG:][sel], Camera_id=cam, y=y[sel], pred=p[sel])))
            e = y[sel] - p[sel]
            print(f'{det:8s} {route:12s} leave out {cam} (donor {donor}) {treat:7s} RMSE {np.sqrt(np.mean(e**2)):.2f} '
                  f'MAE {np.mean(np.abs(e)):.2f} n={sel.sum()}', flush=True)
    return pd.concat(out)


if __name__ == '__main__':
    res = pd.concat(run(det, route) for det in ('maskrcnn', 'detr') for route in ('b_Woodlands', 'b_PIE'))
    res.to_csv(os.path.join(OUT, 'lopo_predictions.csv'), index=False)
