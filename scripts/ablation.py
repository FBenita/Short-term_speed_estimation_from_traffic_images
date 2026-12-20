"""Feature ablation for the M2 XGB estimate of current speed (Table 9 of the revised manuscript).

Replicates the preprocessing of the modelling notebooks (forward/back fill by camera, one-hot day, hour and
route order, min-max scaling fitted on March-April, M2 lag structure) and refits XGB with the hyperparameters
selected for xgb_m2 in each notebook, with early stopping on the May validation week. Test week: June.
Tested with xgboost 1.7.6, scikit-learn 1.9, pandas 3.1.

Usage: python ablation.py <repo_root> <out_dir>
Then:  python ablation_atypical.py <out_dir> <benchmarks_out_dir>   (needs test_week_current_speed.csv from benchmarks.py)
"""
import os, sys, pickle, ast, json
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import MinMaxScaler

REPO, OUT = sys.argv[1], sys.argv[2]
NB = os.path.join(REPO, 'notebooks')
# Same inputs as the modelling notebooks (models_maskrcnn/*.ipynb and models_detr/*.ipynb)
FILES = {'maskrcnn': os.path.join(NB, 'models_maskrcnn', 'output_test_septem_v1 - Copy.csv'),
         'detr': os.path.join(REPO, 'data', 'features', 'regression_input_all_transformer.csv')}

COLS_TO_OHE = ['X5_Day_name', 'route_order', 'hour']
NOT_NEEDED = ['Route', 'Camera_id', 'X2_Vehicles_acc_more_than_30', 'X4_bbratio_acc_more_than_30',
              'X7_Vehicles_acc_more_than_30_cam_idPlus1', 'X9_bbratio_acc_more_than_30_cam_idPlus1',
              'X11_Vehicles_acc_more_than_30_cam_idMinus1', 'X13_bbratio_acc_more_than_30_cam_idMinus1',
              'X5_Day_name_Sunday', 'route_order_1', 'hour_4', 'minute', 'X14_Month', 'car', 'truck', 'bus']
IMG = ['X1_Vehicles_no_filter', 'X3_bbratio_no_filter', 'X6_Vehicles_no_filter_cam_idPlus1',
       'X8_bbratio_no_filter_cam_idPlus1', 'X10_Vehicles_no_filter_cam_idMinus1', 'X12_bbratio_no_filter_cam_idMinus1']
LAG = 2


def load(det, route):
    d = pd.read_csv(FILES[det])
    d = d[d.Route == route].copy()
    num = [c for c in d.columns if c not in ('Route', 'Camera_id', 'Timestamp', 'X5_Day_name')]
    d[num] = d.groupby('Camera_id')[num].ffill()
    d[num] = d.groupby('Camera_id')[num].bfill()
    d['Timestamp'] = pd.to_datetime(d['Timestamp'])
    d['hour'] = d.Timestamp.dt.hour
    d['minute'] = d.Timestamp.dt.minute
    d['Y_Speed'] = (d['Y_Speed'] * 3.6).astype(int)
    return d


def encode(df, cats):
    out = df.reset_index(drop=True).copy()
    for c in COLS_TO_OHE:
        for v in cats[c]:
            out[f'{c}_{v}'] = (out[c] == v).astype(float)
    out = out.drop(columns=COLS_TO_OHE + [c for c in NOT_NEEDED if c in out.columns])
    return out


def supervised(X, Y, x_cols, img_cols):
    """M2: all x_cols at t-2, image cols at t-1 and t (notebook convert_timeseries_to_supervised)."""
    parts, names = [X[x_cols].shift(2)], [f'{c}(t-2)' for c in x_cols]
    if img_cols:
        parts.append(X[img_cols].shift(1)); names += [f'{c}(t-1)' for c in img_cols]
        parts.append(X[img_cols]); names += [f'{c}(t)' for c in img_cols]
    agg = pd.concat(parts, axis=1); agg.columns = names
    return agg.iloc[LAG:], Y.iloc[LAG:]


def prepare(det, route):
    d = load(det, route)
    tr, va, te = d[d.X14_Month < 5], d[d.X14_Month == 5], d[d.X14_Month == 6]
    cats = {c: sorted(tr[c].unique(), key=lambda v: (str(type(v)), v)) for c in COLS_TO_OHE}
    if 'X5_Day_name' in cats:  # OneHotEncoder sorts strings alphabetically
        cats['X5_Day_name'] = sorted(tr['X5_Day_name'].unique())
    enc = {k: encode(v, cats) for k, v in (('tr', tr), ('va', va), ('te', te))}
    xcols = [c for c in enc['tr'].columns if c not in ('Timestamp', 'Y_Speed')]
    sx, sy = MinMaxScaler(), MinMaxScaler()
    sx.fit(enc['tr'][xcols].astype(float)); sy.fit(enc['tr'][['Y_Speed']].astype(float))
    data = {}
    for k, e in enc.items():
        X = pd.DataFrame(sx.transform(e[xcols].astype(float)), columns=xcols)
        Y = pd.DataFrame(sy.transform(e[['Y_Speed']].astype(float)), columns=['Y_Speed'])
        data[k] = (X, Y, e)
    return data, xcols, sy, te.reset_index(drop=True)


def groups(xcols):
    day = [c for c in xcols if c.startswith('X5_Day_name_')]
    hour = [c for c in xcols if c.startswith('hour_')]
    loc = [c for c in xcols if c.startswith('route_order_')] + ['First_camera', 'Last_camera']
    return day, hour, loc


def variants(xcols):
    day, hour, loc = groups(xcols)
    T = day + hour
    return {
        'temporal': (T, []),
        'location': (T + loc, []),
        'counts': (T + loc + ['X1_Vehicles_no_filter'], ['X1_Vehicles_no_filter']),
        'density': (T + loc + IMG[:2], IMG[:2]),
        'full_m2': (xcols, IMG),
        'image_only': (IMG, IMG),
    }


def metrics(pred_s, Ytrue_s, sy):
    p = sy.inverse_transform(pred_s.reshape(-1, 1)).astype(int).ravel()
    y = sy.inverse_transform(Ytrue_s.values.reshape(-1, 1)).ravel()
    e = p - y
    return float(np.sqrt(np.mean(e ** 2))), float(np.mean(np.abs(e))), p, y


def params_for(det, route):
    f = os.path.join(NB, f'models_{det}', f'{route}_best_models', 'model_params.csv')
    p = pd.read_csv(f)
    s = p.loc[p['Model Name'] == 'xgb_m2', 'Best Params'].iloc[0]
    return ast.literal_eval(s)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, preds = [], []
    for det in ('maskrcnn', 'detr'):
        for route in ('b_Woodlands', 'b_PIE'):
            data, xcols, sy, te_raw = prepare(det, route)
            (Xtr, Ytr, _), (Xva, Yva, _), (Xte, Yte, _) = data['tr'], data['va'], data['te']
            hp = params_for(det, route)
            for name, (xc, ic) in variants(xcols).items():
                a_tr = supervised(Xtr, Ytr, xc, ic); a_va = supervised(Xva, Yva, xc, ic); a_te = supervised(Xte, Yte, xc, ic)
                m = xgb.XGBRegressor(**hp, random_state=0)
                m.fit(a_tr[0], a_tr[1], eval_set=[(a_tr[0], a_tr[1]), (a_va[0], a_va[1])],
                      eval_metric='rmse', early_stopping_rounds=10, verbose=False)
                r, a, p, y = metrics(m.predict(a_te[0]), a_te[1], sy)
                rv, av, _, _ = metrics(m.predict(a_va[0]), a_va[1], sy)
                rows.append(dict(detector=det, route=route, variant=name, n_features=a_te[0].shape[1],
                                 val_rmse=rv, test_rmse=r, test_mae=a))
                ts = te_raw['Timestamp'].iloc[LAG:].values
                cam = te_raw['Camera_id'].iloc[LAG:].values
                preds.append(pd.DataFrame(dict(detector=det, route=route, variant=name, Timestamp=ts,
                                               Camera_id=cam, y=y, pred=p)))
                print(f'{det:8s} {route:12s} {name:11s} nfeat={a_te[0].shape[1]:3d} val {rv:.2f} test RMSE {r:.2f} MAE {a:.2f}', flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'ablation_results.csv'), index=False)
    pd.concat(preds).to_csv(os.path.join(OUT, 'ablation_predictions.csv'), index=False)


if __name__ == '__main__':
    main()
