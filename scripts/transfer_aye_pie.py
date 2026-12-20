"""Held-out corridor test: M2 XGB models trained on the study corridor, applied unchanged to AYE/PIE routes.

Source models: Mask R-CNN M2 XGB (hyperparameters of xgb_m2 per direction, early stopping on May), trained on
b_Woodlands (North) or b_PIE (South), March-April, without location indicators (route_order, First/Last camera),
which have no meaning on another route. Test: June week of each target route (never used in training or tuning).

Comparisons on the same target rows:
  transfer_full   - frozen source model, calendar + image features
  transfer_cal    - frozen source model, calendar features only (no images)
  profile_target  - target's own historical profile (camera x day type x 5-min slot, March-April), as benchmarks.py
  profile_source  - source corridor profile (day type x slot, averaged over its pairs), i.e. no target speeds
  local_full      - M2 XGB refitted on the target route itself (March-April, May early stop), with location; ceiling

Usage: python transfer_aye_pie.py <repo_root> <table.csv> <out_dir>
  <table.csv>: notebooks/models_maskrcnn/output_test_septem_v1 - Copy.csv (holds all routes)
Then:  python transfer_dm.py <out_dir>
"""
import os, sys, warnings
warnings.filterwarnings('ignore')
REPO, TABLE, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.argv = [sys.argv[0], REPO, OUT]
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, 'ablation_20261215'))
sys.path.insert(0, _here)  # repo scripts/ablation.py takes precedence
import ablation as A
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import MinMaxScaler

A.FILES['maskrcnn'] = TABLE
os.makedirs(OUT, exist_ok=True)
SOURCES = {'North': 'b_Woodlands', 'South': 'b_PIE'}
# p_jurong (5795, 5797, 6713) is not used: all its direction masks are marked unverified in the mask records.
TARGETS = ['aye_changi', 'aye_jurong', 'p_changi', 'p_Jurong']
# Cameras whose masks are marked unverified (on p_changi). They form their own two-camera chain (5797 -> 5795),
# so no other camera uses them as a neighbour; they are removed from the route before any fit or score.
DROP = {5795, 5797}
NOT_SCORED = DROP  # kept as a safeguard in the scoring mask
LOC = lambda c: c.startswith('route_order_') or c in ('First_camera', 'Last_camera')


def daykeys(df):
    df = df.copy()
    df['slot'] = df.Timestamp.dt.strftime('%H:%M')
    dow = df.Timestamp.dt.day_name()
    df['daytype'] = np.where(dow.isin(['Saturday', 'Sunday']), dow, 'Weekday')
    return df


def enc_all(frames, cats):
    return {k: A.encode(v, cats) for k, v in frames.items()}


def fit_predict(src, tgt_te, hp, use_img, use_loc, extra_te=None):
    """Train on src (Mar-Apr), early stop on src May, predict tgt_te. Returns (pred, y, ts, cam) on tgt rows."""
    tr, va = src[src.X14_Month < 5], src[src.X14_Month == 5]
    cats = {c: sorted(tr[c].unique()) for c in A.COLS_TO_OHE}
    e = enc_all({'tr': tr, 'va': va, 'te': tgt_te}, cats)
    # target categories absent from source (e.g. route_order 6..8) become all-zero rows; loc dropped anyway
    xall = [c for c in e['tr'].columns if c not in ('Timestamp', 'Y_Speed')]
    xc = [c for c in xall if use_loc or not LOC(c)]
    if not use_img:
        xc = [c for c in xc if c not in A.IMG]
    for k in e:
        for c in xc:
            if c not in e[k].columns:
                e[k][c] = 0.0
    sx, sy = MinMaxScaler(), MinMaxScaler()
    sx.fit(e['tr'][xc].astype(float)); sy.fit(e['tr'][['Y_Speed']].astype(float))
    S = {}
    for k, v in e.items():
        X = pd.DataFrame(sx.transform(v[xc].astype(float)), columns=xc)
        Y = pd.DataFrame(sy.transform(v[['Y_Speed']].astype(float)), columns=['Y_Speed'])
        S[k] = A.supervised(X, Y, xc, A.IMG if use_img else [])
    m = xgb.XGBRegressor(**hp, random_state=0)
    m.fit(S['tr'][0], S['tr'][1], eval_set=[(S['tr'][0], S['tr'][1]), (S['va'][0], S['va'][1])],
          eval_metric='rmse', early_stopping_rounds=10, verbose=False)
    p = sy.inverse_transform(m.predict(S['te'][0]).reshape(-1, 1)).astype(int).ravel()
    t = tgt_te.reset_index(drop=True)
    return p, t.Y_Speed.values[A.LAG:], t.Timestamp.values[A.LAG:], t.Camera_id.values[A.LAG:]


def main():
    raw = pd.read_csv(TABLE)
    print('routes:', raw.groupby('Route').Camera_id.unique().to_dict())
    rows, preds = [], []
    # sanity: local model on the source routes should reproduce published xgb_m2 (within ~0.04)
    for name, s in SOURCES.items():
        d = A.load('maskrcnn', s)
        p, y, ts, cam = fit_predict(d, d[d.X14_Month == 6], A.params_for('maskrcnn', s), True, True)
        print(f'sanity {name} local full M2 June RMSE {np.sqrt(np.mean((p - y) ** 2)):.2f}', flush=True)
    for tgt in TARGETS:
        t = A.load('maskrcnn', tgt)
        t = t[~t.Camera_id.isin(DROP)].reset_index(drop=True)
        te = t[t.X14_Month == 6]
        if te.empty:
            continue
        # target profile from target's own March-April speeds
        hist = daykeys(t[t.X14_Month.isin([3, 4])])
        prof_t = hist.groupby(['Camera_id', 'daytype', 'slot']).Y_Speed.mean().rename('prof').reset_index()
        res = {}
        for name, s in SOURCES.items():
            src = A.load('maskrcnn', s)
            hp = A.params_for('maskrcnn', s)
            for lab, img in (('transfer_full', True), ('transfer_cal', False)):
                p, y, ts, cam = fit_predict(src, te, hp, img, False)
                res[(lab, name)] = (p, y, ts, cam)
            sh = daykeys(src[src.X14_Month.isin([3, 4])])
            prof_s = sh.groupby(['daytype', 'slot']).Y_Speed.mean().rename('prof').reset_index()
            k = daykeys(pd.DataFrame(dict(Timestamp=pd.to_datetime(ts), Camera_id=cam)))
            res[('profile_source', name)] = (k.merge(prof_s, on=['daytype', 'slot'], how='left').prof.values, y, ts, cam)
            # local refit with the source direction's hyperparameters
            p, y2, ts2, cam2 = fit_predict(t, te, hp, True, True)
            res[('local_full', name)] = (p, y2, ts2, cam2)
        k = daykeys(pd.DataFrame(dict(Timestamp=pd.to_datetime(ts), Camera_id=cam)))
        res[('profile_target', '-')] = (k.merge(prof_t, on=['Camera_id', 'daytype', 'slot'], how='left').prof.values, y, ts, cam)
        for (lab, name), (p, y, ts, cam) in res.items():
            p = np.asarray(p, float); y = np.asarray(y, float)
            ok = ~np.isnan(p) & ~np.isin(np.asarray(cam), list(NOT_SCORED))
            e = p[ok] - y[ok]
            rows.append(dict(target=tgt, n_cams=len(set(t.Camera_id.unique()) - NOT_SCORED), method=lab, source=name, n=int(ok.sum()),
                             rmse=np.sqrt(np.mean(e ** 2)), mae=np.mean(np.abs(e)), bias=np.mean(e),
                             mean_obs=y[ok].mean()))
            preds.append(pd.DataFrame(dict(target=tgt, method=lab, source=name, Timestamp=ts, Camera_id=cam, y=y, pred=p,
                                           scored=ok)))
            print(f'{tgt:11s} {lab:15s} {name:5s} n={ok.sum():5d} RMSE {rows[-1]["rmse"]:.2f} MAE {rows[-1]["mae"]:.2f} '
                  f'bias {rows[-1]["bias"]:+.2f}', flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'transfer_summary.csv'), index=False)
    pd.concat(preds).to_csv(os.path.join(OUT, 'transfer_predictions.csv'), index=False)


if __name__ == '__main__':
    main()
