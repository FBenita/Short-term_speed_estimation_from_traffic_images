"""Re-tune XGB for each ablation variant on the validation week (May), to check that fixed M2 hyperparameters
do not disadvantage the smaller feature sets. Early stopping on the validation week picks the number of trees.
Usage: python retune.py <repo_root> <out_dir> <detector> <route>"""
import sys, os, itertools, warnings
warnings.filterwarnings('ignore')
REPO, OUT, DET, ROUTE = sys.argv[1:5]
sys.argv = [sys.argv[0], REPO, OUT]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablation as A
import xgboost as xgb
import pandas as pd

GRID = dict(learning_rate=[0.05, 0.1], max_depth=[3, 5, 7, 9])
rows, preds = [], []
data, xcols, sy, te_raw = A.prepare(DET, ROUTE)
(Xtr, Ytr, _), (Xva, Yva, _), (Xte, Yte, _) = data['tr'], data['va'], data['te']
for name, (xc, ic) in A.variants(xcols).items():
    tr = A.supervised(Xtr, Ytr, xc, ic); va = A.supervised(Xva, Yva, xc, ic); te = A.supervised(Xte, Yte, xc, ic)
    best = None
    for lr, md in itertools.product(*GRID.values()):
        m = xgb.XGBRegressor(learning_rate=lr, max_depth=md, n_estimators=1000, objective='reg:squarederror',
                             random_state=0, n_jobs=2)
        m.fit(tr[0], tr[1], eval_set=[(va[0], va[1])], eval_metric='rmse', early_stopping_rounds=10, verbose=False)
        rv = A.metrics(m.predict(va[0]), va[1], sy)[0]
        if best is None or rv < best[0]:
            best = (rv, (lr, md, m.best_iteration + 1), m)
    r, a, p, y = A.metrics(best[2].predict(te[0]), te[1], sy)
    rows.append(dict(detector=DET, route=ROUTE, variant=name, params=best[1], val_rmse=best[0], test_rmse=r, test_mae=a))
    preds.append(pd.DataFrame(dict(detector=DET, route=ROUTE, variant=name, Timestamp=te_raw['Timestamp'].iloc[A.LAG:].values,
                                   Camera_id=te_raw['Camera_id'].iloc[A.LAG:].values, y=y.round(), pred=p)))
    print(f'{DET:8s} {ROUTE:12s} {name:11s} best {best[1]} val {best[0]:.2f} test RMSE {r:.2f} MAE {a:.2f}', flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, f'retuned_{DET}_{ROUTE}.csv'), index=False)
pd.concat(preds).to_csv(os.path.join(OUT, f'retuned_pred_{DET}_{ROUTE}.csv'), index=False)
