"""Sequence LSTM for the M2 estimate of current speed (revision, Reviewer 1 comment 13).

The single-step LSTM of the notebooks receives the M2 lags as one input vector (a sequence of length one). Here the
input for time t is the sequence of feature vectors X_{t-L+1}, ..., X_t of the same camera-direction pair, L = 6 or
12 (30 or 60 minutes). Sequences are built within each day and pair; the first L-1 stamps of a day are left-padded
with the first observation of that day, so every time stamp receives an estimate.

Preprocessing is that of ablation.py (fill by camera, one-hot day, hour and route order, min-max scaling fitted on
the March and April weeks). The network has the architecture and learning rate selected for the single-step lstm_m2
of the same detector and direction (model_params.csv), so that only the input differs. Training follows the
notebooks: up to 15 epochs with the selected learning rate and early stopping after 5 epochs without improvement on
the May week, then up to 30 epochs with Adam at its default learning rate and early stopping after 10 epochs.
Each configuration is trained until three runs succeed, trying seeds 0, 1, 2, ...; a run whose EVS on the May
validation week is below 0.1 (the network has collapsed to a near-constant output) is recorded as failed and
replaced by the next seed. The test week is not used for this decision. Test week: June. Diebold-Mariano tests compare the seed-averaged
prediction with the saved single-step lstm_m2 and xgb_m2 predictions on the same time stamps.

Usage: python seq_lstm.py <repo_root> <out_dir> [detector route]
Tested with TensorFlow 2.15, scikit-learn 1.5, pandas 2.2, xgboost 1.7.6 (imported by ablation.py).
"""
import os, sys, ast, time, warnings
warnings.filterwarnings('ignore')
REPO, OUT = sys.argv[1], sys.argv[2]
ONLY = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else None
sys.argv = [sys.argv[0], REPO, OUT]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablation as A
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from scipy import stats
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dropout, Dense

LS = tuple(int(v) for v in os.environ.get('SEQ_LS', '6,12').split(','))
N_SEEDS, MAX_SEED = 3, 9      # three successful runs per configuration, seeds tried in order 0, 1, 2, ...
MIN_VAL_EVS = 0.1             # a run whose validation EVS is below this is counted as failed and replaced
THREADS = int(os.environ.get('SEQ_THREADS', '3'))
tf.config.threading.set_intra_op_parallelism_threads(THREADS)
tf.config.threading.set_inter_op_parallelism_threads(1)


def dm(e1, e2):
    d = np.square(e1) - np.square(e2); n = len(d); dc = d - d.mean()
    lag = int(np.floor(4 * (n / 100) ** (2 / 9))); lrv = dc @ dc / n
    for k in range(1, lag + 1):
        lrv += 2 * (1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / n
    s = d.mean() / np.sqrt(lrv / n); return float(s), float(2 * (1 - stats.norm.cdf(abs(s))))


def prepare(det, route):
    d = A.load(det, route)
    raw = {'tr': d[d.X14_Month < 5], 'va': d[d.X14_Month == 5], 'te': d[d.X14_Month == 6]}
    raw = {k: v.reset_index(drop=True) for k, v in raw.items()}
    cats = {c: sorted(raw['tr'][c].unique(), key=lambda v: (str(type(v)), v)) for c in A.COLS_TO_OHE}
    cats['X5_Day_name'] = sorted(raw['tr']['X5_Day_name'].unique())
    enc = {k: A.encode(v, cats) for k, v in raw.items()}
    xcols = [c for c in enc['tr'].columns if c not in ('Timestamp', 'Y_Speed')]
    sx, sy = MinMaxScaler(), MinMaxScaler()
    sx.fit(enc['tr'][xcols].astype(float)); sy.fit(enc['tr'][['Y_Speed']].astype(float))
    out = {}
    for k in raw:
        X = sx.transform(enc[k][xcols].astype(float)).astype('float32')
        Y = sy.transform(enc[k][['Y_Speed']].astype(float)).astype('float32').ravel()
        out[k] = (X, Y, raw[k])
    return out, sy


def windows(raw, L):
    """Index array (n, L): for each row, the rows of the same pair and day at t-L+1..t, left-padded."""
    idx = np.empty((len(raw), L), dtype=np.int64)
    key = raw['Camera_id'].astype(str) + '_' + raw['Timestamp'].dt.date.astype(str)
    for _, g in raw.groupby(key, sort=False):
        rows = g.sort_values('Timestamp').index.to_numpy()
        for j, r in enumerate(rows):
            w = rows[max(0, j - L + 1): j + 1]
            idx[r] = np.concatenate([np.repeat(w[0], L - len(w)), w])
    return idx


def build(p, L, nf, seed):
    tf.keras.utils.set_random_seed(seed)
    m = Sequential()
    m.add(LSTM(p['input_unit'], return_sequences=True, input_shape=(L, nf)))
    for i in range(p['n_layers']):
        m.add(LSTM(p[f'lstm_{i}_units'], return_sequences=True))
    m.add(LSTM(6))
    if p['dropout']:
        m.add(Dropout(p['Dropout_rate']))
    m.add(Dense(6)); m.add(Dropout(p['Dropout_rate'])); m.add(Dense(1))
    m.compile(loss='mean_squared_error', optimizer=tf.keras.optimizers.Adam(learning_rate=p['learning_rate']))
    return m


def lstm_params(det, route):
    p = pd.read_csv(os.path.join(A.NB, f'models_{det}', f'{route}_best_models', 'model_params.csv'))
    return ast.literal_eval(p.loc[p['Model Name'] == 'lstm_m2', 'Best Params'].iloc[0])


def main():
    os.makedirs(OUT, exist_ok=True)
    combos = [(d, r) for d in ('maskrcnn', 'detr') for r in ('b_Woodlands', 'b_PIE')]
    if ONLY:
        combos = [ONLY]
    sfx = (f'_{ONLY[0]}_{ONLY[1]}' if ONLY else '') + os.environ.get('SEQ_SUFFIX', '')
    rows, dms, preds = [], [], []
    for det, route in combos:
        data, sy = prepare(det, route)
        p = lstm_params(det, route)
        saved = pd.read_csv(os.path.join(A.NB, f'models_{det}', f'{route}_best_models', f'{route}_june_speed_result.csv'),
                            parse_dates=['Timestamp'])
        te_raw = data['te'][2]
        y_true = sy.inverse_transform(data['te'][1].reshape(-1, 1)).ravel()
        for L in LS:
            W = {k: windows(v[2], L) for k, v in data.items()}
            Xs = {k: data[k][0][W[k]] for k in data}
            nf = Xs['tr'].shape[2]
            seed_preds = []
            seed = -1
            while len(seed_preds) < N_SEEDS and seed < MAX_SEED:
                seed += 1
                t0 = time.time()
                m = build(p, L, nf, seed)
                cb1 = tf.keras.callbacks.EarlyStopping(monitor='val_loss', mode='min', patience=5)
                m.fit(Xs['tr'], data['tr'][1], validation_data=(Xs['va'], data['va'][1]), epochs=15, batch_size=128,
                      callbacks=[cb1], verbose=0)
                m.compile(optimizer=tf.keras.optimizers.Adam(), loss='mse')
                cb2 = tf.keras.callbacks.EarlyStopping(monitor='val_loss', mode='min', patience=10)
                h = m.fit(Xs['tr'], data['tr'][1], validation_data=(Xs['va'], data['va'][1]), epochs=30, batch_size=128,
                          callbacks=[cb2], verbose=0)
                ps = m.predict(Xs['te'], batch_size=1024, verbose=0).ravel()
                pv = m.predict(Xs['va'], batch_size=1024, verbose=0).ravel()
                pk = sy.inverse_transform(ps.reshape(-1, 1)).astype(int).ravel()
                vk = sy.inverse_transform(pv.reshape(-1, 1)).astype(int).ravel()
                yv = sy.inverse_transform(data['va'][1].reshape(-1, 1)).ravel()
                e = pk - y_true
                val_evs = float(1 - np.var(vk - yv) / np.var(yv))
                failed = val_evs < MIN_VAL_EVS   # network collapsed to a near-constant output (judged on May only)
                rows.append(dict(detector=det, route=route, L=L, seed=seed, failed=failed, val_evs=val_evs,
                                 epochs2=len(h.history['loss']),
                                 val_rmse=float(np.sqrt(np.mean((vk - yv) ** 2))),
                                 test_rmse=float(np.sqrt(np.mean(e ** 2))), test_mae=float(np.mean(np.abs(e))),
                                 test_evs=float(1 - np.var(e) / np.var(y_true)), minutes=(time.time() - t0) / 60))
                print(rows[-1], flush=True)
                if failed:
                    continue
                seed_preds.append(sy.inverse_transform(ps.reshape(-1, 1)).ravel())
            avg = np.mean(seed_preds, axis=0).astype(int)
            pr = pd.DataFrame(dict(Timestamp=te_raw['Timestamp'], Camera_id=te_raw['Camera_id'], y=y_true, seq=avg))
            pr['detector'], pr['route'], pr['L'] = det, route, L
            preds.append(pr)
            mg = pr.merge(saved[['Timestamp', 'Camera_id', 'Y_Speed', 'lstm_m2', 'xgb_m2']], on=['Timestamp', 'Camera_id'])
            mg = mg.dropna(subset=['lstm_m2', 'xgb_m2'])
            es = mg.seq - mg.Y_Speed
            for other in ('lstm_m2', 'xgb_m2'):
                eo = mg[other] - mg.Y_Speed
                s, pv_ = dm(es.to_numpy(float), eo.to_numpy(float))
                dms.append(dict(detector=det, route=route, L=L, versus=other, n=len(mg),
                                seq_rmse=float(np.sqrt(np.mean(es ** 2))), other_rmse=float(np.sqrt(np.mean(eo ** 2))),
                                seq_mae=float(np.mean(np.abs(es))), other_mae=float(np.mean(np.abs(eo))),
                                dm_stat=s, p_value=pv_))
                print(dms[-1], flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, f'seq_lstm_runs{sfx}.csv'), index=False)
            pd.DataFrame(dms).to_csv(os.path.join(OUT, f'seq_lstm_dm{sfx}.csv'), index=False)
            pd.concat(preds).to_csv(os.path.join(OUT, f'seq_lstm_predictions{sfx}.csv'), index=False)


if __name__ == '__main__':
    main()
