"""Detection accuracy of Mask R-CNN and DETR against the 2,000 Akademos-annotated images.

Matching is class-agnostic and greedy: detections are taken in order of decreasing score, and each is matched to
the not-yet-matched annotated vehicle with the highest IoU, if that IoU reaches the threshold. TP, FP and FN are
pooled over the images of each group. Accuracy = TP / (TP + FP + FN).

Class sets:
  four-wheeled: annotations Car/Sedan/Hatchback/SUV/Van/Truck/Pickup Truck/Bus; detections car, truck, bus
                (the classes counted in the paper)
  all vehicles: as above plus annotated motorbikes and detected motorcycles

Usage: python iou_eval.py <annot_dir> <det_dir> <out_csv> <image_dir>
"""
import sys, os, re, json, glob
import numpy as np
import pandas as pd

ANN, DET, OUT, IMG = sys.argv[1:5]
FOUR = {'car', 'sedan', 'hatchback', 'suv', 'van', 'truck', 'pickup truck', 'bus'}

rows, tasks = [], []
for f in sorted(glob.glob(os.path.join(ANN, '**', '*.json'), recursive=True)):
    for e in json.load(open(f, encoding='utf8')):
        img = re.sub(r'^[0-9a-f]{8}-', '', e['file_upload'])
        if img in tasks:  # 10 images were uploaded twice; keep the first annotation
            continue
        tasks.append(img)
        for r in e['annotations'][0]['result']:
            if r.get('type') != 'rectanglelabels':
                continue
            v, W, H = r['value'], r['original_width'], r['original_height']
            labs = {l.lower() for l in v['rectanglelabels']}
            x1, y1 = v['x'] * W / 100, v['y'] * H / 100
            rows.append(dict(key=img, W=W, H=H, four=bool(labs & FOUR), x1=x1, y1=y1,
                             x2=x1 + v['width'] * W / 100, y2=y1 + v['height'] * H / 100))
gt = pd.DataFrame(rows)
det = pd.concat(pd.read_csv(f).assign(model=os.path.basename(f).split('_')[1])
                for f in glob.glob(os.path.join(DET, 'det_*.csv')))
det['key'] = det.image.str.replace('+', '', regex=False)
# image size from the file itself, so that images without any annotated vehicle are kept
from PIL import Image
files = {f.replace('+', ''): f for f in os.listdir(IMG)}
imgs = pd.DataFrame([(k, *Image.open(os.path.join(IMG, files[k])).size) for k in sorted(set(tasks))],
                    columns=['key', 'W', 'H']).set_index('key')
done = set(det[det.model == 'maskrcnn'].key) & set(det[det.model == 'detr'].key)
missing = set(imgs.index) - done
print('tasks', len(tasks), '| distinct images', len(imgs), '| with annotated boxes', gt.key.nunique(),
      '| run by both detectors', len(imgs) - len(missing))


def iou(b, B):
    ix = np.clip(np.minimum(b[2], B[:, 2]) - np.maximum(b[0], B[:, 0]), 0, None)
    iy = np.clip(np.minimum(b[3], B[:, 3]) - np.maximum(b[1], B[:, 1]), 0, None)
    inter = ix * iy
    return inter / ((b[2] - b[0]) * (b[3] - b[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - inter)


def match(d, g, thr):
    d = d.sort_values('score', ascending=False)[['x1', 'y1', 'x2', 'y2']].values
    g = g[['x1', 'y1', 'x2', 'y2']].values
    used = np.zeros(len(g), bool); tp = 0
    for b in d:
        if len(g) == 0:
            break
        o = iou(b, g); o[used] = -1
        j = int(np.argmax(o))
        if o[j] >= thr:
            used[j] = True; tp += 1
    return tp, len(d) - tp, len(g) - tp


SETTINGS = [('Mask R-CNN', 'maskrcnn', 0.05), ('Mask R-CNN >0.3', 'maskrcnn', 0.3), ('DETR', 'detr', 0.5)]
res = []
for cls, dlab in (('four-wheeled', {'car', 'truck', 'bus'}), ('all vehicles', {'car', 'truck', 'bus', 'motorcycle'})):
    g_all = gt if cls == 'all vehicles' else gt[gt.four]
    for name, m, cut in SETTINGS:
        d_all = det[(det.model == m) & det.label.isin(dlab) & (det.score >= cut)]
        dg, gg = dict(tuple(d_all.groupby('key'))), dict(tuple(g_all.groupby('key')))
        for thr in (0.33, 0.5):
            per = []
            for k, (W, H) in imgs.iterrows():
                if k in missing:
                    continue
                tp, fp, fn = match(dg.get(k, d_all.iloc[:0]), gg.get(k, g_all.iloc[:0]), thr)
                per.append(dict(key=k, res='Low' if W <= 640 else 'High', cam=k[:4], tp=tp, fp=fp, fn=fn))
            per = pd.DataFrame(per)
            if per.empty:
                continue
            for grp, sub in [('Low', per[per.res == 'Low']), ('High', per[per.res == 'High']), ('All', per),
                             ('Camera 2703', per[per.cam == '2703']), ('Other cameras', per[per.cam != '2703'])]:
                if sub.empty:
                    continue
                tp, fp, fn = sub[['tp', 'fp', 'fn']].sum()
                p, r = tp / (tp + fp), tp / (tp + fn)
                res.append(dict(classes=cls, detector=name, iou=thr, group=grp, images=len(sub), tp=tp, fp=fp, fn=fn,
                                precision=p, recall=r, f1=2 * p * r / (p + r), accuracy=tp / (tp + fp + fn)))
out = pd.DataFrame(res); out.to_csv(OUT, index=False)
pd.set_option('display.width', 220)
print(out.round(3).to_string(index=False))
