"""Run Mask R-CNN or DETR (both pre-trained on COCO, no fine-tuning) on the annotated evaluation images.

Writes every detection with score >= 0.05: image, label (COCO name), score, x1, y1, x2, y2 (pixels).
  maskrcnn: torchvision maskrcnn_resnet50_fpn (COCO), defaults box_score_thresh=0.05, 100 detections per image.
            Stand-in for the Cloud TPU Mask R-CNN ResNet-50-FPN saved model used in the paper, which is no
            longer publicly downloadable.
  detr:     facebook/detr-resnet-50, exactly as in the paper's notebook; the paper's cut-off 0.5 is applied later.

Usage: python detect_gt.py <maskrcnn|detr> <image_dir> <out_csv> [part] [nparts] [threads]
"""
import os, sys, csv, time
import torch
from PIL import Image

model_name, img_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
part, nparts = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, 1)
torch.set_num_threads(int(sys.argv[6]) if len(sys.argv) > 6 else 4)
files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith('.jpg'))[part::nparts]

if model_name == 'maskrcnn':
    import torchvision
    from torchvision.transforms.functional import to_tensor
    w = torchvision.models.detection.MaskRCNN_ResNet50_FPN_Weights.COCO_V1
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(weights=w).eval()
    names = w.meta['categories']

    def detect(img):
        o = model([to_tensor(img)])[0]
        return [(names[int(l)], float(s), *map(float, b)) for b, l, s in zip(o['boxes'], o['labels'], o['scores'])]
else:
    from transformers import DetrImageProcessor, DetrForObjectDetection
    proc = DetrImageProcessor.from_pretrained('facebook/detr-resnet-50')
    model = DetrForObjectDetection.from_pretrained('facebook/detr-resnet-50').eval()
    names = model.config.id2label

    def detect(img):
        o = model(**proc(images=img, return_tensors='pt'))
        r = proc.post_process_object_detection(o, threshold=0.05, target_sizes=torch.tensor([img.size[::-1]]))[0]
        return [(names[int(l)], float(s), *map(float, b)) for b, l, s in zip(r['boxes'], r['labels'], r['scores'])]

done = set()
if os.path.exists(out):
    with open(out, newline='') as f:
        done = {r['image'] for r in csv.DictReader(f)}
new = not os.path.exists(out)
t0 = time.time()
with open(out, 'a', newline='') as f, torch.no_grad():
    wr = csv.writer(f)
    if new:
        wr.writerow(['image', 'label', 'score', 'x1', 'y1', 'x2', 'y2'])
    for i, fn in enumerate(files):
        if fn in done:
            continue
        img = Image.open(os.path.join(img_dir, fn)).convert('RGB')
        dets = detect(img)
        wr.writerows([(fn, *d) for d in dets] or [(fn, '', '', '', '', '', '')])  # empty row keeps the image
        f.flush()
        if i % 50 == 0:
            print(f'{model_name} part {part}: {i + 1}/{len(files)}  {time.time() - t0:.0f}s', flush=True)
print('done', flush=True)
