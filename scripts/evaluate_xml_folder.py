import csv
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

folder = Path(sys.argv[1])
SIZE = 96
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def parse_spaces(xml_path):
    out = []
    for node in ET.parse(xml_path).getroot().iter("space"):
        c = node.find("contour")
        if c is None or node.get("occupied") not in ("0", "1"):
            continue
        pts = [(float(p.get("x")), float(p.get("y"))) for p in c.iter("point")]
        if len(pts) >= 3:
            out.append((pts, int(node.get("occupied"))))
    return out


def crop_polygon(img, pts):
    h, w = img.shape[:2]
    pts = [(int(round(x)), int(round(y))) for x, y in pts]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x1, x2, y1, y2 = max(0, min(xs)), min(w, max(xs)), max(0, min(ys)), min(h, max(ys))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    crop = img[y1:y2, x1:x2]
    mask = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.array([(x - x1, y - y1) for x, y in pts], np.int32)], 255)
    crop = cv2.resize(cv2.bitwise_and(crop, crop, mask=mask), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else crop


crops, labels, image_ids, skipped = [], [], [], 0
for xml_path in sorted(folder.glob("*.xml")):
    imgs = [p for p in folder.glob(xml_path.stem + ".*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    if not imgs:
        continue
    img = cv2.imread(str(imgs[0]))
    if img is None:
        print(f"Skipping unreadable image: {imgs[0]}")
        continue
    for pts, lab in parse_spaces(xml_path):
        c = crop_polygon(img, pts)
        if c is None:
            skipped += 1
            continue
        crops.append(c)
        labels.append(lab)
        image_ids.append(xml_path.stem)
y, ids = np.array(labels), np.array(image_ids)
print(f"images {len(set(image_ids))} | spaces {len(y)} | skipped {skipped} | occupied share {y.mean():.3f} (always-'occupied' baseline accuracy {y.mean():.3f})")
if len(y) == 0:
    sys.exit("Nothing loaded: the folder must contain image + XML pairs with the same file name.")


def onnx_scores(path):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inp, out = sess.get_inputs()[0].name, []
    for crop in crops:
        x = np.stack([cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)]).astype(np.float32) / 255.0
        z = sess.run(None, {inp: np.ascontiguousarray(((x - MEAN) / STD).transpose(0, 3, 1, 2))})[0]
        out.append(z[:, 1] - z[:, 0])
    return np.concatenate(out)


def hog_scores(path):
    import joblib
    from skimage.feature import hog
    clf = joblib.load(path)
    feats = [hog(cv2.cvtColor(c, cv2.COLOR_BGR2RGB), orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), channel_axis=2) for c in crops]
    return clf.decision_function(np.asarray(feats, dtype=np.float32))


models = [("Small CNN", "models/cnn_best.onnx", onnx_scores), ("ResNet18", "models/resnet18_best.onnx", onnx_scores),
          ("HOG + Linear SVM", "models/hog_svm.joblib", hog_scores)]
rows = []
for name, path, fn in models:
    if not Path(path).exists():
        print(f"{name}: skipped ({path} not found)")
        continue
    try:
        p = (fn(path) >= 0).astype(int)
    except Exception as e:
        print(f"{name}: skipped ({type(e).__name__}: {e})")
        continue
    tp, tn = int(((p == 1) & (y == 1)).sum()), int(((p == 0) & (y == 0)).sum())
    fp, fn_ = int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum())
    prec, rec, rec_v = tp / max(tp + fp, 1), tp / max(tp + fn_, 1), tn / max(tn + fp, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    acc = (tp + tn) / len(y)
    print(f"\n{name}: accuracy {acc:.4f} | precision {prec:.4f} | recall(occupied) {rec:.4f} | recall(vacant) {rec_v:.4f} | F1 {f1:.4f}")
    print(f"   confusion: TN {tn}  FP {fp}  FN {fn_}  TP {tp}")
    per = sorted(((float((p[ids == i] == y[ids == i]).mean()), i) for i in set(image_ids)))[:3]
    print("   worst images:", ", ".join(f"{i} ({a:.0%})" for a, i in per))
    rows.append([name, len(y), round(acc, 4), round(prec, 4), round(rec, 4), round(rec_v, 4), round(f1, 4), tn, fp, fn_, tp])
if rows:
    with open("external_eval_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "spaces", "accuracy", "precision", "recall_occupied", "recall_vacant", "f1", "TN", "FP", "FN", "TP"])
        w.writerows(rows)
    print("\nSaved external_eval_results.csv")
