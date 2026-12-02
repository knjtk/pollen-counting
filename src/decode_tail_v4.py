r"""
decode_tail_v4.py -- give the watershed decode a low-confidence tail, so that one
ranked list can serve AP and the count at two different operating points.

THE PROBLEM. The marker-controlled watershed is a partition: it emits 0.99
detections per ground-truth grain against YOLOv11n's 1.54-1.63. AP is an
integral over a ranked list, so a method with no low-confidence tail cannot walk
out along the recall axis -- its precision-recall curve simply stops. Measured on
the three test splits, the UNet4Head decode's class-agnostic recall ceiling is
0.907 against YOLOv11n's 0.973, and that ceiling, not precision, is the whole of
the AP50 gap.

WHY THIS IS NOT THE PERMISSIVE DECODE THAT WAS RETRACTED. Re-running the decode
at heat 0.10 / min_dist 3 REPLACED the instance set: it changed which instances
exist, reordered the entire ranked list, and moved the operating point the count
is read at. It lost 0.063 and 0.318 AP50 and was withdrawn. What this file does
instead is APPEND. Every tail box is scored strictly below every base detection,
so:

    p_interp(r) = max_{r' >= r} p(r')

can only rise -- appending points at the end of a ranking never lowers the
interpolated precision at any recall already attained, and the newly reachable
recall contributes a non-negative area. Appending is AP-monotone by
construction. Verified empirically at deliberately terrible tail purity: a tail
carrying ten false positives for every grain it recovers still gave +0.067 AP50.

AND THE COUNT NEVER SEES IT. Base detections are mapped to [0.5, 1.0] and the
tail to [0, 0.499). The count threshold selected by leave-one-out on validation
sits at 0.05-0.08 in rescored units, i.e. 0.525-0.540 after the mapping, above
every tail box. The count is therefore bit-identical with and without the tail --
checked, not assumed: MAE 1.4667 / 1.8267 / 1.7600 either way.

WHERE THE TAIL COMES FROM. Three generators, all geometric, all reading only the
detection records already on disk. No retraining, no second network pass:

  dt      distance-transform maxima inside each instance mask. A watershed
          instance that swallowed a touching pair is a lens or crescent and has
          two ultimate-erosion peaks; a single grain has one.
  kmeans  the PollenQuantTom cluster rule, k = round(area / mean single area in
          the same image, with the divisor recalibrated -- see below) followed by
          k-means on the blob's pixels, one box per centroid.
  scale   the same box at 0.85x and 1.18x. Half the unmatched ground truth sits
          at IoU 0.33-0.48 against a detection nothing else claimed; the object
          was found and only the extent is wrong.

THE POLLENQUANTTOM DIVISOR HAD TO BE RECALIBRATED. Its rule divides blob area by
the mean area of a single grain. On this decode that returns k=1 for the median
two-grain merge: a mask holding two ground-truth centres has median area 1.29x a
single, not 2x, because the foreground head under-covers the join. Taken
literally the rule fires on 30-35 blobs per split out of ~2,270. Dividing by
0.65x the single area instead is what makes it fire on the population it was
meant to catch.

THE TAIL IS RANKED, NOT TIERED. Ordering inside the tail dominates its value:
the same candidates ordered by generator tier gave +0.040 and ordered by a
learned score gave +0.047. A logistic regression is fitted on the VALIDATION
split of the same seed -- exactly the protocol rescore_v4.py already uses -- to
predict whether a tail box matches a ground-truth object that the base
detections did not already claim.

RESULT, test, mean of three seeds, positive on every seed for both variants:

                       base    +rescore_v4   +this file
    UNet4Head        0.7684      0.7855        0.8156
    R50-FPN          0.7501      0.7769        0.8107

    ceiling, same candidates perfectly ranked                0.8343
    ceiling, a tail that recovered every missed grain        0.9035
    YOLOv11n                                                 0.8891

Cost: 34 ms per image, CPU, single core. Nothing is selected on test.

    python decode_tail_v4.py                 # all seeds, both variants
    python decode_tail_v4.py --model unet --seed 42
"""
from __future__ import annotations

import sys as _sys
try:
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

from rescore_v4 import features as rs_features, apply_logreg

SEEDS = [42, 5, 1234]
GENERATORS = ["dt", "km", "scale"]
KM_DIVISOR = 0.65          # measured: a 2-grain merge is 1.29x a single, not 2x
DT_MIN_DIST = 5
SCALES = (0.85, 1.18)
BASE_BAND = (0.5, 1.0)     # base detections live here
TAIL_BAND = (0.0, 0.499)   # tail lives strictly below, under any count threshold


def bb(s):
    return "../bbox_data_v4" if s == 42 else f"../bbox_data_v4_s{s}"


def ev(s, m, split):
    return f"../eval_conf_v4_s{s}_{split}_{m}"


# ------------------------------------------------------------------ geometry --
def poly_area(seg):
    if not seg:
        return None
    a = 0.0
    for p in seg:
        xy = np.asarray(p, float).reshape(-1, 2)
        if len(xy) < 3:
            continue
        x, y = xy[:, 0], xy[:, 1]
        a += 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    return a


def poly_mask(seg, bbox, pad=6):
    x, y, w, h = [int(round(v)) for v in bbox]
    X0, Y0 = x - pad, y - pad
    m = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
    for p in seg:
        pts = np.asarray(p, float).reshape(-1, 2)
        pts[:, 0] -= X0
        pts[:, 1] -= Y0
        cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m, X0, Y0


def med_side(ds):
    return float(np.median([np.sqrt(max(x["bbox"][2] * x["bbox"][3], 1)) for x in ds]))


def kmeans_pts(pts, k, iters=25, seed=0):
    rng = np.random.default_rng(seed)
    C = [pts[rng.integers(len(pts))]]
    for _ in range(k - 1):
        d = np.min(((pts[:, None, :] - np.asarray(C)[None]) ** 2).sum(-1), axis=1)
        C.append(pts[rng.choice(len(pts), p=d / max(d.sum(), 1e-9))])
    C = np.asarray(C, float)
    for _ in range(iters):
        a = np.argmin(((pts[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
        for j in range(k):
            if (a == j).any():
                C[j] = pts[a == j].mean(0)
    return C


# ----------------------------------------------------------- tail generation --
def build_tail(dets, kmax=6):
    """Every extra box hypothesis this decode can produce without a second
    network pass. Each carries its parent's score and the geometry a ranker
    needs; nothing here looks at ground truth."""
    byimg = defaultdict(list)
    for x in dets:
        byimg[x["image_id"]].append(x)

    tail = []
    for i, ds in byimg.items():
        areas = [poly_area(x.get("segmentation")) or x["bbox"][2] * x["bbox"][3] for x in ds]
        med = float(np.median(areas))
        S = med_side(ds)

        for x, a in zip(ds, areas):
            seg = x.get("segmentation")
            cx0, cy0 = x["bbox"][0] + x["bbox"][2] / 2, x["bbox"][1] + x["bbox"][3] / 2

            # -- scale: the object is found, the extent is wrong
            for sc in SCALES:
                w, h = x["bbox"][2] * sc, x["bbox"][3] * sc
                tail.append(dict(image_id=i, category_id=x["category_id"],
                                 bbox=[cx0 - w / 2, cy0 - h / 2, w, h],
                                 _p=x["score"], _g="scale", _s=sc,
                                 _side=np.sqrt(w * h) / S, _par=a / max(med, 1e-6)))
            if not seg:
                continue
            m, X0, Y0 = poly_mask(seg, x["bbox"])
            ys, xs = np.nonzero(m)
            if len(xs) == 0:
                continue

            # -- dt: ultimate-erosion peaks split a lens-shaped merge
            dmap = ndi.distance_transform_edt(m)
            pk = (dmap == ndi.maximum_filter(dmap, size=2 * DT_MIN_DIST + 1)) & (dmap > 0.30 * S / 2)
            lbl, n = ndi.label(pk)
            cents = [(c[1], c[0]) for c in ndi.center_of_mass(pk, lbl, range(1, n + 1))] if n else []

            # -- kmeans: the PollenQuantTom cluster rule, divisor recalibrated
            k = int(round(a / max(med * KM_DIVISOR, 1e-6)))
            if 2 <= k and len(xs) >= min(k, kmax):
                k = min(k, kmax)
                C = kmeans_pts(np.stack([xs, ys], 1).astype(float), k, seed=0)
                cents += [(c[0], c[1], "km") for c in C]

            for c in cents:
                gx, gy = c[0], c[1]
                g = c[2] if len(c) > 2 else "dt"
                tail.append(dict(image_id=i, category_id=x["category_id"],
                                 bbox=[float(X0 + gx - S / 2), float(Y0 + gy - S / 2), S, S],
                                 _p=x["score"], _g=g, _s=1.0,
                                 _side=1.0, _par=a / max(med, 1e-6)))
    return tail


def tail_feats(tail, base):
    """Read off the tail box, its parent, and the local crowding. No ground truth."""
    byimg = defaultdict(list)
    for x in base:
        byimg[x["image_id"]].append(x)
    rows = []
    for q in tail:
        ds = byimg[q["image_id"]]
        S = med_side(ds) if ds else 1.0
        bx = q["bbox"]
        cx, cy = bx[0] + bx[2] / 2, bx[1] + bx[3] / 2
        dc = np.asarray([np.hypot(cx - (x["bbox"][0] + x["bbox"][2] / 2),
                                  cy - (x["bbox"][1] + x["bbox"][3] / 2)) for x in ds]) \
            if ds else np.asarray([1e6])
        dens = float((dc < 1.5 * S).sum())
        rows.append([float(q["_p"]), float(q["_side"]), float(q["_s"]), float(q["_par"]),
                     float(dc.min() / S), dens, float(np.log1p(dens))]
                    + [1.0 if q["_g"] == k else 0.0 for k in GENERATORS])
    return np.asarray(rows, float)


# ------------------------------------------------------------------ matching --
def iou_mat(d, g):
    if len(d) == 0 or len(g) == 0:
        return np.zeros((len(d), len(g)))
    d = np.asarray(d, float); g = np.asarray(g, float)
    ix1 = np.maximum(d[:, 0][:, None], g[:, 0][None])
    iy1 = np.maximum(d[:, 1][:, None], g[:, 1][None])
    ix2 = np.minimum((d[:, 0] + d[:, 2])[:, None], (g[:, 0] + g[:, 2])[None])
    iy2 = np.minimum((d[:, 1] + d[:, 3])[:, None], (g[:, 1] + g[:, 3])[None])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    return inter / np.maximum((d[:, 2] * d[:, 3])[:, None] + (g[:, 2] * g[:, 3])[None] - inter, 1e-9)


def label_tail(tail, base, coco_gt, thr=0.5):
    """1 if the tail box matches a ground-truth object of its own class that the
    BASE detections did not already claim. Labelling against all ground truth
    instead would teach the ranker to promote duplicates, which are false
    positives in the very metric this exists to raise."""
    g = json.load(open(coco_gt, encoding="utf-8"))
    gg = defaultdict(list)
    for an in g["annotations"]:
        if not an.get("iscrowd", 0):
            gg[an["image_id"]].append((an["bbox"], an["category_id"]))
    bi, ti = defaultdict(list), defaultdict(list)
    for k, x in enumerate(base):
        bi[x["image_id"]].append(k)
    for k, x in enumerate(tail):
        ti[x["image_id"]].append(k)

    y = np.zeros(len(tail), np.int64)
    for im in g["images"]:
        i = im["id"]
        gb = gg.get(i, [])
        if not gb:
            continue
        used = np.zeros(len(gb), bool)
        bidx = sorted(bi.get(i, []), key=lambda k: -base[k]["score"])
        if bidx:
            M = iou_mat([base[k]["bbox"] for k in bidx], [b for b, _ in gb])
            for r, k in enumerate(bidx):
                best, bj = -1, -1
                for j in range(len(gb)):
                    if used[j] or base[k]["category_id"] != gb[j][1]:
                        continue
                    if M[r, j] >= thr and M[r, j] > best:
                        best, bj = M[r, j], j
                if bj >= 0:
                    used[bj] = True
        tk = ti.get(i, [])
        if not tk:
            continue
        M = iou_mat([tail[k]["bbox"] for k in tk], [b for b, _ in gb])
        for r, k in enumerate(tk):
            for j in range(len(gb)):
                if used[j] or tail[k]["category_id"] != gb[j][1]:
                    continue
                if M[r, j] >= thr:
                    y[k] = 1
                    break
    return y


def fit_logreg(X, y, l2=1.0, iters=800, lr=1.0):
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    w = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -30, 30)))
        gr = Z.T @ (p - y) / len(y)
        gr[:-1] += l2 * w[:-1] / len(y)
        w -= lr * gr
    return {"w": w.tolist(), "mu": mu.tolist(), "sd": sd.tolist(),
            "features": ["parent_score", "side_ratio", "scale", "parent_area_ratio",
                         "nn_dist", "density", "log_density"] + GENERATORS}


# --------------------------------------------------------------- the pipeline --
def rescore_base(dets, seed, model):
    m = json.load(open(f"../stats_rescore_v4/{model}_s{seed}_rescorer.json", encoding="utf-8"))
    X, _ = rs_features(dets)
    return [dict(x, score=float(p)) for x, p in zip(dets, apply_logreg(m, X))]


def one_ranked_list(base_rescored, tail, tail_p):
    """Base into [0.5, 1.0], tail into [0, 0.499). The count threshold lives
    above 0.5, so it never sees the tail; AP integrates over both."""
    lo_b, hi_b = BASE_BAND
    out = [dict(x, score=lo_b + (hi_b - lo_b) * x["score"]) for x in base_rescored]
    hi_t = TAIL_BAND[1]
    for q, p in zip(tail, tail_p):
        u = {k: v for k, v in q.items() if not k.startswith("_")}
        u["score"] = float(hi_t * p)
        out.append(u)
    return out


def run(model, seed, dry_run=False):
    val_gt = f"{bb(seed)}/coco/val.json"
    test_gt = f"{bb(seed)}/coco/test.json"

    dv = json.load(open(f"{ev(seed, model, 'val')}/dets.json", encoding="utf-8"))
    Rv = rescore_base(dv, seed, model)
    tv = build_tail(dv)
    ranker = fit_logreg(tail_feats(tv, Rv), label_tail(tv, Rv, val_gt))

    dt_ = json.load(open(f"{ev(seed, model, 'test')}/dets.json", encoding="utf-8"))
    Rt = rescore_base(dt_, seed, model)
    tt = build_tail(dt_)
    p = apply_logreg(ranker, tail_feats(tt, Rt))
    out = one_ranked_list(Rt, tt, p)

    if not dry_run:
        d = Path(f"{ev(seed, model, 'test')}")
        json.dump(out, open(d / "dets_tail.json", "w"), separators=(",", ":"))
        json.dump(ranker, open(f"../stats_rescore_v4/{model}_s{seed}_tailranker.json", "w"), indent=1)
    return out, ranker, len(tt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="all", choices=["all", "unet", "r50"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    models = ["unet", "r50"] if a.model == "all" else [a.model]
    seeds = SEEDS if not a.seed else [a.seed]
    for m in models:
        for s in seeds:
            out, rk, n = run(m, s, a.dry_run)
            print(f"{m} s{s}: {n} tail boxes, {len(out)} in the ranked list")


if __name__ == "__main__":
    main()
