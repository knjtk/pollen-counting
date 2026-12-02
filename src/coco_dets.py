r"""
coco_dets.py -- turn decoded instances into COCO detection records.

Shared by every model so that a difference in the AP table is a difference
between models, not between two people's idea of what a detection record is.

Three things here are decisions, not mechanics, and each is written down because
each will be asked about:

**The image_id comes from the ground-truth file, never from enumeration order.**
COCO ids are arbitrary integers assigned when the dataset was built. Matching
them by position in a sorted directory listing works until one file is missing,
and then every detection is silently attributed to the wrong image and the AP is
quietly wrong rather than obviously broken.

**Boxes are the common ground; masks are the honest metric.** YOLO and Faster
R-CNN emit boxes only, so box AP is the only comparison all four models can
enter. But the proposed method is instance segmentation, and for near-circular
objects a box is measurably more forgiving: at radius 12.5 px, two circles reach
IoU 0.5 at 6.6 px of offset while their boxes reach it at 8.3 px. Box AP is
therefore about 1.26x easier and flatters everyone. Both are emitted.

**The confidence is a heuristic, and that has to be stated.** The three detector
baselines carry a learned objectness score. The proposed method's watershed
decode produces no score at all, so one is assembled from the network's own
heat, boundary and class-margin values inside each instance. AP is sensitive to
how well a score *ranks* correctness, so this is not a like-for-like comparison
and the paper must say so. F1 at the operating point, which needs no score, is
reported alongside for exactly this reason.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

CAT = {"viable": 1, "non_viable": 2}


def load_image_ids(coco_gt_json):
    """{filename stem -> COCO image id}. Stems, because the pipeline writes PNG
    where the GT may record another extension."""
    j = json.load(open(coco_gt_json, encoding="utf-8"))
    return {Path(im["file_name"]).stem: int(im["id"]) for im in j["images"]}


def mask_to_bbox(mask_u8):
    """COCO bbox [x, y, w, h] in float. cv2.boundingRect returns ints and the
    +1 convention differs; do it from the pixel extents directly."""
    ys, xs = np.nonzero(mask_u8)
    if len(xs) == 0:
        return None
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    return [x0, y0, x1 - x0 + 1.0, y1 - y0 + 1.0]


def mask_to_polygon(mask_u8, min_pts=3):
    """COCO polygon segmentation. The outer contour only: a decoded grain is a
    single connected region, and holes are not part of this object model."""
    cs, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in cs:
        c = c.reshape(-1, 2)
        if len(c) < min_pts:
            continue
        polys.append([float(v) for p in c for v in p])
    return polys or None


def instance_records(lab, image_id, labels, scores, want_segm=True, feats=None):
    """One COCO detection dict per instance.

    labels : {instance id -> "viable" | "non_viable"}
    scores : {instance id -> float in [0,1]}
    feats  : {instance id -> {name: value}}, optional. Written under "feat".

    The features exist so a score can be rebuilt offline. Re-running inference
    for each candidate weighting would be cheap in wall time but not in
    discipline: it invites trying a formula, looking at the AP, and trying
    another. With the raw signals on disk the candidates are all scored from one
    fixed detection set, and which one is chosen is a single decision made on
    validation.
    """
    out = []
    for lid in (int(v) for v in np.unique(lab) if v > 0):
        m = (lab == lid).astype(np.uint8)
        box = mask_to_bbox(m)
        if box is None:
            continue
        rec = {"image_id": int(image_id),
               "category_id": CAT[labels.get(lid, "viable")],
               "bbox": [round(v, 2) for v in box],
               "score": float(round(scores.get(lid, 1.0), 5))}
        if feats and lid in feats:
            rec["feat"] = {k: float(round(v, 5)) for k, v in feats[lid].items()}
        if want_segm:
            seg = mask_to_polygon(m)
            if seg is not None:
                rec["segmentation"] = seg
        out.append(rec)
    return out


def mask_records(image_id, masks, category_ids, scores, want_segm=True):
    """One record per mask, kept separate.

    Detector masks overlap; watershed instances do not. Painting overlapping
    masks into one label image -- ml[mask] = k for each in turn -- silently
    destroys them: a detection covered by a later one loses every pixel and
    disappears, and a partly covered one has its box computed from the remainder.
    That is what happened to Mask R-CNN here, and it was invisible at the tuned
    operating point and obvious at conf 0.05, where overlaps are common: its AP50
    fell from 0.768 to 0.614 when it was given *more* detections, which cannot
    happen for a real ranking.

    instance_records() takes a label image and is correct only for a decode that
    produces disjoint instances. Anything with per-object masks belongs here.
    """
    out = []
    for m, cid, sc in zip(masks, category_ids, scores):
        mu = m.astype(np.uint8)
        box = mask_to_bbox(mu)
        if box is None:
            continue
        rec = {"image_id": int(image_id), "category_id": int(cid),
               "bbox": [round(v, 2) for v in box],
               "score": float(round(float(sc), 5))}
        if want_segm:
            seg = mask_to_polygon(mu)
            if seg is not None:
                rec["segmentation"] = seg
        out.append(rec)
    return out


def box_records(image_id, boxes_xyxy, labels, scores):
    """For the box-only baselines. boxes_xyxy is (N,4) in x1,y1,x2,y2."""
    out = []
    for (x1, y1, x2, y2), lb, sc in zip(boxes_xyxy, labels, scores):
        out.append({"image_id": int(image_id),
                    "category_id": int(lb) if isinstance(lb, (int, np.integer))
                    else CAT[lb],
                    "bbox": [round(float(x1), 2), round(float(y1), 2),
                             round(float(x2 - x1), 2), round(float(y2 - y1), 2)],
                    "score": float(round(float(sc), 5))})
    return out


def write(dets, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dets, open(path, "w", encoding="utf-8"))
    n_seg = sum(1 for d in dets if "segmentation" in d)
    print(f"  -> {path}   {len(dets)} detections"
          + (f", {n_seg} with masks" if n_seg else ", boxes only"))
    return path
