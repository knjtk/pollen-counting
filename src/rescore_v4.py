r"""
rescore_v4.py -- give every method a learned confidence, fitted on validation.

The proposed method's watershed decode produces instances and no score, so one
was assembled by hand from heat and foreground values. Measured on seed-42
validation it spans 0.610-0.958, sd 0.078, against YOLOv11n's 0.050-0.903, sd
0.286. AP is an integral over the ranking that score induces, and a score that
places every detection in the top third of its own range cannot rank anything.
The symptom is a matched-F1 gap to YOLOv11n of 0.020 sitting next to an AP50 gap
of 0.121: the grains are being found, they are not being ordered.

What the hand-made score cannot see is shape. A watershed instance that merged
two touching grains is large and non-circular, and both of those are measurable
from the detection record itself. So: fit a logistic regression on validation
that predicts whether a detection matches a ground-truth object at IoU 0.5, from
geometry the record already carries, and use its probability as the score.

**Every method gets it, fitted on its own validation split.** Otherwise this is
not a repair, it is an advantage handed to one entrant. The baselines gain
little -- they already have a learned objectness score -- and that asymmetry is
the result, not a problem with the experiment.

Two honesty notes that belong in the paper:

  * this is model selection on labelled validation data. It is a *learned*
    score, which is what the baselines have had all along, so it removes the
    "heuristic score, not comparable" caveat rather than adding a new one.
  * each seed fits on its OWN validation split and applies to its OWN test
    split. The first version fitted once on seed 42 and applied everywhere, on
    the reasoning that fitting per seed would be three selections reported as
    one. That reasoning was wrong twice over. The three seeds are re-partitions
    of one corpus, so seed 42's validation images turn up inside seed 5's test
    split (10 of 75) and seed 1234's (16 of 75) -- the rescorer had seen their
    ground truth. And it is not three selections: it is the same protocol the
    decode and confidence thresholds already use, where each seed selects on its
    own validation and is scored on its own test, precisely so that the three
    numbers are independent replicates of the whole pipeline. assert_disjoint
    below makes the leak impossible to reintroduce.

    python rescore_v4.py
    python rescore_v4.py --dry-run

Fitting reads validation. Test is read once per method per seed, at the end.
"""
from __future__ import annotations

import sys as _sys
try:
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import argparse
import contextlib
import copy
import csv
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

MODELS = {"unet": "UNet4Head (ours)", "r50": "R50-FPN (COCO)",
          "maskrcnn": "Mask R-CNN", "faster": "Faster R-CNN", "yolo": "YOLOv11n"}
SEEDS = [42, 5, 1234]
FIT_SEED = 42


def bb(s):
    return "../bbox_data_v4" if s == 42 else f"../bbox_data_v4_s{s}"


def ev(s, m, split):
    return f"../eval_conf_v4_s{s}_{split}_{m}"


# --------------------------------------------------------------- features ---
def poly_area_perim(seg):
    """Area and perimeter of a COCO polygon, or (None, None)."""
    if not seg or not isinstance(seg, list) or not seg:
        return None, None
    p = seg[0]
    if not isinstance(p, list) or len(p) < 6:
        return None, None
    xy = np.asarray(p, float).reshape(-1, 2)
    x, y = xy[:, 0], xy[:, 1]
    a = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    d = np.diff(np.vstack([xy, xy[:1]]), axis=0)
    return a, float(np.hypot(d[:, 0], d[:, 1]).sum())


def features(dets):
    """(X, names). Everything is read off the detection record.

    No feature requires re-running inference, which is what makes this
    applicable to all five methods including the two that emit boxes only.
    """
    med = defaultdict(list)
    for d in dets:
        med[d["image_id"]].append(d["bbox"][2] * d["bbox"][3])
    med = {k: float(np.median(v)) if v else 1.0 for k, v in med.items()}

    rows = []
    for d in dets:
        x, y, w, h = d["bbox"]
        w, h = max(w, 1e-6), max(h, 1e-6)
        box = w * h
        ar, per = poly_area_perim(d.get("segmentation"))
        # box-only methods get the box as their region; the feature then carries
        # no shape information for them, which is honest -- they have none
        area = ar if ar else box
        circ = (4 * np.pi * ar / (per * per)) if (ar and per) else 1.0
        ratio = box / max(med.get(d["image_id"], 1.0), 1e-6)
        rows.append([
            float(d["score"]),
            max(w, h) / min(w, h),                 # aspect
            float(np.sqrt(box)),
            float(ratio),
            float(np.exp(-abs(np.log(max(ratio, 1e-6))))),   # size_ok
            float(np.clip(circ, 0.0, 1.5)),
            float(np.clip(area / box, 0.0, 1.5)),  # fill
        ])
    names = ["score", "aspect", "sqrt_box", "area_ratio", "size_ok",
             "circularity", "fill"]
    return np.asarray(rows, float), names


# --------------------------------------------------------------- matching ---
def iou_matrix(a, b):
    ax, ay, aw, ah = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bx, by, bw, bh = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    x1 = np.maximum(ax[:, None], bx[None]); y1 = np.maximum(ay[:, None], by[None])
    x2 = np.minimum((ax + aw)[:, None], (bx + bw)[None])
    y2 = np.minimum((ay + ah)[:, None], (by + bh)[None])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / np.clip((aw * ah)[:, None] + (bw * bh)[None] - inter, 1e-9, None)


def match_labels(dets, coco_gt, thr=0.5):
    """1 if the detection matches a GT of its own category at IoU>=thr.

    Greedy by descending score, one GT per detection, exactly the rule COCOeval
    applies -- a different matching rule here would train the rescorer on a
    target the metric does not use.
    """
    g = json.load(open(coco_gt, encoding="utf-8"))
    gt = defaultdict(list)
    for an in g["annotations"]:
        if an.get("iscrowd", 0) == 0:
            gt[(an["image_id"], an["category_id"])].append(an["bbox"])
    by = defaultdict(list)
    for i, d in enumerate(dets):
        by[(d["image_id"], d["category_id"])].append(i)

    y = np.zeros(len(dets), np.int64)
    for key, idx in by.items():
        boxes = gt.get(key)
        if not boxes:
            continue
        idx = sorted(idx, key=lambda i: -dets[i]["score"])
        M = iou_matrix(np.array([dets[i]["bbox"] for i in idx], float),
                       np.array(boxes, float))
        taken = np.zeros(M.shape[1], bool)
        for r, i in enumerate(idx):
            c = np.where(~taken, M[r], -1)
            j = int(c.argmax())
            if c[j] >= thr:
                taken[j] = True
                y[i] = 1
    return y


# ------------------------------------------------------------------- model ---
def fit_logreg(X, y, l2=1.0, iters=300):
    """Plain IRLS-free gradient descent with L2. Deterministic, no dependency.

    scikit-learn would do this in one line, but it is not a declared dependency
    of this project and a silent import failure mid-experiment is worse than
    twenty lines here. Features are standardised so one L2 strength is sensible
    for all of them.
    """
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    w = np.zeros(Z.shape[1])
    lr = 1.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -30, 30)))
        gr = Z.T @ (p - y) / len(y)
        gr[:-1] += l2 * w[:-1] / len(y)
        w -= lr * gr
    return {"w": w.tolist(), "mu": mu.tolist(), "sd": sd.tolist()}


def apply_logreg(model, X):
    w = np.asarray(model["w"]); mu = np.asarray(model["mu"]); sd = np.asarray(model["sd"])
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    return 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -30, 30)))


def stems_of(coco_gt):
    return {Path(im["file_name"]).stem
            for im in json.load(open(coco_gt, encoding="utf-8"))["images"]}


def assert_disjoint(fit_gt, apply_gt):
    """The split fitted on must share no image with the split scored on.

    Across seeds this is not automatic: the three seeds re-partition one corpus,
    so seed 42's validation set contains images that seed 5 and seed 1234 hold
    out for test. Fitting once and applying everywhere leaked 13% and 21% of
    those test images, and the two contaminated splits duly reported roughly
    three times the gain of the clean one.
    """
    ov = stems_of(fit_gt) & stems_of(apply_gt)
    if ov:
        raise SystemExit(
            f"{len(ov)} images appear in both {fit_gt} and {apply_gt}, "
            f"e.g. {sorted(ov)[:3]}.\nFitting on one and scoring on the other "
            f"would report a number the rescorer had already seen.")


def ap_of(dets, coco_gt):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(coco_gt)
        e = COCOeval(gt, gt.loadRes(copy.deepcopy(dets)), "bbox")
        e.evaluate(); e.accumulate(); e.summarize()
    return float(e.stats[0]), float(e.stats[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--out", default="../stats_rescore_v4")
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    names = [m.strip() for m in a.models.split(",") if m.strip()]

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    print("=" * 84)
    print("LEARNED CONFIDENCE -- each seed fits on its own validation split")
    print("=" * 84)
    print("  every method is fitted and applied identically, per seed, and the")
    print("  fit split is checked to share no image with the split it scores\n")

    rows = []
    for m in names:
        print(f"\n  {MODELS.get(m, m)}")
        for sd_ in SEEDS:
            vd = Path(ev(sd_, m, "val")) / "dets.json"
            td = Path(ev(sd_, m, "test")) / "dets.json"
            if not (vd.exists() and td.exists()):
                print(f"    seed {sd_:<5} missing dets")
                continue
            fit_gt = f"{bb(sd_)}/coco/val_segm.json"
            app_gt = f"{bb(sd_)}/coco/test_segm.json"
            assert_disjoint(fit_gt, app_gt)

            dv = json.load(open(vd, encoding="utf-8"))
            Xv, fnames = features(dv)
            yv = match_labels(dv, fit_gt)
            if a.dry_run:
                print(f"    seed {sd_:<5} {len(dv)} val dets, "
                      f"{yv.mean() * 100:.1f}% match, {Xv.shape[1]} features")
                continue
            model = fit_logreg(Xv, yv, a.l2)
            model["features"] = fnames
            json.dump(model, open(out / f"{m}_s{sd_}_rescorer.json", "w"), indent=1)

            d0 = json.load(open(td, encoding="utf-8"))
            Xt, _ = features(d0)
            d1 = copy.deepcopy(d0)
            for r, v in zip(d1, apply_logreg(model, Xt)):
                r["score"] = float(v)
            AP0, AP50_0 = ap_of(d0, app_gt)
            AP1, AP50_1 = ap_of(d1, app_gt)
            rows.append({"model": m, "seed": sd_, "AP_before": round(AP0, 4),
                         "AP_after": round(AP1, 4), "AP50_before": round(AP50_0, 4),
                         "AP50_after": round(AP50_1, 4), "n_dets": len(d0)})
            w = np.asarray(model["w"][:-1])
            top = np.argsort(-np.abs(w))[:3]
            print(f"    seed {sd_:<5} AP50 {AP50_0:.4f} -> {AP50_1:.4f} "
                  f"({AP50_1 - AP50_0:+.4f})   "
                  + ", ".join(f"{fnames[i]} {w[i]:+.2f}" for i in top))

    if a.dry_run or not rows:
        return

    print("\n" + "=" * 84)
    print("TEST AP50, mean over seeds")
    print("=" * 84)
    print(f"  {'method':<22}{'before':>9}{'after':>9}{'change':>9}   per seed")
    print("  " + "-" * 74)
    for m in names:
        v = [r for r in rows if r["model"] == m]
        if not v:
            continue
        b = np.mean([r["AP50_before"] for r in v])
        aa = np.mean([r["AP50_after"] for r in v])
        d = [r["AP50_after"] - r["AP50_before"] for r in v]
        sign = "all up" if all(x > 0 for x in d) else (
            "all down" if all(x < 0 for x in d) else "SIGN FLIPS")
        print(f"  {MODELS.get(m, m):<22}{b:>9.4f}{aa:>9.4f}{aa - b:>+9.4f}   "
              + " ".join(f"{x:+.4f}" for x in d) + f"   {sign}")

    with open(out / "rescore.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"\n  A gain here is a gain in RANKING, not in detection. Matched F1 at")
    print("  the operating point is unchanged -- the same instances are found,")
    print("  they are ordered better. Report both or the claim overstates itself.")
    print(f"  -> {out / 'rescore.csv'}")


if __name__ == "__main__":
    main()
