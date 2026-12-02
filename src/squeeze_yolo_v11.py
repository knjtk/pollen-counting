r"""
squeeze_yolo_v11.py -- post-processing ideas for the yolo11n + pipeline arm,
all measured on VALIDATION, none on test.

The arm is YOLOv11n detections + a logistic rescorer fitted on that seed's
validation + a leave-one-out counting threshold from the same validation. Its
test MAE is 1.4933 and the oracle ceiling says the pool already contains 94.3%
of touching grains, so the remaining error is selection, not detection. That is
what makes post-processing the right place to push.

Every variant below re-fits the rescorer and re-selects the threshold, so the
comparison is like for like. Nothing here needs a GPU: it all reads dets.json.

Variants:

  base          the arm as it stands
  gate          v9 grain-support gate (aspect >= 3.0 or sqrt(box) > 80 px)
  cnms D        centre-NMS at D px, class agnostic, applied after scoring
  feat+nbr      rescorer gains neighbour-density features
  feat+rank     rescorer gains within-image rank and score-relative features
  feat+both     both feature groups
  softcount     count = sum of probabilities instead of a hard threshold
  perclass      a separate counting threshold per class

    python squeeze_yolo_v11.py
    python squeeze_yolo_v11.py --split test    # only after val is recorded
"""
from __future__ import annotations

import sys as _sys
try:
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from matched_f1_v4 import matched_counts, prf                   # noqa: E402
from rescore_v4 import (bb, ap_of, features, match_labels,      # noqa: E402
                        fit_logreg, apply_logreg)
from circle_pipeline_v4 import gt_counts, loo_threshold         # noqa: E402
from grain_support_v9 import gate as shape_gate                 # noqa: E402

SEEDS = [42, 5, 1234]
TPL = "../eval_conf_v4_s{s}_{sp}_yolo/dets.json"
OUT = Path("../stats_v11")


# ------------------------------------------------------------- features ----
def centres(dets):
    a = np.asarray([d["bbox"] for d in dets], float)
    return np.stack([a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2], 1), a


def extra_feats(dets, want_nbr, want_rank):
    """Extra columns for the rescorer, all computed per image.

    neighbour features say how crowded a detection's surroundings are, which is
    the thing the current feature set is blind to: a box in the middle of a
    clump and a box on its own look identical to a rescorer that only sees the
    box. rank features say where the detection sits in its own image's score
    distribution, which matters because a single global threshold is applied to
    images that differ four-fold in density.
    """
    cols = []
    if not (want_nbr or want_rank):
        return np.zeros((len(dets), 0)), []
    by = defaultdict(list)
    for i, d in enumerate(dets):
        by[d["image_id"]].append(i)
    n_nbr = np.zeros((len(dets), 3))
    n_rank = np.zeros((len(dets), 3))
    for idx in by.values():
        sub = [dets[i] for i in idx]
        C, A = centres(sub)
        side = np.sqrt(A[:, 2] * A[:, 3])
        med = float(np.median(side)) if len(side) else 1.0
        D = np.hypot(C[:, 0][:, None] - C[:, 0][None],
                     C[:, 1][:, None] - C[:, 1][None])
        np.fill_diagonal(D, np.inf)
        s = np.asarray([float(x["score"]) for x in sub])
        near = D / max(med, 1e-6)
        for k, i in enumerate(idx):
            n_nbr[i] = [float((near[k] < 1.0).sum()),
                        float((near[k] < 2.0).sum()),
                        float(np.min(near[k]) if len(near[k]) > 1 else 9.0)]
            r = float((s > s[k]).sum())
            n_rank[i] = [r / max(len(s), 1),
                         s[k] - float(np.median(s)),
                         float(len(s)) / 30.8]      # 30.8 grains/image corpus mean
    if want_nbr:
        cols.append(n_nbr)
    if want_rank:
        cols.append(n_rank)
    names = (["nbr_1r", "nbr_2r", "nbr_min"] if want_nbr else []) + \
            (["rank_frac", "score_vs_med", "n_rel"] if want_rank else [])
    return np.hstack(cols), names


def build_X(dets, want_nbr, want_rank):
    X, names = features(dets)
    E, en = extra_feats(dets, want_nbr, want_rank)
    if E.shape[1]:
        X = np.hstack([X, E]); names = names + en
    return X, names


# ------------------------------------------------------------ centre NMS ---
def centre_nms(dets, d_px, adaptive=False):
    """Greedy, class agnostic, by centre distance. Keeps the higher score.

    adaptive=True reads d_px as a FRACTION of the image's median box side
    instead of an absolute pixel distance. Grain size varies between images
    (median box side 27.1 px, p5 19.4, p95 36.6), so a fixed 10 px is a
    different fraction of a grain in a coarse image than in a fine one.
    """
    if d_px <= 0 or not dets:
        return dets
    by = defaultdict(list)
    for i, x in enumerate(dets):
        by[x["image_id"]].append(i)
    drop = set()
    for idx in by.values():
        idx = sorted(idx, key=lambda i: -float(dets[i]["score"]))
        C, A = centres([dets[i] for i in idx])
        cut = d_px
        if adaptive:
            side = np.sqrt(A[:, 2] * A[:, 3])
            cut = d_px * float(np.median(side)) if len(side) else d_px
        kept = []
        for k in range(len(idx)):
            if any(np.hypot(*(C[k] - C[j])) < cut for j in kept):
                drop.add(idx[k])
            else:
                kept.append(k)
    return [x for i, x in enumerate(dets) if i not in drop]


# ---------------------------------------------------------------- arm ------
def arm(seed, split, *, gate=False, cnms=0.0, nbr=False, rank=False,
        soft=False, perclass=False, adaptive=False):
    vgt = f"{bb(seed)}/coco/val_segm.json"
    egt = f"{bb(seed)}/coco/{split}_segm.json"
    dv = json.load(open(TPL.format(s=seed, sp="val"), encoding="utf-8"))
    de = json.load(open(TPL.format(s=seed, sp=split), encoding="utf-8"))

    Xv, _ = build_X(dv, nbr, rank)
    m = fit_logreg(Xv, match_labels(dv, vgt), 1.0)
    Rv = [dict(x, score=float(p)) for x, p in zip(dv, apply_logreg(m, Xv))]
    Re = [dict(x, score=float(p))
          for x, p in zip(de, apply_logreg(m, build_X(de, nbr, rank)[0]))]
    if gate:
        Rv, Re = shape_gate(Rv), shape_gate(Re)
    if cnms:
        Rv = centre_nms(Rv, cnms, adaptive)
        Re = centre_nms(Re, cnms, adaptive)

    gv, vstem = gt_counts(vgt)
    gte, estem = gt_counts(egt)

    if soft:
        # count = sum of probabilities. No threshold, so nothing is discarded;
        # the calibration constant is the one number selected, on validation.
        def soft_counts(R, stem):
            c = defaultdict(float)
            for d in R:
                c[stem[int(d["image_id"])]] += float(d["score"])
            return c
        cv = soft_counts(Rv, vstem)
        best = (np.inf, 1.0)
        for a in np.arange(0.80, 1.31, 0.01):
            e = np.mean([abs(round(a * cv[k]) - gv[k]) for k in gv])
            if e < best[0]:
                best = (e, float(a))
        alpha = best[1]
        ce = soft_counts(Re, estem)
        per = {k: int(round(alpha * ce[k])) - gte[k] for k in gte}
        thr = alpha
    elif perclass:
        thrs = {}
        for cid in (1, 2):
            sub_v = [d for d in Rv if int(d["category_id"]) == cid]
            gvc = defaultdict(int)
            for a in json.load(open(vgt, encoding="utf-8"))["annotations"]:
                if int(a["category_id"]) == cid:
                    gvc[vstem[a["image_id"]]] += 1
            for k in gv:
                gvc.setdefault(k, 0)
            thrs[cid] = loo_threshold(sub_v, vstem, gvc)
        c = defaultdict(int)
        for d in Re:
            if float(d["score"]) >= thrs[int(d["category_id"])]:
                c[estem[int(d["image_id"])]] += 1
        per = {k: c[k] - gte[k] for k in gte}
        thr = float(np.mean(list(thrs.values())))
    else:
        thr = loo_threshold(Rv, vstem, gv)
        c = defaultdict(int)
        for d in Re:
            if float(d["score"]) >= thr:
                c[estem[int(d["image_id"])]] += 1
        per = {k: c[k] - gte[k] for k in gte}

    mae = float(np.mean([abs(v) for v in per.values()]))
    if soft:
        f1 = ap = float("nan")
    else:
        tp, fp, fn = matched_counts(Re, egt, thr if not perclass else thr)
        f1 = prf(tp, fp, fn)[2]
        ap = ap_of([x for x in Re if float(x["score"]) >= thr], egt)[1]
    return mae, f1, ap, per, thr


# Selected on VALIDATION and recorded here BEFORE test was read:
#   primary   adaptive 0.40   val MAE 1.3467
#   secondary fixed 10 px     val MAE 1.3600, and already read on test in v7
# The validation surface is flat from 9 to 13 px and from 0.35 to 0.45
# adaptive (1.3467 to 1.3867), so the choice between them is inside noise and
# the primary was picked for being scale invariant, not for being 0.013 lower.
VARIANTS = [
    ("base",        dict()),
    ("adapt 0.35",  dict(cnms=0.35, adaptive=True)),
    ("adapt 0.40",  dict(cnms=0.40, adaptive=True)),
    ("adapt 0.45",  dict(cnms=0.45, adaptive=True)),
    ("cnms 11",     dict(cnms=11.0)),
    ("gate",        dict(gate=True)),
    ("cnms 6",      dict(cnms=6.0)),
    ("cnms 8",      dict(cnms=8.0)),
    ("cnms 10",     dict(cnms=10.0)),
    ("cnms 12",     dict(cnms=12.0)),
    ("cnms 14",     dict(cnms=14.0)),
    ("feat+nbr",    dict(nbr=True)),
    ("feat+rank",   dict(rank=True)),
    ("feat+both",   dict(nbr=True, rank=True)),
    ("softcount",   dict(soft=True)),
    ("perclass",    dict(perclass=True)),
    ("both+cnms10", dict(nbr=True, rank=True, cnms=10.0)),
    ("both+gate",   dict(nbr=True, rank=True, gate=True)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    a = ap.parse_args()
    print(f"  yolo11n + pipeline, post-processing sweep, {a.split.upper()}\n")
    print(f"  {'variant':<14}{'MAE':>8}{'delta':>9}{'F1':>9}{'AP50':>9}")

    rows, base_per = [], None
    for name, kw in VARIANTS:
        maes, f1s, aps, per_all = [], [], [], []
        for s in SEEDS:
            mae, f1, apv, per, thr = arm(s, a.split, **kw)
            maes.append(mae); f1s.append(f1); aps.append(apv)
            per_all += [per[k] for k in sorted(per)]
        m = float(np.mean(maes))
        if base_per is None:
            base_per = np.asarray(per_all, float)
            d = 0.0
        else:
            d = m - rows[0]["MAE"]
        rows.append(dict(variant=name, MAE=round(m, 4), delta=round(d, 4),
                         matched_F1=round(float(np.mean(f1s)), 4),
                         AP50=round(float(np.mean(aps)), 4)))
        f1t = rows[-1]["matched_F1"]; apt = rows[-1]["AP50"]
        print(f"  {name:<14}{m:8.4f}{d:+9.4f}"
              + (f"{f1t:9.4f}{apt:9.4f}" if f1t == f1t else f"{'  n/a':>9}{'  n/a':>9}"))

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"squeeze_{a.split}.csv", "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"\n  -> {OUT}/squeeze_{a.split}.csv")
    print("  softcount reports no F1/AP50: it never thresholds, so there is no")
    print("  detection set to match against.")


if __name__ == "__main__":
    main()
