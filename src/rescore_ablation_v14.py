r"""
rescore_ablation_v14.py -- is the re-score step more than a tuned threshold?

That is the question a reviewer will put to this paper, and it has a decisive
answer rather than an opinion. The re-scorer is a logistic regression over the
detector's own confidence plus four geometric quantities. If the model fitted on
confidence ALONE performs the same, then the re-score is a monotone transform of
confidence, the leave-one-out threshold on it is exactly a tuned confidence
threshold, and there is no contribution to claim. If the geometry carries real
signal, the gap between "score only" and the full feature set is the size of the
contribution and can be stated as a number.

Two things this file also has to be honest about.

  For a box-only detector like YOLOv11n, two of the seven features -- circularity
  and fill -- are computed from a polygon the detector does not emit, so they are
  constant 1.0 and carry nothing. The feature set is effectively five wide, not
  seven, and the paper should say five.

  Removing the confidence column is not the same kind of ablation as removing a
  geometric one. Confidence is the detector's own opinion and the others are
  measurements of the box; a model without confidence is a different proposal,
  not a smaller one. It is reported for completeness and read separately.

Everything is measured on VALIDATION with the same leave-one-out protocol the
pipeline uses. Test is not read here.

    python rescore_ablation_v14.py
    python rescore_ablation_v14.py --split test    # only after val is recorded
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
from squeeze_yolo_v11 import centre_nms                         # noqa: E402

SEEDS = [42, 5, 1234]
TPL = "../eval_conf_v4_s{s}_{sp}_yolo/dets.json"
OUT = Path("../stats_v14")
CNMS = 0.40


def live_columns(dets):
    """Indices of features that actually vary, and their names."""
    X, names = features(dets)
    keep = [i for i in range(X.shape[1]) if X[:, i].std() > 1e-9]
    return keep, [names[i] for i in keep]


def arm(seed, split, cols, cnms=CNMS):
    """The pipeline restricted to a subset of feature columns."""
    vgt = f"{bb(seed)}/coco/val_segm.json"
    egt = f"{bb(seed)}/coco/{split}_segm.json"
    dv = json.load(open(TPL.format(s=seed, sp="val"), encoding="utf-8"))
    de = json.load(open(TPL.format(s=seed, sp=split), encoding="utf-8"))
    Xv = features(dv)[0][:, cols]
    Xe = features(de)[0][:, cols]
    m = fit_logreg(Xv, match_labels(dv, vgt), 1.0)
    Rv = [dict(x, score=float(p)) for x, p in zip(dv, apply_logreg(m, Xv))]
    Re = [dict(x, score=float(p)) for x, p in zip(de, apply_logreg(m, Xe))]
    if cnms:
        Rv, Re = centre_nms(Rv, CNMS, True), centre_nms(Re, CNMS, True)
    gv, vstem = gt_counts(vgt)
    thr = loo_threshold(Rv, vstem, gv)
    gte, estem = gt_counts(egt)
    c = defaultdict(int)
    for d in Re:
        if float(d["score"]) >= thr:
            c[estem[int(d["image_id"])]] += 1
    per = {k: c[k] - gte[k] for k in gte}
    mae = float(np.mean([abs(v) for v in per.values()]))
    tp, fp, fn = matched_counts(Re, egt, thr)
    f1 = prf(tp, fp, fn)[2]
    ap = ap_of([x for x in Re if float(x["score"]) >= thr], egt)[1]
    return mae, f1, ap, per


def run(cols, split):
    M, F, A, P = [], [], [], []
    for s in SEEDS:
        mae, f1, ap, per = arm(s, split, cols)
        M.append(mae); F.append(f1); A.append(ap)
        P += [per[k] for k in sorted(per)]
    return (float(np.mean(M)), float(np.mean(F)), float(np.mean(A)),
            np.asarray(P, float))


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--split", default="val", choices=["val", "test"])
    a = ap_.parse_args()

    dv = json.load(open(TPL.format(s=42, sp="val"), encoding="utf-8"))
    keep, names = live_columns(dv)
    all_names = features(dv)[1]
    dead = [n for n in all_names if n not in names]
    print(f"  feature columns that vary for this detector: {names}")
    print(f"  constant, carrying nothing:                  {dead}")
    print(f"\n  {a.split.upper()}, 3 seeds, the full pipeline with centre-NMS\n")

    i_score = names.index("score")
    geo = [c for c, n in zip(keep, names) if n != "score"]
    runs = [("full  " + "+".join(names), keep),
            ("score only", [keep[i_score]]),
            ("geometry only, no score", geo)]
    for c, n in zip(keep, names):
        runs.append((f"drop {n}", [x for x in keep if x != c]))

    rows, base = [], None
    print(f"  {'variant':<34}{'MAE':>9}{'F1':>9}{'AP50':>9}{'vs full':>10}")
    for label, cols in runs:
        mae, f1, ap, per = run(cols, a.split)
        if base is None:
            base = (mae, per)
            d = 0.0
        else:
            d = mae - base[0]
        rows.append(dict(variant=label, n_features=len(cols),
                         MAE=round(mae, 4), matched_F1=round(f1, 4),
                         AP50=round(ap, 4), delta_MAE=round(d, 4)))
        print(f"  {label:<34}{mae:9.4f}{f1:9.4f}{ap:9.4f}{d:+10.4f}")

    # the decisive comparison, paired
    print(f"\n  paired bootstrap, full feature set against score alone")
    _, _, _, p_full = run(keep, a.split)
    _, _, _, p_score = run([keep[i_score]], a.split)
    d = np.abs(p_full) - np.abs(p_score)
    bo = np.array([np.mean(np.random.choice(d, len(d))) for _ in range(5000)])
    lo, hi = np.percentile(bo, [2.5, 97.5])
    tag = ("geometry helps" if hi < 0 else
           "geometry hurts" if lo > 0 else "not separable")
    print(f"    n={len(d)}   delta {d.mean():+.4f}  "
          f"95% CI [{lo:+.4f}, {hi:+.4f}]   {tag}")
    print(f"\n  score alone is a monotone transform of the detector's own")
    print(f"  confidence, so its leave-one-out threshold IS a tuned confidence")
    print(f"  threshold. The gap above is what the geometry is worth.")

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"rescore_ablation_{a.split}.csv", "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"\n  -> {OUT}/rescore_ablation_{a.split}.csv")


if __name__ == "__main__":
    main()
