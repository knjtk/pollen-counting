r"""
block_disjoint_v21.py -- how much of the margin survives when the calibration
cannot see the imaging session it is being tested on.

THE OBJECTION, AND WHY IT LANDS. The paper's whole margin sits in three stages
that are fitted on validation predictions: the logistic re-scorer, the merge
radius, and the counting threshold. The detector weights never change. Those
three constants are exactly what session-level leakage would flatter, because
"0.40 x the median box side" and a counting threshold transfer especially well
between images that share a suspension, a stain batch, a focus setting and a
white balance. The paper reported the leakage and reported the ablation, and
did not connect them.

It also closed a door it did not need to close, by saying that measuring this
requires a grouped split and therefore retraining. Retraining is needed only to
make the DETECTOR block-disjoint. The three calibrated stages can be re-fitted
under a block-disjoint rule at no training cost at all, and they are where the
margin lives.

WHAT THIS DOES. Test images are grouped by imaging block. For each block, the
three stages are re-fitted using only the validation images that fall in a
different block, and the test images of that block are scored with them. The
original protocol is run in the same loop so the two are paired image by image.

Grouping is by 20-minute gaps, 13 blocks, which excludes the whole imaging
session rather than only the physical slide. That is the stronger test and the
one the objection is about. A 60-second slide grouping was tried first and
abandoned: 101 groups means 101 separate re-fits per seed per method, and it
did not finish, while excluding one slide out of 101 barely changes the
calibration pool anyway.

The number of validation images left after filtering is reported for every
block. Without it a shrinking margin cannot be told apart from a calibration
set that simply became too small to estimate anything.

    python block_disjoint_v21.py

Writes ../stats_v21/block_disjoint.csv
"""
from __future__ import annotations

import sys as _sys

try:
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import csv
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rescore_v4 import features, match_labels, fit_logreg, apply_logreg  # noqa: E402
from circle_pipeline_v4 import gt_counts, loo_threshold                  # noqa: E402
from squeeze_yolo_v11 import centre_nms                                  # noqa: E402
from reviewer_fixes_v15 import (SEEDS, VIABLE, NONVIABLE, load, gt,      # noqa: E402
                                per_class_gt)

OUT = Path("../stats_v21")
_FEAT = {}


def feats(dets, key):
    """features() over the same detection list is recomputed once per block
    otherwise, which is where the first run spent its time."""
    if key not in _FEAT:
        _FEAT[key] = features(dets)[0]
    return _FEAT[key]
GROUPS = Path("../stats_v18/slide_groups.csv")
RADII = [0.30, 0.35, 0.40, 0.45, 0.50]


def grouping(gap_s):
    rows = list(csv.DictReader(open(GROUPS, encoding="utf-8")))
    by = defaultdict(list)
    for r in rows:
        by[datetime.fromisoformat(r["taken"]).date()].append(
            (datetime.fromisoformat(r["taken"]), r["stem"]))
    out, n = {}, 0
    for d in sorted(by):
        prev = None
        for t, stem in sorted(by[d]):
            if prev is not None and (t - prev).total_seconds() > gap_s:
                n += 1
            out[stem] = n
            prev = t
        n += 1
    return out


def counts_from(dets, thr, stem, keys):
    c = {k: {VIABLE: 0, NONVIABLE: 0} for k in keys}
    for d in dets:
        if float(d.get("score", 0.0)) >= thr:
            k = int(d.get("category_id", VIABLE))
            if k in (VIABLE, NONVIABLE):
                c[stem[int(d["image_id"])]][k] += 1
    return c


def fit_stages(dv, keep_v, seed, use_rescore, radii):
    """Return (scorer or None, radius, threshold) from a filtered validation
    pool.

    gt_counts returns {stem: total}, an int per image, not the per-class dict
    that per_class_gt returns. Selecting the radius on totals is what the
    original pipeline does, so this matches it; treating the value as a dict
    was a bug that stopped the first run.
    """
    m = None
    if use_rescore:
        Xv = features(dv)[0]
        m = fit_logreg(Xv, match_labels(dv, gt(seed, "val")), 1.0)
        dv = [dict(x, score=float(p)) for x, p in zip(dv, apply_logreg(m, Xv))]
    gv, vstem = gt_counts(gt(seed, "val"))
    # score only the images that survived the block filter
    names = {vstem[i] for i in keep_v if i in vstem}
    sub = {k: v for k, v in gv.items() if k in names}
    best = None
    for r in (radii or [None]):
        d2 = centre_nms(dv, r, True) if r else dv
        thr = loo_threshold(d2, vstem, sub)
        c = defaultdict(int)
        for d in d2:
            if float(d.get("score", 0.0)) >= thr:
                c[vstem[int(d["image_id"])]] += 1
        mae = float(np.mean([abs(c[k] - sub[k]) for k in sub])) if sub else np.inf
        if best is None or mae < best[0]:
            best = (mae, r, thr)
    return m, best[1], best[2]


def run_condition(seed, group, disjoint, use_rescore, use_merge):
    """Per-test-image absolute count error under one calibration rule."""
    de, dv_all = load(seed, "test", "yolo"), load(seed, "val", "yolo")
    feats(de, ("te", seed))
    gtc, tstem = per_class_gt(seed, "test")
    _, vstem = gt_counts(gt(seed, "val"))
    vgt, _ = per_class_gt(seed, "val")

    tblock = {s: group.get(s) for s in gtc}
    vblock = {s: group.get(s) for s in vstem.values()}
    by_block = defaultdict(list)
    for s in gtc:
        by_block[tblock[s]].append(s)

    err, nval = {}, {}
    for b, stems in by_block.items():
        if disjoint and b is not None:
            keep_v = {i for i, s in vstem.items() if vblock.get(s) != b}
        else:
            keep_v = set(vstem)
        dv = [x for x in dv_all if int(x["image_id"]) in keep_v]
        nleft = len(keep_v)
        if nleft < 10 or not dv:
            for s in stems:
                err[s], nval[s] = np.nan, nleft
            continue
        m, r, thr = fit_stages(dv, keep_v, seed, use_rescore,
                               RADII if use_merge else None)
        d2 = de
        if m is not None:
            d2 = [dict(x, score=float(p))
                  for x, p in zip(d2, apply_logreg(m, feats(d2, ("te", seed))))]
        if r:
            d2 = centre_nms(d2, r, True)
        pred = counts_from(d2, thr, tstem, gtc)
        for s in stems:
            err[s] = abs((pred[s][VIABLE] + pred[s][NONVIABLE]) -
                         (gtc[s][VIABLE] + gtc[s][NONVIABLE]))
            nval[s] = nleft
    return err, nval


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for gname, gap in (("block (20 min)", 1200.0),):
        group = grouping(gap)
        ng = len(set(group.values()))
        print(f"\n{'='*74}\n  {gname}: {ng} groups over {len(group)} crops\n{'='*74}")
        print(f"  {'method':<12}{'calibration':<16}{'MAE':>8}{'per split':>26}"
              f"{'val imgs left':>15}")
        store = {}
        for label, rs, mg in (("Proposed", True, True),
                              ("YOLOv11n", False, False)):
            for cond, dj in (("original", False), ("disjoint", True)):
                per, nv, allerr = [], [], {}
                for s in SEEDS:
                    e, n = run_condition(s, group, dj, rs, mg)
                    v = np.array([x for x in e.values() if np.isfinite(x)], float)
                    per.append(float(v.mean()))
                    nv.append(float(np.mean(list(n.values()))))
                    allerr[s] = e
                store[(label, cond)] = allerr
                print(f"  {label:<12}{cond:<16}{np.mean(per):>8.4f}"
                      f"{'  '.join(f'{x:.3f}' for x in per):>26}"
                      f"{np.mean(nv):>15.1f}")
                rows.append([gname, label, cond, round(float(np.mean(per)), 4)]
                            + [round(x, 4) for x in per]
                            + [round(float(np.mean(nv)), 1)])
        # paired margin, image by image, both conditions
        print()
        for cond in ("original", "disjoint"):
            d = []
            for s in SEEDS:
                a, b = store[("Proposed", cond)][s], store[("YOLOv11n", cond)][s]
                for k in a:
                    if np.isfinite(a[k]) and np.isfinite(b[k]):
                        d.append(a[k] - b[k])
            d = np.array(d, float)
            print(f"  margin, {cond:<9} Proposed - YOLOv11n = {d.mean():+.4f}"
                  f"   (n={len(d)})")
            rows.append([gname, "margin", cond, round(float(d.mean()), 4),
                         "", "", "", len(d)])

    with open(OUT / "block_disjoint.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["grouping", "method", "calibration", "MAE_mean"]
                   + [f"MAE_seed{s}" for s in SEEDS] + ["val_images_left"])
        w.writerows(rows)
    print(f"\n  -> {OUT / 'block_disjoint.csv'}")


if __name__ == "__main__":
    main()
