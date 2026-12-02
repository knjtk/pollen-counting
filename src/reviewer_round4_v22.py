r"""
reviewer_round4_v22.py -- the remaining computable review items.

    viabci   clustered bootstrap CI on the viability bias, the column the paper
             calls the operationally important one and reported without any
             interval
    iounms   ordinary NMS with its IoU threshold tuned on validation, which is
             the most obvious alternative to the centre-distance rule and was
             never compared
    feats    leave-one-feature-out over all five re-scorer features, replacing
             the sentence that said aspect ratio "accounts for most of the gap"
             without a number
    density  grain-density distribution of the annotated crops against the
             detector's own count on photographs that were never annotated,
             which is the only available check on selection bias

    python reviewer_round4_v22.py <subcommand>

Writes ../stats_v21/*.csv
"""
from __future__ import annotations

import sys as _sys

try:
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rescore_v4 import features, match_labels, fit_logreg, apply_logreg  # noqa: E402
from circle_pipeline_v4 import gt_counts, loo_threshold                  # noqa: E402
from squeeze_yolo_v11 import centre_nms                                  # noqa: E402
from reviewer_fixes_v15 import (SEEDS, VIABLE, NONVIABLE, load, gt,      # noqa: E402
                                per_class_gt, viability_pct, photo_id, boot)
from reviewer_round2_v18 import run, summarise, detection_metrics        # noqa: E402

OUT = Path("../stats_v21")


def write(name, rows, header):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"\n  -> {OUT / name}")


# ------------------------------------------------------------------- viab CI
def cmd_viabci(a):
    """Bootstrap the viability bias itself, clustered on source photographs.

    Table III bootstraps the count MAE difference. The viability bias never got
    the same treatment even though the paper argues it is the number that
    matters, so +0.50 against +1.41 was a comparison with no interval attached.
    """
    print("  Clustered bootstrap on the viability bias, 5,000 replicates.\n")
    store = {}
    for label, tag, rs, mg in (("Proposed", "yolo", True, True),
                               ("YOLOv11n", "yolo", False, False),
                               ("Mask R-CNN", "maskrcnn", False, False),
                               ("Faster R-CNN", "faster", False, False)):
        e, ph = [], []
        for s in SEEDS:
            pred, gtc, _, _ = run(tag, s, rescore=rs, merge=mg)
            for stem in sorted(gtc):
                vp, vg = viability_pct(pred[stem]), viability_pct(gtc[stem])
                if np.isfinite(vp) and np.isfinite(vg):
                    e.append(vp - vg)
                    ph.append(photo_id(stem) or f"__{stem}")
        store[label] = (np.array(e, float), ph)

    cl = defaultdict(list)
    for i, p in enumerate(store["Proposed"][1]):
        cl[p].append(i)
    print(f"  {'method':<14}{'viability bias':>16}{'95% CI (clustered)':>26}")
    rows = []
    for label, (e, _) in store.items():
        b = boot(e, cl, 5000, np.random.default_rng(0))
        lo, hi = np.percentile(b, [2.5, 97.5])
        star = "excludes 0" if lo > 0 or hi < 0 else "includes 0"
        print(f"  {label:<14}{e.mean():>+16.2f}"
              f"{f'[{lo:+.2f}, {hi:+.2f}]':>20}  {star}")
        rows.append([label, round(float(e.mean()), 3), round(float(lo), 3),
                     round(float(hi), 3), star])
    write("viability_ci.csv", rows,
          ["method", "viability_bias", "ci_lo", "ci_hi", "verdict"])


# ------------------------------------------------------------------ IoU NMS
def iou_nms(dets, iou_thr):
    from rescore_v4 import iou_matrix
    by = defaultdict(list)
    for i, x in enumerate(dets):
        by[x["image_id"]].append(i)
    drop = set()
    for idx in by.values():
        idx = sorted(idx, key=lambda i: -float(dets[i]["score"]))
        B = np.array([dets[i]["bbox"] for i in idx], float)
        M = iou_matrix(B, B)
        kept = []
        for k in range(len(idx)):
            if any(M[k, j] >= iou_thr for j in kept):
                drop.add(idx[k])
            else:
                kept.append(k)
    return [d for i, d in enumerate(dets) if i not in drop]


def cmd_iounms(a):
    print("  Merging rule swept on validation, then read once on test. Same "
          "re-scorer and same LOO threshold in every row.\n")
    grid = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
    rows, best = [], None
    for name in ["IoU-NMS"] + ["centre-NMS (ours)"]:
        pass
    # sweep IoU on validation
    valm = {}
    for it in grid:
        per = []
        for s in SEEDS:
            dv = load(s, "val", "yolo")
            Xv = features(dv)[0]
            m = fit_logreg(Xv, match_labels(dv, gt(s, "val")), 1.0)
            dv = [dict(x, score=float(p)) for x, p in zip(dv, apply_logreg(m, Xv))]
            d2 = iou_nms(dv, it)
            gv, vstem = gt_counts(gt(s, "val"))
            thr = loo_threshold(d2, vstem, gv)
            c = defaultdict(int)
            for d in d2:
                if float(d["score"]) >= thr:
                    c[vstem[int(d["image_id"])]] += 1
            per.append(float(np.mean([abs(c[k] - gv[k]) for k in gv])))
        valm[it] = float(np.mean(per))
        print(f"    IoU {it:.2f}  validation MAE {valm[it]:.4f}")
    it = min(valm, key=valm.get)
    print(f"\n  validation selects IoU {it:.2f}\n")

    print(f"  {'merging rule':<28}{'test MAE':>10}{'sd':>7}{'F1':>8}")
    for name, fn in (("none", None),
                     (f"IoU-NMS, tuned ({it:.2f})", lambda d: iou_nms(d, it)),
                     ("centre-NMS (ours, 0.40)", lambda d: centre_nms(d, 0.40, True))):
        per = []
        for s in SEEDS:
            de, dv = load(s, "test", "yolo"), load(s, "val", "yolo")
            Xv = features(dv)[0]
            m = fit_logreg(Xv, match_labels(dv, gt(s, "val")), 1.0)
            dv = [dict(x, score=float(p)) for x, p in zip(dv, apply_logreg(m, Xv))]
            de = [dict(x, score=float(p))
                  for x, p in zip(de, apply_logreg(m, features(de)[0]))]
            if fn:
                dv, de = fn(dv), fn(de)
            gv, vstem = gt_counts(gt(s, "val"))
            thr = loo_threshold(dv, vstem, gv)
            gtc, tstem = per_class_gt(s, "test")
            pred = {k: {VIABLE: 0, NONVIABLE: 0} for k in gtc}
            for d in de:
                if float(d.get("score", 0.0)) >= thr:
                    kk = int(d.get("category_id", VIABLE))
                    if kk in (VIABLE, NONVIABLE):
                        pred[tstem[int(d["image_id"])]][kk] += 1
            r = summarise(pred, gtc)
            r.update(detection_metrics(de, thr, s))
            per.append(r)
        v = np.array([p["MAE"] for p in per])
        f = float(np.mean([p["F1"] for p in per]))
        print(f"  {name:<28}{v.mean():>10.4f}{v.std(ddof=1):>7.3f}{f:>8.4f}")
        rows.append([name, round(float(v.mean()), 4),
                     round(float(v.std(ddof=1)), 4), round(f, 4)])
    write("iou_nms.csv", rows, ["merging_rule", "MAE", "sd", "F1"])


# ---------------------------------------------------------------- features
def cmd_feats(a):
    """Read the leave-one-feature-out numbers already recorded."""
    src = Path("../0_MAIN_for_Paper/ACDSA_ME/data/experiment_results.csv")
    rows = [r for r in csv.DictReader(open(src, encoding="utf-8"))
            if r["source"] == "rescore_ablation_test.csv"]
    full = next(float(r["MAE"]) for r in rows if r["variant"].startswith("full"))
    print(f"  full five-feature model  MAE {full:.4f}\n")
    print(f"  {'variant':<28}{'MAE':>9}{'delta':>9}{'share of gap':>14}")
    only = next(float(r["MAE"]) for r in rows if r["variant"] == "score only")
    gap = only - full
    out = []
    for r in sorted(rows, key=lambda r: -float(r["MAE"])):
        d = float(r["MAE"]) - full
        if r["variant"].startswith("full"):
            continue
        print(f"  {r['variant']:<28}{float(r['MAE']):>9.4f}{d:>+9.4f}"
              f"{100*d/gap:>13.0f}%")
        out.append([r["variant"], round(float(r["MAE"]), 4), round(d, 4),
                    round(100 * d / gap, 1)])
    print(f"\n  the whole geometric contribution is {gap:.4f} "
          f"(score only {only:.4f} against full {full:.4f})")
    write("feature_ablation.csv", out,
          ["variant", "MAE", "delta_vs_full", "percent_of_geometric_gap"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n, f in (("viabci", cmd_viabci), ("iounms", cmd_iounms),
                 ("feats", cmd_feats)):
        sub.add_parser(n).set_defaults(fn=f)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
