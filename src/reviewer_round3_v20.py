r"""
reviewer_round3_v20.py -- the remaining reviewer items that can still be
answered from predictions already on disk.

    slides      the slide a crop came from, inferred from EXIF gaps, and the
                viability error after pooling a slide the way the laboratory
                does. This is the unit the assay actually reports, and the
                paper only ever reported per crop.
    softnms     Soft-NMS as a baseline for the merging stage, which is the
                closest published alternative and was cited but never compared
    classes     per-class precision and recall, and the confusion between
                viable and non-viable, which drives the viability error
    magnif      whether results differ by acquisition day or by magnification

WHY 60 SECONDS. The protocol photographs five of the nine ruled sub-grids per
slide, so photographs of one slide are seconds apart while changing the slide
takes minutes. Sorting each day by capture time and cutting at gaps longer than
60 s gives 101 groups over 503 crops -- 5.0 crops per group, which is the
protocol's number and was not put in by hand. A 20-minute cut, used in an
earlier pass, gave 13 groups of 39 and was measuring sessions, not slides.

    python reviewer_round3_v20.py <subcommand>

Writes ../stats_v20/*.csv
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
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from matched_f1_v4 import matched_counts, prf                    # noqa: E402
from squeeze_yolo_v11 import centre_nms                          # noqa: E402
from reviewer_fixes_v15 import (SEEDS, VIABLE, NONVIABLE, bb,     # noqa: E402
                                gt, per_class_gt, viability_pct)
from reviewer_round2_v18 import run, summarise, detection_metrics  # noqa: E402

OUT = Path("../stats_v20")
GROUPS = Path("../stats_v18/slide_groups.csv")
GAP_S = 60.0


def slides():
    """{stem: slide_id} at a 60-second cut, from the timestamps already read."""
    rows = list(csv.DictReader(open(GROUPS, encoding="utf-8")))
    by = defaultdict(list)
    for r in rows:
        t = datetime.fromisoformat(r["taken"])
        by[t.date()].append((t, r["stem"]))
    out, n = {}, 0
    for d in sorted(by):
        prev = None
        for t, stem in sorted(by[d]):
            if prev is not None and (t - prev).total_seconds() > GAP_S:
                n += 1
            out[stem] = f"SL{n:03d}"
            prev = t
        n += 1
    return out


# ------------------------------------------------------------------ 17 slides
def cmd_slides(a):
    sl = slides()
    print(f"  {len(set(sl.values()))} slides over {len(sl)} crops, "
          f"{len(sl)/len(set(sl.values())):.1f} crops each\n")

    rows = []
    print(f"  {'method':<16}{'per crop':>19}{'per slide':>19}")
    print(f"  {'':<16}{'viab MAE':>10}{'bias':>9}{'viab MAE':>10}{'bias':>9}"
          f"{'slides':>8}")
    for label, tag, rs, mg in (("Proposed", "yolo", True, True),
                               ("YOLOv11n", "yolo", False, False),
                               ("Mask R-CNN", "maskrcnn", False, False),
                               ("Faster R-CNN", "faster", False, False)):
        crop_e, slide_e, nsl = [], [], []
        for s in SEEDS:
            pred, gtc, _, _ = run(tag, s, rescore=rs, merge=mg)
            for stem in gtc:
                vp, vg = viability_pct(pred[stem]), viability_pct(gtc[stem])
                if np.isfinite(vp) and np.isfinite(vg):
                    crop_e.append(vp - vg)
            # pool the test crops that share a slide
            pool = defaultdict(lambda: [dict(), dict()])
            for stem in gtc:
                k = sl.get(stem)
                if k is None:
                    continue
                p, g = pool[k]
                for c in (VIABLE, NONVIABLE):
                    p[c] = p.get(c, 0) + pred[stem][c]
                    g[c] = g.get(c, 0) + gtc[stem][c]
            m = 0
            for k, (p, g) in pool.items():
                vp, vg = viability_pct(p), viability_pct(g)
                if np.isfinite(vp) and np.isfinite(vg):
                    slide_e.append(vp - vg)
                    m += 1
            nsl.append(m)
        ce, se = np.array(crop_e), np.array(slide_e)
        print(f"  {label:<16}{np.abs(ce).mean():>10.2f}{ce.mean():>+9.2f}"
              f"{np.abs(se).mean():>10.2f}{se.mean():>+9.2f}"
              f"{int(np.mean(nsl)):>8}")
        rows.append([label, round(float(np.abs(ce).mean()), 3),
                     round(float(ce.mean()), 3),
                     round(float(np.abs(se).mean()), 3),
                     round(float(se.mean()), 3), int(np.mean(nsl))])
    print("\n  pooling is what the laboratory reports; the per-crop column is "
          "what the paper reported")
    write("slide_viability.csv", rows,
          ["method", "crop_viab_MAE", "crop_viab_bias",
           "slide_viab_MAE", "slide_viab_bias", "slides_per_split"])

    # leakage, now at slide level rather than session level
    P = {}
    for s in SEEDS:
        P[s] = {}
        for sp, f in (("train", "train.json"), ("val", "val.json"),
                      ("test", "test_segm.json")):
            g = json.load(open(f"{bb(s)}/coco/{f}", encoding="utf-8"))
            for im in g["images"]:
                P[s][Path(im["file_name"]).stem] = sp
    print(f"\n  slide-level leakage at a {int(GAP_S)}-second cut")
    lk = []
    for s in SEEDS:
        where = defaultdict(set)
        for stem, k in sl.items():
            if stem in P[s]:
                where[k].add(P[s][stem])
        span = sum(1 for v in where.values() if len(v) > 1)
        tt = sum(1 for v in where.values() if {"train", "test"} <= v)
        print(f"    seed {s:>5}: {span} of {len(where)} slides span >1 "
              f"partition, {tt} span train AND test")
        lk.append([s, len(where), span, tt])
    write("slide_leakage_60s.csv", lk,
          ["seed", "slides", "spanning", "spanning_train_and_test"])


# ----------------------------------------------------------------- 13 softnms
def soft_nms(dets, sigma=0.5, thr=1e-3, d_frac=0.40):
    """Gaussian Soft-NMS on centre distance, so it is the same neighbourhood
    rule as our merging and only the decision differs: Soft-NMS decays the
    score of a neighbour, ours drops it."""
    by = defaultdict(list)
    for i, x in enumerate(dets):
        by[x["image_id"]].append(i)
    out = [dict(x) for x in dets]
    for idx in by.values():
        c = np.array([[out[i]["bbox"][0] + out[i]["bbox"][2] / 2,
                       out[i]["bbox"][1] + out[i]["bbox"][3] / 2] for i in idx])
        side = np.sqrt(np.array([out[i]["bbox"][2] * out[i]["bbox"][3]
                                 for i in idx]))
        cut = d_frac * float(np.median(side)) if len(side) else 1.0
        order = sorted(range(len(idx)), key=lambda k: -float(out[idx[k]]["score"]))
        alive = list(order)
        for k in order:
            if float(out[idx[k]]["score"]) < thr:
                continue
            for j in alive:
                if j == k:
                    continue
                d = float(np.hypot(*(c[k] - c[j])))
                if d < cut:
                    f = float(np.exp(-(1.0 - d / cut) ** 2 / sigma))
                    out[idx[j]]["score"] = float(out[idx[j]]["score"]) * f
    return [x for x in out if float(x["score"]) >= thr]


def cmd_softnms(a):
    from rescore_v4 import features, match_labels, fit_logreg, apply_logreg
    from circle_pipeline_v4 import gt_counts, loo_threshold
    from reviewer_fixes_v15 import load
    print("  Merging rule, everything else held fixed: same re-scorer, same "
          "neighbourhood radius, same LOO threshold.\n")
    print(f"  {'merging rule':<26}{'MAE':>8}{'sd':>7}{'F1':>8}")
    rows = []
    for name, fn in (("none", None),
                     ("Soft-NMS (Gaussian)", lambda d: soft_nms(d)),
                     ("centre-NMS (ours)", lambda d: centre_nms(d, 0.40, True))):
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
            gtc, stem = per_class_gt(s, "test")
            pred = {k: {VIABLE: 0, NONVIABLE: 0} for k in gtc}
            for d in de:
                if float(d.get("score", 0.0)) >= thr:
                    kk = int(d.get("category_id", VIABLE))
                    if kk in (VIABLE, NONVIABLE):
                        pred[stem[int(d["image_id"])]][kk] += 1
            r = summarise(pred, gtc)
            r.update(detection_metrics(de, thr, s))
            per.append(r)
        v = np.array([p["MAE"] for p in per])
        f = float(np.mean([p["F1"] for p in per]))
        print(f"  {name:<26}{v.mean():>8.4f}{v.std(ddof=1):>7.3f}{f:>8.4f}")
        rows.append([name, round(float(v.mean()), 4),
                     round(float(v.std(ddof=1)), 4), round(f, 4)])
    write("softnms.csv", rows, ["merging_rule", "MAE", "sd", "F1"])


# ---------------------------------------------------------------- 18 classes
def per_class_prf(dets, coco_gt, thr, c, iou_thr=0.5):
    """(P, R, F1) for one class.

    matched_counts cannot be reused by handing it a class-filtered detection
    list, because it takes FN as (all annotations - TP) and the annotations it
    counts include the other class. Feeding it viable detections against the
    full ground truth charged it a false negative for every non-viable grain in
    the corpus, which reported a non-viable recall of 0.16 against an overall
    recall of 0.93 -- a contradiction, and the reason this function exists.
    Both sides are filtered to the class here.
    """
    from rescore_v4 import iou_matrix
    g = json.load(open(coco_gt, encoding="utf-8"))
    G = defaultdict(list)
    for an in g["annotations"]:
        if an.get("iscrowd", 0) == 0 and int(an.get("category_id", 1)) == c:
            G[int(an["image_id"])].append(an["bbox"])
    D = defaultdict(list)
    kept = 0
    for d in dets:
        if float(d.get("score", 1.0)) >= thr and int(d.get("category_id", 1)) == c:
            kept += 1
            D[int(d["image_id"])].append((d["bbox"], float(d.get("score", 1.0))))
    tp = 0
    n_gt = sum(len(v) for v in G.values())
    for iid in set(list(G) + list(D)):
        gg, dd = G.get(iid, []), sorted(D.get(iid, []), key=lambda x: -x[1])
        if not gg or not dd:
            continue
        M = iou_matrix(np.array([x[0] for x in dd], float), np.array(gg, float))
        used = np.zeros(len(gg), bool)
        for i in range(len(dd)):
            best, bj = iou_thr, -1
            for j in range(len(gg)):
                if not used[j] and M[i, j] >= best:
                    best, bj = M[i, j], j
            if bj >= 0:
                used[bj] = True
                tp += 1
    return prf(tp, kept - tp, n_gt - tp)


def cmd_classes(a):
    print("  Per-class detection quality at each method's operating point.\n")
    print(f"  {'method':<16}{'class':<12}{'P':>8}{'R':>8}{'F1':>8}")
    rows = []
    for label, tag, rs, mg in (("Proposed", "yolo", True, True),
                               ("YOLOv11n", "yolo", False, False),
                               ("Mask R-CNN", "maskrcnn", False, False),
                               ("Faster R-CNN", "faster", False, False)):
        acc = {VIABLE: [], NONVIABLE: []}
        for s in SEEDS:
            _, _, de, thr = run(tag, s, rescore=rs, merge=mg)
            for c, nm in ((VIABLE, "viable"), (NONVIABLE, "non-viable")):
                acc[c].append(per_class_prf(de, gt(s, "test"), thr, c))
        for c, nm in ((VIABLE, "viable"), (NONVIABLE, "non-viable")):
            p, r, f1 = np.array(acc[c]).mean(0)
            print(f"  {label:<16}{nm:<12}{p:>8.4f}{r:>8.4f}{f1:>8.4f}")
            rows.append([label, nm, round(float(p), 4), round(float(r), 4),
                         round(float(f1), 4)])
    write("per_class.csv", rows, ["method", "class", "precision", "recall", "F1"])


# ----------------------------------------------------------------- 19 magnif
def cmd_magnif(a):
    print("  Does the result depend on the acquisition day?\n")
    rows = list(csv.DictReader(open(GROUPS, encoding="utf-8")))
    day = {r["stem"]: datetime.fromisoformat(r["taken"]).date() for r in rows}
    err, rad = defaultdict(list), defaultdict(list)
    for s in SEEDS:
        pred, gtc, _, _ = run("yolo", s)
        g = json.load(open(gt(s, "test"), encoding="utf-8"))
        stem = {im["id"]: Path(im["file_name"]).stem for im in g["images"]}
        r_ = defaultdict(list)
        for an in g["annotations"]:
            if an.get("iscrowd", 0) == 0:
                r_[stem[an["image_id"]]].append(max(an["bbox"][2], an["bbox"][3]) / 2)
        for st in gtc:
            d = day.get(st)
            if d is None:
                continue
            err[d].append(abs((pred[st][VIABLE] + pred[st][NONVIABLE]) -
                              (gtc[st][VIABLE] + gtc[st][NONVIABLE])))
            if r_[st]:
                rad[d].append(float(np.median(r_[st])))
    print(f"  {'day':<14}{'test crops':>11}{'MAE':>8}{'median grain r (px)':>22}")
    out = []
    for d in sorted(err):
        print(f"  {str(d):<14}{len(err[d]):>11}{np.mean(err[d]):>8.3f}"
              f"{np.median(rad[d]):>22.1f}")
        out.append([str(d), len(err[d]), round(float(np.mean(err[d])), 3),
                    round(float(np.median(rad[d])), 2)])
    r = np.concatenate([np.array(v) for v in rad.values()])
    print(f"\n  grain radius over all days: median {np.median(r):.1f} px, "
          f"5th-95th {np.percentile(r,5):.1f}-{np.percentile(r,95):.1f}")
    print("  rectification maps every crop to the same 1 mm square, so the "
          "magnification the photograph was taken at is normalised away and "
          "cannot be recovered from the crop.")
    write("by_day.csv", out, ["day", "test_crops", "MAE", "median_grain_radius_px"])


def write(name, rows, header):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"\n  -> {OUT / name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n, f in (("slides", cmd_slides), ("softnms", cmd_softnms),
                 ("classes", cmd_classes), ("magnif", cmd_magnif)):
        sub.add_parser(n).set_defaults(fn=f)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
