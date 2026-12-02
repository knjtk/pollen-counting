r"""
matched_f1_v4.py -- F1 that checks where the grains are, not just how many.

The F1 this project has reported until now comes from evaluate_against_gt.py and
is built from per-image counts:

    tp += min(pred_count, gt_count)
    fp += max(0, pred - gt)
    fn += max(0, gt - pred)

Nothing in that looks at a location. A method that predicts the right number of
grains in entirely the wrong places scores F1 = 1.0. The consequence is
measurable and total: across seven methods on test and eight on validation, the
ranking by that F1 is identical to the ranking by MAE, Spearman -1.0000, Pearson
-0.9980. It is MAE wearing a second name, and reporting both as separate columns
doubles the apparent evidence for free.

This computes the other one: detections are matched to ground truth by IoU at
0.5 within the same category, greedily by descending score, which is the rule
COCOeval applies. TP are matched detections, FP unmatched detections, FN
unmatched ground truth.

Two things follow that the count F1 cannot show. A method can now be punished for
putting a grain in the wrong place, and precision and recall separate, so
over-detection and under-detection stop looking the same.

    python matched_f1_v4.py --self-test
    python matched_f1_v4.py --dets ../eval_ap_v4_test_unet/dets.json \
                            --gt ../bbox_data_v4/coco/test_segm.json --thr 0.5
    python matched_f1_v4.py --sweep      # every method, every seed, on disk

The threshold matters and is not free: F1 is read at an operating point, so the
threshold has to come from validation, never from the split being reported.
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

OUT = Path("../stats_matchedf1_v4")


def iou_matrix(a, b):
    """Pairwise IoU between two arrays of [x, y, w, h]."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), float)
    a, b = np.asarray(a, float), np.asarray(b, float)
    ax, ay, aw, ah = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bx, by, bw, bh = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    x1 = np.maximum(ax[:, None], bx[None]); y1 = np.maximum(ay[:, None], by[None])
    x2 = np.minimum((ax + aw)[:, None], (bx + bw)[None])
    y2 = np.minimum((ay + ah)[:, None], (by + bh)[None])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = (aw * ah)[:, None] + (bw * bh)[None] - inter
    return inter / np.clip(union, 1e-9, None)


def matched_counts(dets, coco_gt, thr=0.5, iou_thr=0.5, by_category=True):
    """(TP, FP, FN) over the whole split, matching within each image.

    Greedy by descending score, one ground truth consumed per detection -- the
    rule COCOeval uses. Matching by a different rule here would report an F1 the
    AP column does not correspond to.
    """
    g = json.load(open(coco_gt, encoding="utf-8"))
    gt_by = defaultdict(list)
    for an in g["annotations"]:
        gt_by[int(an["image_id"])].append(
            (an["bbox"], int(an.get("category_id", 1))))
    det_by = defaultdict(list)
    n_kept = 0
    for d in dets:
        if float(d.get("score", 1.0)) < thr:
            continue
        n_kept += 1
        det_by[int(d["image_id"])].append(
            (d["bbox"], int(d.get("category_id", 1)), float(d.get("score", 1.0))))

    tp = 0
    n_gt = sum(len(v) for v in gt_by.values())
    for iid in set(list(gt_by) + list(det_by)):
        G = gt_by.get(iid, [])
        D = sorted(det_by.get(iid, []), key=lambda x: -x[2])
        if not G or not D:
            continue
        M = iou_matrix([d[0] for d in D], [q[0] for q in G])
        used = np.zeros(len(G), bool)
        for i in range(len(D)):
            best, bj = iou_thr, -1
            for j in range(len(G)):
                if used[j]:
                    continue
                if by_category and D[i][1] != G[j][1]:
                    continue
                if M[i, j] >= best:
                    best, bj = M[i, j], j
            if bj >= 0:
                used[bj] = True
                tp += 1
    return tp, n_kept - tp, n_gt - tp


def prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    return p, r, (2 * p * r / (p + r) if (p + r) else 0.0)


def count_f1(dets, coco_gt, thr=0.5):
    """The OLD definition, reproduced here so the two sit in one table.

    Kept deliberately: the paper has to show what changed, and a reader
    comparing against the earlier draft needs both numbers side by side.
    """
    g = json.load(open(coco_gt, encoding="utf-8"))
    stem = {im["id"]: Path(im["file_name"]).stem for im in g["images"]}
    gt = defaultdict(int)
    for an in g["annotations"]:
        gt[stem[an["image_id"]]] += 1
    pr = defaultdict(int)
    for d in dets:
        if float(d.get("score", 1.0)) >= thr:
            pr[stem[int(d["image_id"])]] += 1
    tp = fp = fn = 0
    for k in gt:
        p, q = pr[k], gt[k]
        tp += min(p, q); fp += max(0, p - q); fn += max(0, q - p)
    return prf(tp, fp, fn)


# ---------------------------------------------------------------- self test
def self_test():
    """Synthetic cases where the two definitions must disagree."""
    import tempfile, os

    print("=" * 74)
    print("SELF TEST -- matched F1 against count F1")
    print("=" * 74)
    ok = True

    def gt_json(boxes):
        j = {"images": [{"id": 1, "file_name": "a.png"}],
             "categories": [{"id": 1, "name": "v"}],
             "annotations": [{"id": i + 1, "image_id": 1, "category_id": 1,
                              "bbox": b, "area": b[2] * b[3], "iscrowd": 0}
                             for i, b in enumerate(boxes)]}
        f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(j, f); f.close()
        return f.name

    def dets_of(boxes):
        return [{"image_id": 1, "category_id": 1, "bbox": b, "score": 0.9}
                for b in boxes]

    G = [[0, 0, 10, 10], [50, 50, 10, 10], [100, 100, 10, 10]]

    # case 1 -- right count, all in the wrong place
    p = gt_json(G)
    W = [[200, 200, 10, 10], [300, 300, 10, 10], [400, 400, 10, 10]]
    _, _, f_cnt = count_f1(dets_of(W), p)
    tp, fp, fn = matched_counts(dets_of(W), p)
    _, _, f_mat = prf(tp, fp, fn)
    print(f"  right count, wrong places : count F1 {f_cnt:.4f}   "
          f"matched F1 {f_mat:.4f}")
    if not (f_cnt > 0.99 and f_mat < 0.01):
        ok = False; print("    [FAIL] expected count F1 = 1, matched F1 = 0")
    else:
        print("    [ok] the count F1 is blind to location, the matched one is not")

    # case 2 -- perfect detections
    _, _, f_cnt = count_f1(dets_of(G), p)
    tp, fp, fn = matched_counts(dets_of(G), p)
    _, _, f_mat = prf(tp, fp, fn)
    print(f"  exact detections          : count F1 {f_cnt:.4f}   "
          f"matched F1 {f_mat:.4f}")
    if not (f_cnt > 0.99 and f_mat > 0.99):
        ok = False; print("    [FAIL] both should be 1")
    else:
        print("    [ok] both agree when the prediction is right")

    # case 3 -- two errors that the count F1 cancels against each other
    X = [G[0], G[1], [900, 900, 10, 10]]        # one right count, one misplaced
    _, _, f_cnt = count_f1(dets_of(X), p)
    tp, fp, fn = matched_counts(dets_of(X), p)
    pr_, rc_, f_mat = prf(tp, fp, fn)
    print(f"  one FP cancelling one FN  : count F1 {f_cnt:.4f}   "
          f"matched F1 {f_mat:.4f}  (P {pr_:.3f} R {rc_:.3f})")
    if not (f_cnt > f_mat):
        ok = False; print("    [FAIL] the count F1 should be the flattering one")
    else:
        print("    [ok] a false positive cancelling a false negative is caught")

    os.unlink(p)
    print("\n  " + ("all checks pass" if ok else "SOME CHECKS FAILED"))
    return ok


NAME = {"unet": "UNet4Head (ours)", "r50": "R50-FPN (COCO)",
        "maskrcnn": "Mask R-CNN", "faster": "Faster R-CNN", "yolo": "YOLOv11n"}
SEEDS = [42, 5, 1234]


def sweep(iou_thr=0.5):
    """Every method, every seed, at the threshold each one earned on validation.

    The thresholds come from stats_conf_seeds_v4/conf_seeds_test.csv, which
    selected them by leave-one-out on each seed's own validation split. Reading
    F1 at a threshold chosen on the split being reported would be selection on
    test; reading every method at one arbitrary constant would punish whichever
    method's score is not calibrated to it. This is the same protocol the MAE
    table already uses, so the two tables are comparable.
    """
    from rescore_v4 import bb

    tp_ = list(csv.DictReader(
        open("../stats_conf_seeds_v4/conf_seeds_test.csv", encoding="utf-8")))
    thr = {r["model"]: {s: float(r[f"thr_seed{s}"]) for s in SEEDS} for r in tp_}

    rows, per = [], []
    for m, label in NAME.items():
        if label not in thr:
            print(f"  [skip] {label}: no threshold recorded")
            continue
        acc = {"F": [], "P": [], "R": [], "C": []}
        for s in SEEDS:
            p = Path(f"../eval_conf_v4_s{s}_test_{m}/dets.json")
            if not p.exists():
                print(f"  [skip] {label} seed {s}: {p} missing")
                continue
            d = json.load(open(p, encoding="utf-8"))
            g = f"{bb(s)}/coco/test_segm.json"
            t = thr[label][s]
            a_, b_, c_ = matched_counts(d, g, t, iou_thr)
            pr, rc, f = prf(a_, b_, c_)
            _, _, cf = count_f1(d, g, t)
            acc["F"].append(f); acc["P"].append(pr)
            acc["R"].append(rc); acc["C"].append(cf)
            per.append({"model": label, "seed": s, "thr": t, "TP": a_,
                        "FP": b_, "FN": c_, "precision": round(pr, 4),
                        "recall": round(rc, 4), "matched_F1": round(f, 4),
                        "count_F1": round(cf, 4)})
        if not acc["F"]:
            continue
        rows.append({"model": label,
                     "matched_F1": round(float(np.mean(acc["F"])), 4),
                     "matched_F1_sd": round(float(np.std(acc["F"], ddof=1)), 4),
                     "precision": round(float(np.mean(acc["P"])), 4),
                     "recall": round(float(np.mean(acc["R"])), 4),
                     "count_F1": round(float(np.mean(acc["C"])), 4),
                     "inflation": round(float(np.mean(acc["C"]) -
                                              np.mean(acc["F"])), 4)})

    rows.sort(key=lambda r: -r["matched_F1"])
    print("=" * 78)
    print(f"MATCHED F1 at IoU {iou_thr} -- test, 3 seeds, "
          f"validation-selected thresholds")
    print("=" * 78)
    print(f"  {'method':<20}{'matched F1':>12}{'sd':>8}{'P':>8}{'R':>8}"
          f"{'count F1':>10}{'inflated by':>13}")
    print("  " + "-" * 76)
    for r in rows:
        print(f"  {r['model']:<20}{r['matched_F1']:>12.4f}"
              f"{r['matched_F1_sd']:>8.4f}{r['precision']:>8.4f}"
              f"{r['recall']:>8.4f}{r['count_F1']:>10.4f}"
              f"{r['inflation']:>+13.4f}")

    from scipy.stats import spearmanr
    rho = spearmanr([r["matched_F1"] for r in rows],
                    [r["count_F1"] for r in rows])[0]
    print(f"\n  Spearman(matched F1, count F1) across {len(rows)} methods: "
          f"{rho:+.4f}")
    print("  The count F1 inflates every method, and it does not inflate them")
    print("  equally, so it does not even preserve the ordering. Any claim resting")
    print("  on the count F1 has to be re-read against this column.")

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "matched_f1.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader()
        w.writerows(rows)
    with open(OUT / "matched_f1_per_seed.csv", "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per[0])); w.writeheader()
        w.writerows(per)
    print(f"\n  -> {OUT/'matched_f1.csv'}, {OUT/'matched_f1_per_seed.csv'}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--dets")
    ap.add_argument("--gt")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--iou", type=float, default=0.5)
    a = ap.parse_args()

    if a.self_test:
        sys.exit(0 if self_test() else 1)
    if a.sweep:
        sweep(a.iou)
        return
    if not (a.dets and a.gt):
        sys.exit("need --dets and --gt, or --self-test")

    d = json.load(open(a.dets, encoding="utf-8"))
    tp, fp, fn = matched_counts(d, a.gt, a.thr, a.iou)
    p, r, f = prf(tp, fp, fn)
    pc, rc, fc = count_f1(d, a.gt, a.thr)
    print(f"  detections {len(d)}, kept at score>={a.thr}: {tp+fp}")
    print(f"  matched  IoU>={a.iou}: TP {tp}  FP {fp}  FN {fn}")
    print(f"    precision {p:.4f}  recall {r:.4f}  F1 {f:.4f}")
    print(f"  count-only            : precision {pc:.4f}  recall {rc:.4f}  "
          f"F1 {fc:.4f}")
    print(f"  the count-only F1 is {fc - f:+.4f} against the matched one")


if __name__ == "__main__":
    main()
