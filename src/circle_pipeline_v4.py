r"""
circle_pipeline_v4.py -- circle_ws through the whole published pipeline.

circle_ws already beats the published model at the raw stage, AP50 0.7892 against
0.7669, before the rescorer, the AP operating point or the appended tail have
touched it. Those three were worth +0.0721 on the old checkpoints. Whether they
stack on a better detection set is the question this answers, and it needs no
GPU: every stage is a re-scoring or a re-ranking of detections already on disk.

Three columns come out, all on test over three seeds:

    MAE          count above a threshold selected by leave-one-out on that
                 seed's own validation split
    F1@IoU0.5    IoU-matched, not the count-agreement F1 that is rank-identical
                 to MAE (RESULTS_V4_MATCHED_F1.md)
    AP50         the full ranked list, base detections mapped into [0.5, 1.0]
                 with the tail appended strictly below

The tail is banded below the counting threshold by construction and the script
verifies that the count above the band is unchanged, so the AP gain cannot be
laundered into the MAE column.

    python circle_pipeline_v4.py
    python circle_pipeline_v4.py --arm circle_circ

Fitted on validation, scored on test, and the two splits are checked to share no
image.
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
from matched_f1_v4 import matched_counts, prf  # noqa: E402
from rescore_v4 import (bb, ap_of, features, match_labels, fit_logreg,  # noqa: E402
                        apply_logreg, assert_disjoint)
from decode_tail_v4 import (build_tail, tail_feats, label_tail,  # noqa: E402
                            one_ranked_list, fit_logreg as tail_fit)

from grain_support_v9 import gate as shape_gate  # noqa: E402

EV = "../eval_circle_v4"

# v9 shape gate. Applied AFTER the rescorer has scored, never before: features()
# normalises each box by the median box area of its own image, and the raw
# watershed pool is mostly pixel dust, so gating first moves that median and
# feeds the rescorer a distribution it was not fitted on. Measured: gating at
# the decode costs +0.111 test MAE, gating after scoring gains -0.027.
# See RESULTS_V9_SHAPE_GATE.md.
GATE = True
OUT = Path("../stats_circle_pipe_v4")
SEEDS = [42, 5, 1234]
MAE_2SD, AP50_2SD = 0.684, 0.0442


RADIUS_FEATS = ["occ_pred", "r_pred_cv", "r_vis_ratio", "r_pred"]


def features_plus(dets, use_radius):
    """The shared feature matrix, optionally widened by the radius-derived ones.

    Kept as a switch rather than always-on so the two arms differ in exactly one
    thing. Reporting the widened rescorer without the identical run beside it
    would leave it unknown whether the change came from the new features or from
    refitting at all.
    """
    X, names = features(dets)
    if not use_radius:
        return X, names
    have = all(all(k in d.get("feat", {}) for k in RADIUS_FEATS) for d in dets)
    if not have:
        raise SystemExit(
            "radius features are missing from these detections. Re-run "
            "eval_circle_v4.py -- the version that records them was added "
            "after the first inference pass.")
    E = np.asarray([[float(d["feat"][k]) for k in RADIUS_FEATS] for d in dets])
    return np.hstack([X, E]), names + RADIUS_FEATS


def gt_counts(coco_gt):
    g = json.load(open(coco_gt, encoding="utf-8"))
    stem = {im["id"]: Path(im["file_name"]).stem for im in g["images"]}
    c = defaultdict(int)
    for an in g["annotations"]:
        c[stem[an["image_id"]]] += 1
    return c, stem


def loo_threshold(dets, stem, gt):
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    stems = sorted(gt)
    cache = {}
    for t in grid:
        c = defaultdict(int)
        for d in dets:
            if d["score"] >= t:
                c[stem[d["image_id"]]] += 1
        cache[float(t)] = c
    chosen = []
    for i in range(len(stems)):
        bt = bv = None
        for t in grid:
            c = cache[float(t)]
            e = np.mean([abs(c[stems[j]] - gt[stems[j]])
                         for j in range(len(stems)) if j != i])
            if bv is None or e < bv:
                bv, bt = e, float(t)
        chosen.append(bt)
    return float(np.median(chosen))


def run(arm="circle_ws", use_radius=False):
    rows = []
    for s in SEEDS:
        vgt, tgt = f"{bb(s)}/coco/val_segm.json", f"{bb(s)}/coco/test_segm.json"
        assert_disjoint(vgt, tgt)
        dv = json.load(open(f"{EV}/s{s}_val_{arm}/dets.json", encoding="utf-8"))
        dt = json.load(open(f"{EV}/s{s}_test_{arm}/dets.json", encoding="utf-8"))

        ap_raw = ap_of(dt, tgt)[1]

        # rescorer, fitted on this arm's own validation detections
        Xv, fnames = features_plus(dv, use_radius)
        m = fit_logreg(Xv, match_labels(dv, vgt), 1.0)
        Rv = [dict(x, score=float(p)) for x, p in zip(dv, apply_logreg(m, Xv))]
        Rt = [dict(x, score=float(p))
              for x, p in zip(dt, apply_logreg(m, features_plus(dt, use_radius)[0]))]
        if GATE:
            nv, nt = len(Rv), len(Rt)
            Rv, Rt = shape_gate(Rv), shape_gate(Rt)
            print(f"    gate: val {nv}->{len(Rv)}  test {nt}->{len(Rt)}")
        ap_res = ap_of(Rt, tgt)[1]

        # tail, ranker fitted on validation too
        tv = shape_gate(build_tail(dv)) if GATE else build_tail(dv)
        ranker = tail_fit(tail_feats(tv, Rv), label_tail(tv, Rv, vgt))
        tt = shape_gate(build_tail(dt)) if GATE else build_tail(dt)
        stacked = one_ranked_list(Rt, tt, apply_logreg(ranker, tail_feats(tt, Rt)))
        ap_tail = ap_of(stacked, tgt)[1]

        above = sum(1 for x in stacked if x["score"] >= 0.5)
        if above != len(Rt):
            raise SystemExit(f"tail moved the count: {above} != {len(Rt)}")

        # count and matched F1 at the leave-one-out threshold
        gv, vstem = gt_counts(vgt)
        thr = loo_threshold(Rv, vstem, gv)
        gt_, tstem = gt_counts(tgt)
        c = defaultdict(int)
        for d in Rt:
            if d["score"] >= thr:
                c[tstem[d["image_id"]]] += 1
        mae = float(np.mean([abs(c[k] - gt_[k]) for k in gt_]))
        tp, fp, fn = matched_counts(Rt, tgt, thr)
        p_, r_, f_ = prf(tp, fp, fn)

        rows.append({"arm": arm, "radius_feats": use_radius,
                     "seed": s, "thr": round(thr, 3),
                     "MAE": round(mae, 4), "precision": round(p_, 4),
                     "recall": round(r_, 4), "matched_F1": round(f_, 4),
                     "AP50_raw": round(ap_raw, 4),
                     "AP50_rescored": round(ap_res, 4),
                     "AP50_tail": round(ap_tail, 4),
                     "n_base": len(Rt), "n_tail": len(tt)})
        print(f"  seed {s}: thr {thr:.2f}  MAE {mae:.3f}  F1 {f_:.4f}  "
              f"AP50 {ap_raw:.4f} -> {ap_res:.4f} -> {ap_tail:.4f}")

    print("\n" + "=" * 78)
    print(f"{arm} THROUGH THE FULL PIPELINE -- test, 3 seeds"
          + ("  [+radius features]" if use_radius else "  [baseline features]"))
    print("=" * 78)
    mae = np.mean([r["MAE"] for r in rows])
    f1 = np.mean([r["matched_F1"] for r in rows])
    print(f"  MAE          {mae:.3f}   (sd {np.std([r['MAE'] for r in rows], ddof=1):.3f})")
    print(f"  F1@IoU0.5    {f1:.4f}")
    print(f"  AP50 raw     {np.mean([r['AP50_raw'] for r in rows]):.4f}")
    print(f"  AP50 +rescore{np.mean([r['AP50_rescored'] for r in rows]):>9.4f}")
    print(f"  AP50 +tail   {np.mean([r['AP50_tail'] for r in rows]):.4f}")

    print("\n  the published UNet4Head through the identical pipeline:")
    print("    MAE 1.627   F1 0.9067   AP50 0.7669 -> 0.8178 -> 0.8390")
    print("  baselines, untuned: YOLOv11n MAE 3.329 F1 0.8984 AP50 0.8877")
    print("                      Mask R-CNN 1.671 / 0.9069 / 0.8586")
    print("                      Faster R-CNN 1.907 / 0.8965 / 0.8285")
    print(f"\n  bars: MAE {MAE_2SD:.3f}, AP50 {AP50_2SD:.4f}")

    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"{arm}_pipeline" + ("_rad" if use_radius else "")
    with open(OUT / f"{tag}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader()
        w.writerows(rows)
    print(f"\n  -> {OUT / (tag + '.csv')}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="circle_ws")
    ap.add_argument("--both", action="store_true",
                    help="run with and without the radius features, so the "
                         "difference is attributable to them")
    ap.add_argument("--radius-feats", action="store_true")
    ap.add_argument("--no-gate", action="store_true",
                    help="run without the v9 shape gate, for the ablation row")
    a = ap.parse_args()
    global GATE
    if a.no_gate:
        GATE = False
    print(f"  v9 shape gate: {'ON' if GATE else 'OFF'}")
    if a.both:
        base = run(a.arm, False)
        rad = run(a.arm, True)
        print("\n" + "=" * 78)
        print("RADIUS FEATURES -- what they were worth")
        print("=" * 78)
        for k, lab in (("MAE", "MAE"), ("matched_F1", "F1@IoU0.5"),
                       ("AP50_tail", "AP50 +tail"), ("precision", "precision"),
                       ("recall", "recall")):
            b = np.mean([r[k] for r in base]); r_ = np.mean([r[k] for r in rad])
            d = r_ - b
            if k == "MAE":
                d = -d
            print(f"  {lab:<12}{b:>9.4f} -> {r_:>9.4f}   "
                  f"{'better' if d > 0 else 'worse ' if d < 0 else 'same  '} "
                  f"{abs(r_ - b):.4f}")
        return
    run(a.arm, a.radius_feats)


if __name__ == "__main__":
    main()
