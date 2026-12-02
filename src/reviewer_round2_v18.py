r"""
reviewer_round2_v18.py -- the experiments a reviewer asked for that can be run
from predictions already on disk, with no retraining.

Every subcommand reuses the same pipeline function so the configurations differ
in exactly one thing at a time. The stages are

    detector output at conf 0.05
      -> optional logistic re-scoring   (fitted on that split's validation)
      -> optional centre-NMS merging    (radius as a fraction of median side)
      -> counting threshold             (leave-one-out on validation)

    agnostic  the three selection stages placed on Mask R-CNN and Faster R-CNN
              output, which turns "can in principle be placed on top of a
              different detector" into a measurement
    stages    leave-one-stage-out, so re-scoring and merging can be separated
              rather than only ever added in one order
    radius    the merge radius swept over 0.30-0.50
    metrics   precision, recall and per-class figures for the main table, each
              split reported separately with a spread
    failure   the test crops where the proposed system is worst

    python reviewer_round2_v18.py <subcommand>

Writes ../stats_v18/*.csv
"""
from __future__ import annotations

import sys as _sys

try:
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from matched_f1_v4 import matched_counts, prf                    # noqa: E402
from rescore_v4 import (bb, ap_of, features, match_labels,       # noqa: E402
                        fit_logreg, apply_logreg)
from circle_pipeline_v4 import gt_counts, loo_threshold          # noqa: E402
from squeeze_yolo_v11 import centre_nms                          # noqa: E402
from reviewer_fixes_v15 import (SEEDS, CNMS, VIABLE, NONVIABLE,  # noqa: E402
                                tpl, gt, load, per_class_gt,
                                viability_pct)

OUT = Path("../stats_v18")
DETECTORS = [("YOLOv11n", "yolo"), ("Mask R-CNN", "maskrcnn"),
             ("Faster R-CNN", "faster")]


def run(tag, seed, split="test", rescore=True, merge=True, radius=CNMS):
    """One configuration of the pipeline on one detector and one split.

    The re-scorer is always fitted on the validation predictions of the same
    seed, and the threshold is always chosen by leave-one-out on validation,
    whatever the stage flags are. That keeps every configuration calibrated the
    same way, so a difference between two rows is the stage and not the
    calibration.
    """
    de, dv = load(seed, split, tag), load(seed, "val", tag)

    if rescore:
        Xv = features(dv)[0]
        m = fit_logreg(Xv, match_labels(dv, gt(seed, "val")), 1.0)
        dv = [dict(x, score=float(p)) for x, p in zip(dv, apply_logreg(m, Xv))]
        de = [dict(x, score=float(p))
              for x, p in zip(de, apply_logreg(m, features(de)[0]))]
    if merge:
        dv = centre_nms(dv, radius, True)
        de = centre_nms(de, radius, True)

    gv, vstem = gt_counts(gt(seed, "val"))
    thr = loo_threshold(dv, vstem, gv)

    gtc, stem = per_class_gt(seed, split)
    pred = {s: {VIABLE: 0, NONVIABLE: 0} for s in gtc}
    for d in de:
        if float(d.get("score", 0.0)) >= thr:
            k = int(d.get("category_id", VIABLE))
            if k in (VIABLE, NONVIABLE):
                pred[stem[int(d["image_id"])]][k] += 1
    return pred, gtc, de, thr


def summarise(pred, gtc):
    """MAE, bias and viability error over the images of one split."""
    tot, via, non, pct = [], [], [], []
    for s in gtc:
        p, g = pred[s], gtc[s]
        tot.append((p[VIABLE] + p[NONVIABLE]) - (g[VIABLE] + g[NONVIABLE]))
        via.append(p[VIABLE] - g[VIABLE])
        non.append(p[NONVIABLE] - g[NONVIABLE])
        vp, vg = viability_pct(p), viability_pct(g)
        if np.isfinite(vp) and np.isfinite(vg):
            pct.append(vp - vg)
    t = np.array(tot, float)
    return dict(MAE=float(np.mean(np.abs(t))), bias=float(np.mean(t)),
                median_AE=float(np.median(np.abs(t))),
                iqr_AE=float(np.subtract(*np.percentile(np.abs(t), [75, 25]))),
                MAE_viable=float(np.mean(np.abs(via))),
                MAE_nonviable=float(np.mean(np.abs(non))),
                viab_MAE=float(np.mean(np.abs(pct))),
                viab_bias=float(np.mean(pct)))


def detection_metrics(de, thr, seed, split="test"):
    """Precision, recall, F1 at the operating point, and AP50 of the kept list."""
    egt = gt(seed, split)
    tp, fp, fn = matched_counts(de, egt, thr)
    p, r, f1 = prf(tp, fp, fn)
    ap = ap_of([x for x in de if float(x.get("score", 0.0)) >= thr], egt)[1]
    return dict(precision=p, recall=r, F1=f1, AP50=ap)


def write(name, rows, header):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"\n  -> {OUT / name}")


def across(fn):
    """Run fn(seed) for the three seeds and return the per-seed dicts."""
    return [fn(s) for s in SEEDS]


def mean_sd(dicts, key):
    v = np.array([d[key] for d in dicts], float)
    return float(v.mean()), float(v.std(ddof=1))


# --------------------------------------------------------------- 12 agnostic
def cmd_agnostic(a):
    print("  Do the selection stages help a detector they were not designed "
          "around?\n")
    print(f"  {'detector':<14}{'raw MAE':>9}{'+stages':>9}{'change':>9}"
          f"{'raw F1':>9}{'+stages':>9}")
    rows = []
    for label, tag in DETECTORS:
        raw = across(lambda s, t=tag: summarise(*run(t, s, rescore=False,
                                                     merge=False)[:2]))
        ful = across(lambda s, t=tag: summarise(*run(t, s, rescore=True,
                                                     merge=True)[:2]))
        rawf = across(lambda s, t=tag: detection_metrics(
            *run(t, s, rescore=False, merge=False)[2:4], s))
        fulf = across(lambda s, t=tag: detection_metrics(
            *run(t, s, rescore=True, merge=True)[2:4], s))
        r0, _ = mean_sd(raw, "MAE"); r1, _ = mean_sd(ful, "MAE")
        f0, _ = mean_sd(rawf, "F1"); f1_, _ = mean_sd(fulf, "F1")
        # Per-seed differences matter here. Mask R-CNN's mean change is exactly
        # 0.0000, which looks like the signature of a stage that never ran --
        # it is not. The per-seed changes are -0.17, +0.26 and -0.09, and they
        # happen to cancel. Printing them stops that zero being read as a bug,
        # and shows that the transfer to this detector is unstable rather than
        # neutral.
        d = [b["MAE"] - a_["MAE"] for a_, b in zip(raw, ful)]
        sd = float(np.std(d, ddof=1))
        print(f"  {label:<14}{r0:>9.4f}{r1:>9.4f}{r1-r0:>+9.4f}"
              f"{f0:>9.4f}{f1_:>9.4f}   per seed "
              + ", ".join(f"{x:+.2f}" for x in d))
        rows.append([label, round(r0, 4), round(r1, 4), round(r1 - r0, 4),
                     round(sd, 4), round(f0, 4), round(f1_, 4)]
                    + [round(x, 4) for x in d])
    write("agnostic.csv", rows,
          ["detector", "MAE_raw", "MAE_with_stages", "delta_MAE", "delta_sd",
           "F1_raw", "F1_with_stages"] + [f"delta_seed{s}" for s in SEEDS])


# ----------------------------------------------------------------- 15 stages
def cmd_stages(a):
    print("  Leave-one-stage-out on YOLOv11n. Every row uses the same "
          "leave-one-out threshold on validation.\n")
    cfg = [("threshold only", False, False),
           ("+ re-scoring", True, False),
           ("+ merging", False, True),
           ("+ both (Proposed)", True, True)]
    print(f"  {'configuration':<22}{'MAE':>8}{'sd':>7}{'bias':>8}{'F1':>8}")
    rows = []
    for name, rs, mg in cfg:
        d = across(lambda s, rs=rs, mg=mg: summarise(
            *run("yolo", s, rescore=rs, merge=mg)[:2]))
        f = across(lambda s, rs=rs, mg=mg: detection_metrics(
            *run("yolo", s, rescore=rs, merge=mg)[2:4], s))
        m, sd = mean_sd(d, "MAE"); b, _ = mean_sd(d, "bias")
        f1_, _ = mean_sd(f, "F1")
        print(f"  {name:<22}{m:>8.4f}{sd:>7.3f}{b:>+8.3f}{f1_:>8.4f}")
        rows.append([name, round(m, 4), round(sd, 4), round(b, 4), round(f1_, 4)])
    write("stages.csv", rows, ["configuration", "MAE", "sd", "bias", "F1"])


# ----------------------------------------------------------------- 16 radius
def cmd_radius(a):
    print("  Merge radius, as a fraction of the image's median box side.\n")
    print(f"  {'radius':>7}{'val MAE':>10}{'test MAE':>10}   selected on validation")
    rows = []
    for r in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55]:
        v = across(lambda s, r=r: summarise(
            *run("yolo", s, split="val", rescore=True, merge=True, radius=r)[:2]))
        t = across(lambda s, r=r: summarise(
            *run("yolo", s, rescore=True, merge=True, radius=r)[:2]))
        vm, _ = mean_sd(v, "MAE"); tm, _ = mean_sd(t, "MAE")
        rows.append([r, round(vm, 4), round(tm, 4)])
        print(f"  {r:>7.2f}{vm:>10.4f}{tm:>10.4f}")
    best = min(rows, key=lambda x: x[1])
    print(f"\n  validation picks {best[0]:.2f}; the paper uses {CNMS:.2f}")
    print(f"  test MAE spread over 0.30-0.50: "
          f"{min(r[2] for r in rows[1:6]):.4f} to "
          f"{max(r[2] for r in rows[1:6]):.4f}")
    write("radius.csv", rows, ["radius", "val_MAE", "test_MAE"])


# -------------------------------------------------------- 3 / 18 / 20 metrics
def cmd_metrics(a):
    print("  Precision and recall at each method's own operating point, and "
          "each split separately.\n")
    rows = []
    hdr = f"  {'method':<26}{'MAE':>8}{'sd':>6}{'P':>8}{'R':>8}{'F1':>8}{'AP50':>8}"
    print(hdr)
    configs = [("Proposed", "yolo", True, True, None),
               ("YOLOv11n, LOO-calibrated", "yolo", False, False, None),
               ("Mask R-CNN, LOO-calibrated", "maskrcnn", False, False, None),
               ("Faster R-CNN, LOO-calibrated", "faster", False, False, None),
               ("YOLOv11n, as shipped 0.25", "yolo", False, False, 0.25),
               ("Mask R-CNN, as shipped 0.50", "maskrcnn", False, False, 0.50),
               ("Faster R-CNN, as shipped 0.50", "faster", False, False, 0.50)]
    for name, tag, rs, mg, fixed in configs:
        per = []
        for s in SEEDS:
            pred, gtc, de, thr = run(tag, s, rescore=rs, merge=mg)
            if fixed is not None:
                thr = fixed
                gtc, stem = per_class_gt(s, "test")
                pred = {k: {VIABLE: 0, NONVIABLE: 0} for k in gtc}
                for d in de:
                    if float(d.get("score", 0.0)) >= thr:
                        kk = int(d.get("category_id", VIABLE))
                        if kk in (VIABLE, NONVIABLE):
                            pred[stem[int(d["image_id"])]][kk] += 1
            r = summarise(pred, gtc)
            r.update(detection_metrics(de, thr, s))
            r["seed"] = s
            per.append(r)
        m, sd = mean_sd(per, "MAE")
        out = {k: mean_sd(per, k)[0] for k in
               ("bias", "precision", "recall", "F1", "AP50", "median_AE",
                "iqr_AE", "MAE_viable", "MAE_nonviable", "viab_MAE",
                "viab_bias")}
        print(f"  {name:<26}{m:>8.4f}{sd:>6.3f}{out['precision']:>8.4f}"
              f"{out['recall']:>8.4f}{out['F1']:>8.4f}{out['AP50']:>8.4f}")
        rows.append([name, round(m, 4), round(sd, 4)] +
                    [round(out[k], 4) for k in
                     ("bias", "precision", "recall", "F1", "AP50", "median_AE",
                      "iqr_AE", "MAE_viable", "MAE_nonviable", "viab_MAE",
                      "viab_bias")] +
                    [round(p["MAE"], 4) for p in per])
    write("metrics.csv", rows,
          ["method", "MAE", "sd", "bias", "precision", "recall", "F1", "AP50",
           "median_AE", "iqr_AE", "MAE_viable", "MAE_nonviable", "viab_MAE",
           "viab_bias"] + [f"MAE_seed{s}" for s in SEEDS])


# ---------------------------------------------------------------- 21 failure
def cmd_failure(a):
    print("  Where the proposed system is worst on test.\n")
    recs = []
    for s in SEEDS:
        pred, gtc, _, _ = run("yolo", s)
        for stem in gtc:
            p, g = pred[stem], gtc[stem]
            e = (p[VIABLE] + p[NONVIABLE]) - (g[VIABLE] + g[NONVIABLE])
            vp, vg = viability_pct(p), viability_pct(g)
            recs.append(dict(seed=s, stem=stem, err=e,
                             gt=g[VIABLE] + g[NONVIABLE],
                             gt_v=g[VIABLE], gt_n=g[NONVIABLE],
                             pr_v=p[VIABLE], pr_n=p[NONVIABLE],
                             viab_err=(vp - vg) if np.isfinite(vp) and
                             np.isfinite(vg) else np.nan))
    recs.sort(key=lambda r: -abs(r["err"]))
    print(f"  {'seed':>5} {'stem':<34}{'GT':>5}{'pred':>6}{'err':>6}"
          f"{'viab err':>10}")
    for r in recs[:12]:
        print(f"  {r['seed']:>5} {r['stem']:<34}{r['gt']:>5}"
              f"{r['pr_v']+r['pr_n']:>6}{r['err']:>+6d}{r['viab_err']:>+10.1f}")
    a_ = np.array([abs(r["err"]) for r in recs], float)
    print(f"\n  {len(recs)} records, mean |err| {a_.mean():.4f}, "
          f"median {np.median(a_):.1f}, p95 {np.percentile(a_, 95):.1f}, "
          f"max {a_.max():.0f}")
    print(f"  images with |err| > 5: {(a_ > 5).sum()} "
          f"({100 * (a_ > 5).mean():.1f}%)")
    write("failure.csv",
          [[r["seed"], r["stem"], r["gt"], r["gt_v"], r["gt_n"],
            r["pr_v"], r["pr_n"], r["err"], round(float(r["viab_err"]), 2)]
           for r in recs[:40]],
          ["seed", "stem", "gt_total", "gt_viable", "gt_nonviable",
           "pred_viable", "pred_nonviable", "err", "viability_err_pts"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n, f in (("agnostic", cmd_agnostic), ("stages", cmd_stages),
                 ("radius", cmd_radius), ("metrics", cmd_metrics),
                 ("failure", cmd_failure)):
        sub.add_parser(n).set_defaults(fn=f)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
