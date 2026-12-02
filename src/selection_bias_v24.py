r"""
selection_bias_v24.py -- did the annotator work through the easier crops first?

THE QUESTION. The paper says the 523 crops were chosen by annotation effort
rather than image quality, and then admits it cannot rule out that easier
material was done first, because the unannotated photographs carry no counts to
compare against. They carry no *counts*, but the detector can supply predicted
counts, and a difference in the predicted-density distribution would show up
even though the ground truth does not exist.

THE POOL. Not the 2,151 raw photographs: those are unrectified, so putting them
through the grid stage would add a confound the comparison cannot separate.
Dataset/CROP_IMAGE_POLLEN holds 398 crops that are already rectified to the
same 1 mm square and the same ~1170 px as the corpus, and exactly 49 of them
were annotated. That leaves 349 crops that differ from the annotated ones in
one respect only -- nobody annotated them. Same camera, same session, same
curation step, same rectification.

THE CIRCULARITY, STATED UP FRONT. The detector was trained on annotated crops,
so it may simply be better on images that resemble them. That makes this test
asymmetric: a clear DIFFERENCE between the distributions is strong evidence of
selection bias, while agreement is weaker evidence of its absence. To keep the
asymmetry visible the annotated side is reported twice, split into crops the
scoring detector was trained on and crops it never saw. If those two agree with
each other, memorisation is small and the comparison with the unannotated pool
means more; if they do not, this test cannot separate the two effects and
should be reported as inconclusive rather than as evidence either way.

    python selection_bias_v24.py --seed all      (recommended)
    python selection_bias_v24.py --seed 42

--seed all is worth the extra minute. With one seed only 14 of the 49
annotated crops were kept out of its training split, which is too few to read a
KS statistic from; scoring each crop with a seed that did not train on it
raises that to 30, and averages the unannotated pool over the three detectors
so the comparison is not hostage to one training run. The control group is the
19 crops every seed trained on, kept disjoint from those 30.

Needs the YOLO weights and a GPU, so it runs on your machine, not in review.
Writes ../stats_v24/selection_bias.csv and selection_bias.png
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
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rescore_v4 import bb, features, match_labels, fit_logreg, apply_logreg  # noqa: E402
from circle_pipeline_v4 import gt_counts, loo_threshold                      # noqa: E402
from squeeze_yolo_v11 import centre_nms                                      # noqa: E402
from reviewer_fixes_v15 import CNMS, gt, load                                # noqa: E402

POOL = Path("../../main/Dataset/CROP_IMAGE_POLLEN")
CORPUS = Path("../data_clean_v4/images")
OUT = Path("../stats_v24")


def weights(seed):
    p = (Path("../models_v4/yolo/weights/best.pt") if seed == 42 else
         Path(f"../models_seeds_v4/s{seed}_yolo/weights/best.pt"))
    if not p.exists():
        raise SystemExit(f"  missing detector weights: {p.resolve()}")
    return p


def pools(seed):
    """(unannotated, annotated_unseen, annotated_trained) as lists of paths."""
    ann = {p.stem for p in CORPUS.glob("*.png")}
    ann_c = {m.group(1) for s in ann
             for m in [re.match(r"cropped_(IMG_C_\d+)$", s)] if m}
    split = {}
    for sp, f in (("train", "train.json"), ("val", "val.json"),
                  ("test", "test_segm.json")):
        g = json.load(open(f"{bb(seed)}/coco/{f}", encoding="utf-8"))
        for im in g["images"]:
            split[Path(im["file_name"]).stem] = sp

    un, seen, unseen = [], [], []
    for p in sorted(POOL.glob("*.jpg")):
        base = re.sub(r"^cropped_", "", p.stem)
        if base not in ann_c:
            un.append(p)
            continue
        where = split.get(f"cropped_{base}")
        (seen if where == "train" else unseen).append(p)
    return un, unseen, seen


def detect(model, paths, conf=0.05, imgsz=1024):
    """Raw detections in the COCO-ish dict form the rest of the code expects."""
    out = []
    for i, p in enumerate(paths):
        r = model.predict(str(p), imgsz=imgsz, conf=conf, max_det=1000,
                          verbose=False)[0]
        b = r.boxes
        if b is None or len(b) == 0:
            continue
        xyxy = b.xyxy.cpu().numpy()
        sc = b.conf.cpu().numpy()
        cl = b.cls.cpu().numpy().astype(int) + 1      # dataset ids are 1-based
        for (x1, y1, x2, y2), s, c in zip(xyxy, sc, cl):
            out.append(dict(image_id=i, category_id=int(c),
                            bbox=[float(x1), float(y1),
                                  float(x2 - x1), float(y2 - y1)],
                            score=float(s)))
    return out


def counts(dets, thr, n):
    c = np.zeros(n, int)
    for d in dets:
        if float(d.get("score", 0.0)) >= thr:
            c[int(d["image_id"])] += 1
    return c


def describe(name, v):
    q = np.percentile(v, [25, 50, 75, 95]) if len(v) else [np.nan] * 4
    print(f"  {name:<28}{len(v):>5}{v.mean():>9.2f}{q[1]:>8.1f}"
          f"{q[0]:>7.1f}{q[2]:>7.1f}{q[3]:>7.1f}{v.max() if len(v) else 0:>7.0f}")
    return [name, len(v), round(float(v.mean()), 3), round(float(q[1]), 1),
            round(float(q[0]), 1), round(float(q[2]), 1), round(float(q[3]), 1),
            int(v.max()) if len(v) else 0]


def ks(a, b):
    """Two-sample Kolmogorov-Smirnov, written out so scipy is not required."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    allv = np.concatenate([a, b])
    d = np.max(np.abs(np.searchsorted(a, allv, "right") / len(a)
                      - np.searchsorted(b, allv, "right") / len(b)))
    en = np.sqrt(len(a) * len(b) / (len(a) + len(b)))
    lam = (en + 0.12 + 0.11 / en) * d
    p = 2 * sum((-1) ** (k - 1) * np.exp(-2 * k * k * lam * lam)
                for k in range(1, 101))
    return float(d), float(min(max(p, 0.0), 1.0))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", default="all",
                    help="42, 5, 1234, or all")
    ap.add_argument("--imgsz", type=int, default=1024)
    a = ap.parse_args()

    from ultralytics import YOLO
    seeds = [42, 5, 1234] if str(a.seed) == "all" else [int(a.seed)]

    def calibrate(seed):
        """The pipeline's own re-scorer and threshold, fitted as in the paper."""
        dv = load(seed, "val", "yolo")
        Xv = features(dv)[0]
        m = fit_logreg(Xv, match_labels(dv, gt(seed, "val")), 1.0)
        dv = [dict(x, score=float(q)) for x, q in zip(dv, apply_logreg(m, Xv))]
        dv = centre_nms(dv, CNMS, True)
        gv, vstem = gt_counts(gt(seed, "val"))
        return m, loo_threshold(dv, vstem, gv)

    def score(model, m, thr, paths):
        de = detect(model, paths, imgsz=a.imgsz)
        if de:
            de = [dict(x, score=float(q))
                  for x, q in zip(de, apply_logreg(m, features(de)[0]))]
            de = centre_nms(de, CNMS, True)
        return counts(de, thr, len(paths))

    un = pools(seeds[0])[0]
    if not un:
        raise SystemExit("  no unannotated crops found; check POOL")
    print(f"  seeds {seeds}   unannotated pool {len(un)}\n")

    # every crop that at least one seed keeps out of training
    unseen_all = set()
    for s in seeds:
        unseen_all.update(pools(s)[1])

    un_acc, unseen_c, seen_c, claimed = [], {}, {}, set()
    for seed in seeds:
        w = weights(seed)
        m, thr = calibrate(seed)
        model = YOLO(str(w))
        _, unseen, seen = pools(seed)
        print(f"  seed {seed:<5} weights {w.parent.parent.name:<12} "
              f"threshold {thr:.4f}   unseen {len(unseen)}  trained {len(seen)}")
        un_acc.append(score(model, m, thr, un))
        # each annotated crop is scored once, by a seed that never trained on it
        fresh = [p for p in unseen if p not in claimed]
        claimed.update(fresh)
        if fresh:
            for p, c in zip(fresh, score(model, m, thr, fresh)):
                unseen_c[p] = c
        # Only crops that EVERY seed trained on may go in the control group.
        # An earlier version took each seed's own training members, so 29 of
        # the 30 crops in the "unseen" group also landed in "trained on" and
        # the control was largely comparing a set with itself -- which makes
        # the two look alike whatever the detector does. The groups are now
        # disjoint: 30 never seen by the scoring detector, 19 seen by all.
        always = [q for q in seen if q not in unseen_all]
        for q, c in zip(always, score(model, m, thr, always)):
            seen_c.setdefault(q, c)

    print(f"\n  {'pool':<28}{'n':>5}{'mean':>9}{'med':>8}{'p25':>7}"
          f"{'p75':>7}{'p95':>7}{'max':>7}")
    rows, dist = [], {}
    for name, v in (("unannotated", np.mean(un_acc, axis=0)),
                    ("annotated, unseen", np.array(list(unseen_c.values()), float)),
                    ("annotated, trained on", np.array(list(seen_c.values()), float))):
        if len(v) == 0:
            continue
        dist[name] = v
        rows.append(describe(name, v))

    print()
    for x, y in (("annotated, unseen", "annotated, trained on"),
                 ("unannotated", "annotated, unseen"),
                 ("unannotated", "annotated, trained on")):
        if x in dist and y in dist:
            d, p = ks(dist[x], dist[y])
            verdict = ("distributions differ" if p < 0.05
                       else "no detectable difference")
            print(f"  KS  {x:<24} vs {y:<24} D={d:.3f}  p={p:.3f}  {verdict}")
            rows.append([f"KS {x} vs {y}", "", round(d, 4), round(p, 4),
                         "", "", "", ""])

    print("\n  Read the second and third rows first. If the detector scores the"
          "\n  crops it trained on much like the ones it did not, memorisation"
          "\n  is small and the first comparison can be trusted; if it does not,"
          "\n  this test cannot separate selection bias from memorisation.")

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "selection_bias.csv", "w", newline="",
              encoding="utf-8") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["pool", "n", "mean_or_D", "median_or_p",
                       "p25", "p75", "p95", "max"])
        wcsv.writerows(rows)
    print(f"\n  -> {OUT / 'selection_bias.csv'}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(3.45, 2.4))
        hi = max(int(np.percentile(np.concatenate(list(dist.values())), 99)), 10)
        bins = np.linspace(0, hi, 22)
        for name, c in dist.items():
            ax.hist(np.clip(c, 0, hi), bins=bins, histtype="step", lw=1.4,
                    density=True, label=f"{name} (n={len(c)})")
        ax.set_xlabel("predicted grains per crop", fontsize=8)
        ax.set_ylabel("density", fontsize=8)
        ax.legend(fontsize=6, frameon=False)
        ax.tick_params(labelsize=7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout(pad=0.3)
        fig.savefig(OUT / "selection_bias.png", dpi=200)
        print(f"  -> {OUT / 'selection_bias.png'}")
    except Exception as e:
        print(f"  (no histogram: {e})")


if __name__ == "__main__":
    main()
