r"""
bench_speed_v14.py -- how long does the system take per image, on real hardware?

A system paper has to state throughput, and the number has to be honest about
what it includes. Reporting only the detector's forward pass would be the
flattering choice and the wrong one: the proposed system is a detector PLUS a
re-scorer, a merge step and a threshold, and a lab that installs it waits for
all four. So this measures each stage separately and reports the sum.

    detection        GPU, YOLOv11n at imgsz 1024
    re-scoring       CPU, 5 features and a logistic evaluation per box
    merging          CPU, centre distance against the image's median box side
    thresholding     CPU, one comparison per box

WHAT MAKES A TIMING NUMBER TRUSTWORTHY

  warm-up. The first few CUDA calls pay for context creation, kernel autotuning
  and cudnn benchmarking. Timing them makes the system look several times slower
  than it is. The first WARMUP images are run and discarded.

  synchronisation. CUDA kernels are asynchronous: without torch.cuda.synchronize
  the clock stops when the work is QUEUED, not when it is done, and the detector
  appears almost free. Every stage boundary synchronises.

  median, not mean. One stalled image -- a page fault, a GPU clock drop --
  drags a mean and leaves a median alone. Both are printed along with the 5th
  and 95th percentiles so the spread is visible rather than hidden.

  the same images for every method, in the same order.

    python bench_speed_v14.py                    # proposed system, seed 42
    python bench_speed_v14.py --with-baselines   # add Mask R-CNN, Faster R-CNN
    python bench_speed_v14.py --repeats 3        # 3 passes over the test split

Writes ../stats_v14/speed.csv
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
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rescore_v4 import (bb, features, match_labels,                # noqa: E402
                        fit_logreg, apply_logreg)
from circle_pipeline_v4 import gt_counts, loo_threshold            # noqa: E402
from squeeze_yolo_v11 import centre_nms                            # noqa: E402

SEED = 42
CNMS = 0.40
WARMUP = 10
OUT = Path("../stats_v14")


def stats(ms):
    a = np.asarray(ms, float)
    return dict(n=len(a), median=float(np.median(a)), mean=float(a.mean()),
                p05=float(np.percentile(a, 5)), p95=float(np.percentile(a, 95)))


def row(stage, s):
    return (f"  {stage:<34}{s['median']:9.2f}{s['mean']:9.2f}"
            f"{s['p05']:9.2f}{s['p95']:9.2f}")


def bench_yolo(weights, images, imgsz, conf, repeats):
    """Per-image GPU time for the detector, warmed up and synchronised."""
    import torch
    from ultralytics import YOLO

    m = YOLO(str(weights))
    for p in images[:WARMUP]:
        m.predict(str(p), imgsz=imgsz, conf=conf, max_det=300, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    ms, nbox = [], []
    for _ in range(repeats):
        for p in images:
            t0 = time.perf_counter()
            r = m.predict(str(p), imgsz=imgsz, conf=conf, max_det=300,
                          verbose=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ms.append((time.perf_counter() - t0) * 1000.0)
            nbox.append(len(r[0].boxes))
    return stats(ms), float(np.mean(nbox))


def bench_post(seed, repeats):
    """Per-image CPU time for re-scoring, merging and thresholding.

    The logistic model and the counting threshold are FITTED ONCE on validation
    and then applied, which is exactly how the deployed system works -- a lab
    does not refit per image. Timing the fit here would report a cost the user
    never pays."""
    tpl = "../eval_conf_v4_s{s}_{sp}_yolo/dets.json"
    dv = json.load(open(tpl.format(s=seed, sp="val"), encoding="utf-8"))
    dt = json.load(open(tpl.format(s=seed, sp="test"), encoding="utf-8"))
    Xv = features(dv)[0]
    model = fit_logreg(Xv, match_labels(dv, f"{bb(seed)}/coco/val_segm.json"), 1.0)
    Rv = [dict(x, score=float(p)) for x, p in zip(dv, apply_logreg(model, Xv))]
    Rv = centre_nms(Rv, CNMS, True)
    gv, vstem = gt_counts(f"{bb(seed)}/coco/val_segm.json")
    thr = loo_threshold(Rv, vstem, gv)

    by_img = defaultdict(list)
    for d in dt:
        by_img[int(d["image_id"])].append(d)

    sc, mg, th = [], [], []
    for _ in range(repeats + 1):          # first pass is a warm-up, discarded
        s_, m_, t_ = [], [], []
        for _iid, ds in sorted(by_img.items()):
            t0 = time.perf_counter()
            X = features(ds)[0]
            R = [dict(x, score=float(p)) for x, p in zip(ds, apply_logreg(model, X))]
            t1 = time.perf_counter()
            R = centre_nms(R, CNMS, True)
            t2 = time.perf_counter()
            _ = sum(1 for d in R if float(d["score"]) >= thr)
            t3 = time.perf_counter()
            s_.append((t1 - t0) * 1000); m_.append((t2 - t1) * 1000)
            t_.append((t3 - t2) * 1000)
        sc, mg, th = s_, m_, t_
    return stats(sc), stats(mg), stats(th), len(by_img)


def bench_detectron(cfg_dir, images, repeats):
    """Optional baselines. Returns None if detectron2 is not installed."""
    try:
        import torch
        from detectron2.config import get_cfg
        from detectron2.engine import DefaultPredictor
    except Exception as e:
        print(f"  [skip] detectron2 unavailable: {e}")
        return None
    import cv2
    cfg = get_cfg()
    y = Path(cfg_dir) / "config.yaml"
    if not y.exists():
        print(f"  [skip] no config at {y}")
        return None
    cfg.merge_from_file(str(y))
    cfg.MODEL.WEIGHTS = str(Path(cfg_dir) / "model_best.pth")
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    pr = DefaultPredictor(cfg)
    for p in images[:WARMUP]:
        pr(cv2.imread(str(p)))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ms = []
    for _ in range(repeats):
        for p in images:
            im = cv2.imread(str(p))
            t0 = time.perf_counter()
            pr(im)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ms.append((time.perf_counter() - t0) * 1000.0)
    return stats(ms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--with-baselines", action="store_true")
    a = ap.parse_args()

    import torch
    dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"  device      {dev}")
    print(f"  torch       {torch.__version__}")
    print(f"  python      {platform.python_version()}  on  {platform.system()}")
    print(f"  imgsz {a.imgsz}   conf {a.conf}   repeats {a.repeats}"
          f"   warm-up {WARMUP} images\n")

    img_dir = Path(bb(a.seed)) / "yolo" / "images" / "test"
    images = sorted(img_dir.glob("*.png")) + sorted(img_dir.glob("*.jpg"))
    if not images:
        raise SystemExit(f"  no test images in {img_dir}")
    print(f"  {len(images)} test images from {img_dir}\n")

    w = Path("../models_v4/yolo/weights/best.pt") if a.seed == 42 else \
        Path(f"../models_seeds_v4/s{a.seed}_yolo/weights/best.pt")
    if not w.exists():
        raise SystemExit(f"  missing {w}")

    print(f"  {'stage':<34}{'median':>9}{'mean':>9}{'p05':>9}{'p95':>9}   ms/image")
    det, nbox = bench_yolo(w, images, a.imgsz, a.conf, a.repeats)
    print(row("detection (YOLOv11n, GPU)", det))
    sc, mg, th, nimg = bench_post(a.seed, a.repeats)
    print(row("re-scoring (CPU)", sc))
    print(row("duplicate merging (CPU)", mg))
    print(row("thresholding (CPU)", th))

    total = det["median"] + sc["median"] + mg["median"] + th["median"]
    print(f"  {'-' * 70}")
    print(f"  {'PROPOSED SYSTEM, end to end':<34}{total:9.2f}"
          f"{'':>27}   {1000.0 / total:.1f} images/s")
    print(f"\n  post-processing is "
          f"{100.0 * (sc['median'] + mg['median'] + th['median']) / total:.1f}% "
          f"of the total, on {nbox:.0f} candidate boxes per image on average")

    rows = [dict(stage="detection_gpu", **det),
            dict(stage="rescoring_cpu", **sc),
            dict(stage="merging_cpu", **mg),
            dict(stage="thresholding_cpu", **th),
            dict(stage="proposed_total", n=len(images), median=round(total, 3),
                 mean="", p05="", p95="")]

    if a.with_baselines:
        print()
        for name, d in (("Mask R-CNN", "../models_v4/maskrcnn"),
                        ("Faster R-CNN", "../models_v4/fasterrcnn")):
            s = bench_detectron(d, images, a.repeats)
            if s:
                print(row(f"{name} (GPU, detection only)", s))
                rows.append(dict(stage=name, **s))

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "speed.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["stage", "n", "median", "mean",
                                            "p05", "p95"])
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (round(v, 3) if isinstance(v, float) else v)
                         for k, v in r.items()})
    print(f"\n  -> {OUT}/speed.csv")
    print(f"  device for the paper: {dev}")


if __name__ == "__main__":
    main()
