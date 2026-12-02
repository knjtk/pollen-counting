r"""
reviewer_fixes_v15.py -- the four things a reviewer asked to see fixed.

None of this needs a GPU. Every baseline was already run wide open at conf 0.05,
so the full ranked list is on disk and any operating point can be applied after
the fact. That is what makes an honest fair-comparison table possible without
retraining or re-inferring anything.

    python reviewer_fixes_v15.py leakage      # group audit, run this FIRST
    python reviewer_fixes_v15.py fair         # every method validation-tuned
    python reviewer_fixes_v15.py viability    # per-class and viability %
    python reviewer_fixes_v15.py bootstrap    # clustered by source photograph
    python reviewer_fixes_v15.py all

--------------------------------------------------------------------------- 1
FAIR BASELINES

The objection: "the proposed method is validation-tuned whereas the competing
methods are evaluated at untuned default operating points." Writing that down as
a limitation does not answer it. The answer is to give every method the same
leave-one-out threshold selection on the same validation images, and then see
whether the pipeline still wins. If it does, the sentence in the paper changes
from an apology into a claim: all methods were independently calibrated.

The default operating points do not disappear -- they move to the ablation,
where they belong, because "what a lab gets out of the box" is a real and
separate question from "which method is better when both are calibrated".

--------------------------------------------------------------------------- 2
CLUSTERED BOOTSTRAP

The three seeds are re-splits of one corpus, so a photograph can be in seed 42's
test set and seed 5's training set. Treating the 300 image-seed records as 300
independent draws makes the confidence interval narrower than the evidence
supports. Resampling CLUSTERS -- all records belonging to one source photograph,
taken together -- keeps the within-photograph dependence intact. The interval
gets wider, and that widening is the honest part.

--------------------------------------------------------------------------- 3
GROUP LEAKAGE

Crops from one photograph must not straddle a partition. A first pass with the
regex IMG_\d+ silently returned None for 50 crops named cropped_IMG_C_247 and
similar, and a None group is not a group -- it would have hidden exactly the
leakage it was meant to find. The pattern here also matches the C_### form, and
anything still unmatched is reported rather than dropped.

--------------------------------------------------------------------------- 4
VIABILITY, NOT JUST COUNTING

The title says viability and the assay reports a percentage, but the main table
reports total-count MAE. So this adds viable-count MAE, non-viable-count MAE and
the absolute error on the viability percentage itself, which is the number the
lab actually writes down.

Writes ../stats_v15/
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
from matched_f1_v4 import matched_counts, prf                   # noqa: E402
from rescore_v4 import (bb, ap_of, features, match_labels,      # noqa: E402
                        fit_logreg, apply_logreg)
from circle_pipeline_v4 import gt_counts, loo_threshold         # noqa: E402
from squeeze_yolo_v11 import centre_nms                         # noqa: E402

SEEDS = [42, 5, 1234]
CNMS = 0.40
OUT = Path("../stats_v15")
VIABLE, NONVIABLE = 1, 2

# label, params (M), detection folder tag, default conf as shipped
METHODS = [
    ("Proposed",      2.6,  "yolo",     None),
    ("YOLOv11n",      2.6,  "yolo",     0.25),
    ("Mask R-CNN",   43.9,  "maskrcnn", 0.50),
    ("Faster R-CNN", 41.3,  "faster",   0.50),
]
PROPOSED = "Proposed"


def tpl(seed, split, tag):
    return f"../eval_conf_v4_s{seed}_{split}_{tag}/dets.json"


def gt(seed, split):
    return f"{bb(seed)}/coco/{split}_segm.json"


def photo_id(stem):
    """The source photograph a crop came from.

    Three naming families exist and all must match. IMG_4786_crop_type-2_0 is
    the plain form; cropped_IMG_C_247 carries a letter block; File_007_g0 uses
    a different word entirely. A regex that only handles the first returns None
    for the others, and every None would then collapse into one meaningless
    group -- which is how a leakage check can pass while telling you nothing.

    The __i fallback in cmd_bootstrap avoids that collapse, but it has the
    opposite failure: it gives a None stem a DIFFERENT key in each seed, so one
    photograph in the test set of all three splits was counted as three
    independent photographs. File_007_g0 is exactly that case, and it is why
    the cluster count read 211 when the true number of source photographs is
    209. Matching the prefix here fixes it at the source; the fallback stays as
    a guard, but nothing in this corpus reaches it any more."""
    m = re.search(r"(IMG|File)[_ ]?([A-Za-z]{1,3}[_ ]?)?(\d+)", stem, re.I)
    if not m:
        return None
    head = m.group(1).upper()
    letters = (m.group(2) or "").upper().replace(" ", "").replace("_", "")
    return f"{head}_{letters}_{m.group(3)}" if letters else f"{head}_{m.group(3)}"


def load(seed, split, tag):
    p = Path(tpl(seed, split, tag))
    if not p.exists():
        raise SystemExit(f"  missing {p}")
    return json.load(open(p, encoding="utf-8"))


def per_class_gt(seed, split):
    """{stem: {1: n_viable, 2: n_nonviable}} and image_id -> stem."""
    g = json.load(open(gt(seed, split), encoding="utf-8"))
    stem = {im["id"]: Path(im["file_name"]).stem for im in g["images"]}
    c = {s: {VIABLE: 0, NONVIABLE: 0} for s in stem.values()}
    for a in g["annotations"]:
        if a.get("iscrowd", 0) == 0:
            c[stem[a["image_id"]]][int(a["category_id"])] += 1
    return c, stem


# --------------------------------------------------------------------- scoring
def scored(label, tag, conf, seed, split):
    """Detections with the score the method's own operating point uses, plus
    the threshold to apply. For the proposed system that means re-scored and
    centre-merged; for a baseline it means the detector's raw score."""
    de = load(seed, split, tag)
    if label == PROPOSED:
        dv = load(seed, "val", tag)
        Xv = features(dv)[0]
        m = fit_logreg(Xv, match_labels(dv, gt(seed, "val")), 1.0)
        Rv = [dict(x, score=float(p)) for x, p in zip(dv, apply_logreg(m, Xv))]
        Re = [dict(x, score=float(p))
              for x, p in zip(de, apply_logreg(m, features(de)[0]))]
        Rv, Re = centre_nms(Rv, CNMS, True), centre_nms(Re, CNMS, True)
        gv, vstem = gt_counts(gt(seed, "val"))
        return Re, loo_threshold(Rv, vstem, gv)
    if conf is None:                      # baseline, validation-tuned
        dv = load(seed, "val", tag)
        gv, vstem = gt_counts(gt(seed, "val"))
        return de, loo_threshold(dv, vstem, gv)
    return de, conf                        # baseline, as shipped


def evaluate(label, tag, conf, seed, split="test"):
    """Returns per-stem signed errors for total / viable / non-viable, plus F1
    and AP50 at the same operating point."""
    R, thr = scored(label, tag, conf, seed, split)
    gtc, stem = per_class_gt(seed, split)
    pred = {s: {VIABLE: 0, NONVIABLE: 0} for s in gtc}
    for d in R:
        if float(d.get("score", 0.0)) >= thr:
            k = int(d.get("category_id", VIABLE))
            if k in (VIABLE, NONVIABLE):
                pred[stem[int(d["image_id"])]][k] += 1
    egt = gt(seed, split)
    tp, fp, fn = matched_counts(R, egt, thr)
    f1 = prf(tp, fp, fn)[2]
    ap = ap_of([x for x in R if float(x.get("score", 0.0)) >= thr], egt)[1]
    return pred, gtc, f1, ap, thr


def viability_pct(c):
    t = c[VIABLE] + c[NONVIABLE]
    return 100.0 * c[VIABLE] / t if t else np.nan


def collect(label, tag, conf):
    """Pool the three seeds. Each record keeps its source photograph so the
    bootstrap can cluster on it."""
    rec = []
    F, A, T = [], [], []
    for s in SEEDS:
        pred, gtc, f1, ap, thr = evaluate(label, tag, conf, s)
        F.append(f1); A.append(ap); T.append(thr)
        for stem in sorted(gtc):
            p, g = pred[stem], gtc[stem]
            vp, vg = viability_pct(p), viability_pct(g)
            rec.append(dict(
                seed=s, stem=stem, photo=photo_id(stem),
                e_tot=(p[VIABLE] + p[NONVIABLE]) - (g[VIABLE] + g[NONVIABLE]),
                e_via=p[VIABLE] - g[VIABLE],
                e_non=p[NONVIABLE] - g[NONVIABLE],
                e_pct=(vp - vg) if np.isfinite(vp) and np.isfinite(vg) else np.nan))
    return rec, float(np.mean(F)), float(np.mean(A)), float(np.mean(T))


# ------------------------------------------------------------------- 3 leakage
def cmd_leakage(a):
    print("  Does any source photograph appear in more than one partition?\n")
    bad_total = 0
    for s in SEEDS:
        where = defaultdict(set)
        unmatched = []
        for sp in ("train", "val", "test"):
            g = json.load(open(gt(s, sp) if Path(gt(s, sp)).exists()
                               else f"{bb(s)}/coco/{sp}.json", encoding="utf-8"))
            for im in g["images"]:
                st = Path(im["file_name"]).stem
                k = photo_id(st)
                if k is None:
                    unmatched.append(st)
                else:
                    where[k].add(sp)
        span = {k: v for k, v in where.items() if len(v) > 1}
        bad_total += len(span)
        print(f"  seed {s:<5} {len(where)} source photographs, "
              f"{len(span)} span more than one partition")
        if unmatched:
            print(f"           {len(unmatched)} stems the pattern could not "
                  f"parse: {unmatched[:4]}")
        for k, v in list(span.items())[:6]:
            print(f"           {k} -> {sorted(v)}")
    print()
    if bad_total == 0:
        print("  CLEAN. The sentence for the paper:")
        print("    \"All crops originating from the same source photograph were")
        print("     assigned exclusively to a single data partition.\"")
    else:
        print(f"  {bad_total} groups straddle a partition. This has to be fixed")
        print(f"  by re-splitting on the group, not written up as a limitation.")
    return bad_total == 0


# ---------------------------------------------------------------- 1 + 4 tables
def cmd_fair(a):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, store = [], {}
    print("  Every method calibrated by leave-one-out on ITS OWN validation "
          "predictions\n")
    print(f"  {'method':<16}{'params':>8}{'MAE':>9}{'F1':>9}{'AP50':>9}"
          f"{'bias':>9}{'thr':>9}")
    for label, par, tag, _default in METHODS:
        conf = None                       # validation-tuned for everyone
        rec, f1, ap, thr = collect(label, tag, conf)
        e = np.array([r["e_tot"] for r in rec], float)
        store[label] = rec
        rows.append(dict(method=label, params=par, selection="validation LOO",
                         MAE=round(float(np.abs(e).mean()), 4),
                         F1=round(f1, 4), AP50=round(ap, 4),
                         bias=round(float(e.mean()), 4),
                         mean_threshold=round(thr, 4), n=len(e)))
        print(f"  {label:<16}{par:>8.1f}{np.abs(e).mean():9.4f}{f1:9.4f}"
              f"{ap:9.4f}{e.mean():+9.3f}{thr:9.4f}")

    print(f"\n  and the as-shipped defaults, for the ablation:\n")
    print(f"  {'method':<16}{'conf':>8}{'MAE':>9}{'F1':>9}{'AP50':>9}{'bias':>9}")
    for label, par, tag, default in METHODS:
        if default is None:
            continue
        rec, f1, ap, thr = collect(label, tag, default)
        e = np.array([r["e_tot"] for r in rec], float)
        rows.append(dict(method=label, params=par, selection="as shipped",
                         MAE=round(float(np.abs(e).mean()), 4),
                         F1=round(f1, 4), AP50=round(ap, 4),
                         bias=round(float(e.mean()), 4),
                         mean_threshold=default, n=len(e)))
        print(f"  {label:<16}{default:>8.2f}{np.abs(e).mean():9.4f}{f1:9.4f}"
              f"{ap:9.4f}{e.mean():+9.3f}")

    with open(OUT / "fair_table.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"\n  -> {OUT}/fair_table.csv")
    return store


def cmd_viability(a):
    OUT.mkdir(parents=True, exist_ok=True)
    print("  What the assay actually reports, every method validation-tuned\n")
    print(f"  {'method':<16}{'MAE tot':>9}{'MAE via':>9}{'MAE non':>9}"
          f"{'viab% MAE':>11}{'viab% bias':>12}")
    rows = []
    for label, par, tag, _d in METHODS:
        rec, *_ = collect(label, tag, None)
        t = np.array([r["e_tot"] for r in rec], float)
        v = np.array([r["e_via"] for r in rec], float)
        n = np.array([r["e_non"] for r in rec], float)
        p = np.array([r["e_pct"] for r in rec], float)
        p = p[np.isfinite(p)]
        rows.append(dict(method=label, params=par,
                         MAE_total=round(float(np.abs(t).mean()), 4),
                         MAE_viable=round(float(np.abs(v).mean()), 4),
                         MAE_nonviable=round(float(np.abs(n).mean()), 4),
                         viability_pct_MAE=round(float(np.abs(p).mean()), 4),
                         viability_pct_bias=round(float(p.mean()), 4),
                         n_images=len(t)))
        print(f"  {label:<16}{np.abs(t).mean():9.4f}{np.abs(v).mean():9.4f}"
              f"{np.abs(n).mean():9.4f}{np.abs(p).mean():11.4f}"
              f"{p.mean():+12.4f}")
    with open(OUT / "viability.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"\n  viability % = 100 x viable / (viable + non-viable), per image")
    print(f"  -> {OUT}/viability.csv")


# ----------------------------------------------------------------- 2 bootstrap
def boot(d, clusters, B=5000, rng=None):
    """Cluster bootstrap: resample whole photographs, not single records."""
    rng = rng or np.random.default_rng(0)
    keys = list(clusters)
    idx = [np.asarray(clusters[k], int) for k in keys]
    out = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(keys), len(keys))
        out[b] = d[np.concatenate([idx[i] for i in pick])].mean()
    return out


def cmd_bootstrap(a):
    OUT.mkdir(parents=True, exist_ok=True)
    store = {}
    for label, par, tag, _d in METHODS:
        store[label], *_ = collect(label, tag, None)

    ref = np.array([r["e_tot"] for r in store[PROPOSED]], float)
    photos = [r["photo"] for r in store[PROPOSED]]
    clusters = defaultdict(list)
    for i, p in enumerate(photos):
        clusters[p if p is not None else f"__{i}"].append(i)
    print(f"  {len(ref)} image-seed records from {len(clusters)} distinct "
          f"source photographs")
    print(f"  a photograph contributes {len(ref) / len(clusters):.2f} records "
          f"on average, which is the dependence the naive interval ignores\n")

    print(f"  {'baseline':<16}{'delta':>9}   {'naive 95% CI':<22}"
          f"{'clustered 95% CI':<22}")
    rows = []
    for label, _par, _tag, _d in METHODS:
        if label == PROPOSED:
            continue
        e = np.array([r["e_tot"] for r in store[label]], float)
        d = np.abs(ref) - np.abs(e)
        rng = np.random.default_rng(0)
        nb = np.array([d[rng.integers(0, len(d), len(d))].mean()
                       for _ in range(5000)])
        cb = boot(d, clusters, 5000, np.random.default_rng(0))
        nlo, nhi = np.percentile(nb, [2.5, 97.5])
        clo, chi = np.percentile(cb, [2.5, 97.5])
        tag_ = "wins" if chi < 0 else ("loses" if clo > 0 else "not separable")
        rows.append(dict(baseline=label, delta_MAE=round(float(d.mean()), 4),
                         naive_lo=round(float(nlo), 4), naive_hi=round(float(nhi), 4),
                         clustered_lo=round(float(clo), 4),
                         clustered_hi=round(float(chi), 4),
                         width_ratio=round(float((chi - clo) / (nhi - nlo)), 3),
                         verdict=tag_))
        print(f"  {label:<16}{d.mean():+9.4f}   "
              f"[{nlo:+.4f}, {nhi:+.4f}]      "
              f"[{clo:+.4f}, {chi:+.4f}]   {tag_}")
    w_ = np.mean([r["width_ratio"] for r in rows])
    print(f"\n  clustering widens the interval by {100 * (w_ - 1):+.1f}% on "
          f"average. Report the clustered one.")
    with open(OUT / "clustered_bootstrap.csv", "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"  -> {OUT}/clustered_bootstrap.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["leakage", "fair", "viability",
                                    "bootstrap", "all"])
    a = ap.parse_args()
    if a.cmd in ("leakage", "all"):
        print("=" * 74); print("  1. GROUP LEAKAGE"); print("=" * 74)
        cmd_leakage(a); print()
    if a.cmd in ("fair", "all"):
        print("=" * 74); print("  2. FAIR TABLE"); print("=" * 74)
        cmd_fair(a); print()
    if a.cmd in ("viability", "all"):
        print("=" * 74); print("  3. VIABILITY"); print("=" * 74)
        cmd_viability(a); print()
    if a.cmd in ("bootstrap", "all"):
        print("=" * 74); print("  4. CLUSTERED BOOTSTRAP"); print("=" * 74)
        cmd_bootstrap(a)


if __name__ == "__main__":
    main()
