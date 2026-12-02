r"""
reviewer_round5_v23.py -- the residual items from the second review.

    viabpair  paired difference of the viability bias, clustered like Table III.
              The paper compared four separate intervals and let overlap stand
              in for a test, which it is not: two intervals can overlap and
              still differ, and one crossing zero while another does not says
              nothing about the difference between them.
    byday     the paired count difference split by imaging day. The two days
              holding most of the test crops differ by 0.505 in MAE, which is
              larger than the 0.404 margin the paper rests on, and the number
              currently sits in the text with no interpretation. If the margin
              is stable across days while the difficulty is not, that is worth
              saying; if it is not stable, that is worth knowing.
    boundary  three checks on the grains clipped by the crop edge: their class
              balance against interior grains, the recall the pipeline gets on
              them, and whether per-image error rises with the share of them.
              Every re-scorer feature except the detector score is a shape
              statistic, and clipping deforms shape, so a systematic penalty on
              real edge grains is a specific and plausible failure.
    gapsens   slide pooling at 45 s and 90 s as well as 60 s, since the -0.09
              pooled bias depends on a slide grouping that is inferred rather
              than recorded.

    python reviewer_round5_v23.py <subcommand>

Writes ../stats_v23/*.csv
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
from rescore_v4 import iou_matrix                                  # noqa: E402
from reviewer_fixes_v15 import (SEEDS, VIABLE, NONVIABLE, gt, bb,   # noqa: E402
                                per_class_gt, viability_pct,
                                photo_id, boot)
from reviewer_round2_v18 import run                                 # noqa: E402

OUT = Path("../stats_v23")
GROUPS = Path("../stats_v18/slide_groups.csv")
METHODS = [("Proposed", "yolo", True, True),
           ("YOLOv11n", "yolo", False, False),
           ("Mask R-CNN", "maskrcnn", False, False),
           ("Faster R-CNN", "faster", False, False)]


def write(name, rows, header):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"\n  -> {OUT / name}")


def collect_viab():
    """Per-record signed viability error for every method, in one order."""
    keys, out = None, {}
    for label, tag, rs, mg in METHODS:
        e, ks = [], []
        for s in SEEDS:
            pred, gtc, _, _ = run(tag, s, rescore=rs, merge=mg)
            for stem in sorted(gtc):
                vp, vg = viability_pct(pred[stem]), viability_pct(gtc[stem])
                if np.isfinite(vp) and np.isfinite(vg):
                    e.append(vp - vg)
                    ks.append((s, stem))
        if keys is None:
            keys = ks
        elif ks != keys:
            raise SystemExit("  record order differs between methods; "
                             "the paired difference would be meaningless")
        out[label] = np.array(e, float)
    return out, keys


# --------------------------------------------------------------- 3.3 viabpair
def cmd_viabpair(a):
    print("  Paired difference in |viability error|, clustered on photographs.\n")
    E, keys = collect_viab()
    cl = defaultdict(list)
    for i, (s, stem) in enumerate(keys):
        cl[photo_id(stem) or f"__{stem}"].append(i)
    ref = np.abs(E["Proposed"])
    print(f"  {'baseline':<14}{'delta |bias|':>13}{'95% CI (clustered)':>24}"
          f"{'verdict':>16}")
    rows = []
    for label, *_ in METHODS[1:]:
        d = ref - np.abs(E[label])
        b = boot(d, cl, 5000, np.random.default_rng(0))
        lo, hi = np.percentile(b, [2.5, 97.5])
        v = ("proposed wins" if hi < 0 else
             "baseline wins" if lo > 0 else "not separable")
        print(f"  {label:<14}{d.mean():>+13.3f}"
              f"{f'[{lo:+.3f}, {hi:+.3f}]':>24}{v:>16}")
        rows.append([label, round(float(d.mean()), 4), round(float(lo), 4),
                     round(float(hi), 4), v])
    write("viability_paired.csv", rows,
          ["baseline", "delta_abs_viability_error", "ci_lo", "ci_hi", "verdict"])


# ------------------------------------------------------------------ 3.2 byday
def cmd_byday(a):
    day = {r["stem"]: datetime.fromisoformat(r["taken"]).date()
           for r in csv.DictReader(open(GROUPS, encoding="utf-8"))}
    err = {}
    for label, tag, rs, mg in METHODS[:2]:
        e = {}
        for s in SEEDS:
            pred, gtc, _, _ = run(tag, s, rescore=rs, merge=mg)
            for stem in gtc:
                e[(s, stem)] = abs((pred[stem][VIABLE] + pred[stem][NONVIABLE])
                                   - (gtc[stem][VIABLE] + gtc[stem][NONVIABLE]))
        err[label] = e
    by = defaultdict(list)
    for k in err["Proposed"]:
        d = day.get(k[1])
        if d is not None:
            by[d].append(k)
    print("  Is the margin stable across imaging days even when difficulty is "
          "not?\n")
    print(f"  {'day':<13}{'crops':>7}{'Proposed':>10}{'YOLOv11n':>10}"
          f"{'margin':>9}")
    rows = []
    for d in sorted(by):
        ks = by[d]
        p = np.mean([err["Proposed"][k] for k in ks])
        y = np.mean([err["YOLOv11n"][k] for k in ks])
        print(f"  {str(d):<13}{len(ks):>7}{p:>10.3f}{y:>10.3f}{p-y:>+9.3f}")
        rows.append([str(d), len(ks), round(float(p), 4), round(float(y), 4),
                     round(float(p - y), 4)])
    big = [r for r in rows if r[1] >= 40]
    m = [r[4] for r in big]
    print(f"\n  MAE across the two large days spans "
          f"{min(r[2] for r in big):.3f} to {max(r[2] for r in big):.3f} "
          f"({max(r[2] for r in big)-min(r[2] for r in big):.3f})")
    print(f"  the margin on those days is {m[0]:+.3f} and {m[1]:+.3f} "
          f"(spread {abs(m[0]-m[1]):.3f})")
    write("by_day_paired.csv", rows,
          ["day", "crops", "MAE_proposed", "MAE_yolov11n", "margin"])


# --------------------------------------------------------------- 3.1/3.8 edge
def cmd_boundary(a):
    print("  Grains clipped by the crop edge: class balance, recall, and the "
          "error of the images that hold them.\n")
    EDGE = 0.5
    tot = {VIABLE: 0, NONVIABLE: 0}
    edge = {VIABLE: 0, NONVIABLE: 0}
    for s in SEEDS[:1]:
        for sp in ("train", "val_segm", "test_segm"):
            p = f"{bb(s)}/coco/{sp}.json"
            g = json.load(open(p, encoding="utf-8"))
            wh = {i["id"]: (i["width"], i["height"]) for i in g["images"]}
            for an in g["annotations"]:
                if an.get("iscrowd", 0):
                    continue
                x, y, w, h = an["bbox"]
                W, H = wh[an["image_id"]]
                c = int(an["category_id"])
                tot[c] += 1
                if min(x, y, W - (x + w), H - (y + h)) < EDGE:
                    edge[c] += 1
    n_t, n_e = sum(tot.values()), sum(edge.values())
    print(f"  all grains       {n_t:>6}  viable {100*tot[VIABLE]/n_t:.1f}%")
    print(f"  clipped at edge  {n_e:>6}  viable {100*edge[VIABLE]/n_e:.1f}%"
          f"   ({100*n_e/n_t:.2f}% of grains)")
    delta = 100*edge[VIABLE]/n_e - 100*tot[VIABLE]/n_t
    print(f"  difference in viable share at the edge: {delta:+.1f} points\n")

    # recall on edge vs interior, and per-image error against edge share
    rec_rows, mae_rows = [], []
    for label, tag, rs, mg in METHODS[:2]:
        te = ti = ne = ni = 0
        share, aerr = [], []
        for s in SEEDS:
            pred, gtc, de, thr = run(tag, s, rescore=rs, merge=mg)
            g = json.load(open(gt(s, "test"), encoding="utf-8"))
            wh = {i["id"]: (i["width"], i["height"]) for i in g["images"]}
            stem = {i["id"]: Path(i["file_name"]).stem for i in g["images"]}
            G = defaultdict(list)
            for an in g["annotations"]:
                if an.get("iscrowd", 0):
                    continue
                x, y, w, h = an["bbox"]
                W, H = wh[an["image_id"]]
                G[an["image_id"]].append(
                    (an["bbox"],
                     min(x, y, W - (x + w), H - (y + h)) < EDGE))
            D = defaultdict(list)
            for d in de:
                if float(d.get("score", 0)) >= thr:
                    D[int(d["image_id"])].append(d["bbox"])
            for iid, gg in G.items():
                dd = D.get(iid, [])
                used = np.zeros(len(gg), bool)
                if dd:
                    M = iou_matrix(np.array(dd, float),
                                   np.array([q[0] for q in gg], float))
                    for i in range(len(dd)):
                        best, bj = 0.5, -1
                        for j in range(len(gg)):
                            if not used[j] and M[i, j] >= best:
                                best, bj = M[i, j], j
                        if bj >= 0:
                            used[bj] = True
                for j, (_, is_edge) in enumerate(gg):
                    if is_edge:
                        ne += 1; te += int(used[j])
                    else:
                        ni += 1; ti += int(used[j])
                k = stem[iid]
                share.append(sum(1 for _, e in gg if e) / max(len(gg), 1))
                aerr.append(abs((pred[k][VIABLE] + pred[k][NONVIABLE])
                                - (gtc[k][VIABLE] + gtc[k][NONVIABLE])))
        share, aerr = np.array(share), np.array(aerr)
        hi = share >= np.median(share[share > 0]) if (share > 0).any() else share > 1
        print(f"  {label:<14} recall  edge {te/max(ne,1):.4f} ({ne})   "
              f"interior {ti/max(ni,1):.4f} ({ni})   "
              f"gap {ti/max(ti+1e-9,1e-9)*0:+.0f}"
              f"{te/max(ne,1) - ti/max(ni,1):+.4f}")
        print(f"  {'':<14} MAE     images with many edge grains "
              f"{aerr[hi].mean():.3f}   few {aerr[~hi].mean():.3f}")
        rec_rows.append([label, round(te/max(ne,1), 4), ne,
                         round(ti/max(ni,1), 4), ni,
                         round(te/max(ne,1) - ti/max(ni,1), 4)])
        mae_rows.append([label, round(float(aerr[hi].mean()), 4),
                         round(float(aerr[~hi].mean()), 4)])
    write("boundary.csv",
          [["class_balance", "all_viable_pct", round(100*tot[VIABLE]/n_t, 2),
            "edge_viable_pct", round(100*edge[VIABLE]/n_e, 2),
            "edge_share_pct", round(100*n_e/n_t, 2)]]
          + [["recall"] + r for r in rec_rows]
          + [["mae_by_edge_share"] + r for r in mae_rows],
          ["kind", "a", "b", "c", "d", "e", "f"])


# --------------------------------------------------------------- 3.5 gapsens
def cmd_gapsens(a):
    rows_in = list(csv.DictReader(open(GROUPS, encoding="utf-8")))
    print("  Does the pooled viability bias depend on the gap that defines a "
          "slide?\n")
    print(f"  {'gap (s)':>8}{'slides':>8}{'crops/slide':>13}"
          f"{'Proposed bias':>15}{'YOLOv11n':>10}")
    rows = []
    for gap in (45.0, 60.0, 90.0, 120.0):
        by = defaultdict(list)
        for r in rows_in:
            by[datetime.fromisoformat(r["taken"]).date()].append(
                (datetime.fromisoformat(r["taken"]), r["stem"]))
        sl, n = {}, 0
        for d in sorted(by):
            prev = None
            for t, stem in sorted(by[d]):
                if prev is not None and (t - prev).total_seconds() > gap:
                    n += 1
                sl[stem] = n
                prev = t
            n += 1
        out = []
        for label, tag, rs, mg in METHODS[:2]:
            e = []
            for s in SEEDS:
                pred, gtc, _, _ = run(tag, s, rescore=rs, merge=mg)
                pool = defaultdict(lambda: [dict(), dict()])
                for stem in gtc:
                    k = sl.get(stem)
                    if k is None:
                        continue
                    p, gg = pool[k]
                    for c in (VIABLE, NONVIABLE):
                        p[c] = p.get(c, 0) + pred[stem][c]
                        gg[c] = gg.get(c, 0) + gtc[stem][c]
                for k, (p, gg) in pool.items():
                    vp, vg = viability_pct(p), viability_pct(gg)
                    if np.isfinite(vp) and np.isfinite(vg):
                        e.append(vp - vg)
            out.append(float(np.mean(e)))
        ns = len(set(sl.values()))
        print(f"  {int(gap):>8}{ns:>8}{len(sl)/ns:>13.2f}"
              f"{out[0]:>+15.2f}{out[1]:>+10.2f}")
        rows.append([int(gap), ns, round(len(sl)/ns, 2),
                     round(out[0], 3), round(out[1], 3)])
    write("gap_sensitivity.csv", rows,
          ["gap_s", "slides", "crops_per_slide", "bias_proposed", "bias_yolov11n"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n, f in (("viabpair", cmd_viabpair), ("byday", cmd_byday),
                 ("boundary", cmd_boundary), ("gapsens", cmd_gapsens)):
        sub.add_parser(n).set_defaults(fn=f)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
