# -*- coding: utf-8 -*-
"""
build_clean_v4.py -- stage 1 of the v4 data pipeline.

Turns the raw circle-annotation folder into ONE canonical, bug-free dataset,
then produces a reproducible stratified train/val/test split.

Fixes applied (every one of them was found by the audit, see AUDIT notes below):
  1. label vocabulary is collapsed to exactly {viable, non_viable}
        aviable      -> viable        (verified by pixel appearance, not guessed)
        non_aviable  -> non_viable
        "non viable" -> non_viable
  2. the 100 images captured at 4x resolution (~4781 px) are downsampled by 4
     so every image is at the same scale (~1195 px, grain radius ~13.5 px)
  3. cropped_IMG_C_225 is dropped: its annotation belongs to image 222
  4. images with no annotation file are dropped
  5. filenames containing smart quotes are normalised
  6. circles are kept as-is; clipping to the frame happens at rasterisation time

Output
  <out>/images/<stem>.png      canonical image, uint8 RGB
  <out>/annots/<stem>.json     canonical annotation (circles, canonical labels)
  <out>/splits.csv             stem,split,family,scale,w,h,viable,non_viable,total
  <out>/BUILD_REPORT.txt

Usage
  python build_clean_v4.py <raw_dir> --out <out_dir> --seed 42
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

# --------------------------------------------------------------------------- #
# configuration                                                               #
# --------------------------------------------------------------------------- #

LABEL_MAP = {
    "viable": "viable",
    "aviable": "viable",
    "non_viable": "non_viable",
    "non viable": "non_viable",
    "non_aviable": "non_viable",
    "nonviable": "non_viable",
    "non-viable": "non_viable",
}

CLASSES = ["viable", "non_viable"]

# images wider than this are treated as the 4x-resolution capture set
BIG_WIDTH = 2000
BIG_DOWNSCALE = 0.25

# annotations known to be wrong -- see the audit; kept explicit so the reason
# is visible in the code rather than hidden in a data file
DROP_STEMS = {
    "cropped_IMG_C_225": "annotation belongs to cropped_IMG_C_222 "
                         "(imagePath and embedded imageData both point at 222)",
}

IMG_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


# --------------------------------------------------------------------------- #
# helpers                                                                     #
# --------------------------------------------------------------------------- #

def norm_stem(s: str) -> str:
    """Collapse smart quotes / repeated underscores so .jpg and .json pair up."""
    s = unicodedata.normalize("NFKC", s)
    for ch in "‘’“”'\"":
        s = s.replace(ch, "_")
    return re.sub(r"_+", "_", s)


def family_of(stem: str) -> str:
    """Acquisition family. These differ a lot in contrast, so the split is
    stratified on them -- a purely random split can starve one family."""
    if re.match(r"^IMG_\d+_g\d+$", stem):
        return "A_img_g"
    if stem.startswith("cropped_IMG_C_"):
        return "B_cropped_c"
    return "C_hires"


def circle_radius(points) -> float:
    (cx, cy), (ex, ey) = points
    return float(np.hypot(ex - cx, ey - cy))


# --------------------------------------------------------------------------- #
# stage 1a -- clean                                                           #
# --------------------------------------------------------------------------- #

def clean(raw_dir: Path, out_dir: Path, report: list, resume: bool = True) -> list[dict]:
    imgs, jsons = defaultdict(list), defaultdict(list)
    for p in sorted(raw_dir.iterdir()):
        if p.suffix.lower() in IMG_EXTS:
            imgs[norm_stem(p.stem)].append(p)
        elif p.suffix.lower() == ".json":
            jsons[norm_stem(p.stem)].append(p)

    def say(msg=""):
        print(msg)
        report.append(msg)

    say("=" * 78)
    say("STAGE 1  CLEAN")
    say("=" * 78)
    say(f"raw images : {sum(len(v) for v in imgs.values())}")
    say(f"raw jsons  : {sum(len(v) for v in jsons.values())}")

    no_json = sorted(set(imgs) - set(jsons))
    no_img = sorted(set(jsons) - set(imgs))
    say(f"dropped, image without annotation : {len(no_json)}  {[imgs[k][0].name for k in no_json]}")
    say(f"dropped, annotation without image : {len(no_img)}  {[jsons[k][0].name for k in no_img]}")

    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "annots").mkdir(parents=True, exist_ok=True)

    label_before, label_after = Counter(), Counter()
    n_down = n_renamed = n_skipped = 0
    dropped_bad = []
    recs = []

    for stem in sorted(set(imgs) & set(jsons)):
        if stem in DROP_STEMS:
            dropped_bad.append((stem, DROP_STEMS[stem]))
            continue

        ip, jp = imgs[stem][0], jsons[stem][0]
        if jp.stem != stem or ip.stem != stem:
            n_renamed += 1

        # ---- resume: this image was already converted on an earlier run ----
        op, oj = out_dir / "images" / f"{stem}.png", out_dir / "annots" / f"{stem}.json"
        if resume and op.exists() and oj.exists():
            try:
                od = json.loads(oj.read_text(encoding="utf-8"))
                sh = od["shapes"]
                nv = sum(1 for s in sh if s["label"] == "viable")
                for s in sh:
                    label_after[s["label"]] += 1
                if od["scale_applied"] != 1.0:
                    n_down += 1
                recs.append(dict(stem=stem, family=family_of(stem),
                                 scale=od["scale_applied"], w=od["width"],
                                 h=od["height"], viable=nv,
                                 non_viable=len(sh) - nv, total=len(sh),
                                 med_r=float(np.median([s["r"] for s in sh]))))
                n_skipped += 1
                continue
            except Exception:
                pass    # corrupt leftover, fall through and rebuild it

        d = json.loads(jp.read_text(encoding="utf-8"))
        bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        if bgr is None:
            dropped_bad.append((stem, "image failed to decode"))
            continue
        h, w = bgr.shape[:2]

        scale = BIG_DOWNSCALE if w > BIG_WIDTH else 1.0
        if scale != 1.0:
            n_down += 1
            new_w, new_h = int(round(w * scale)), int(round(h * scale))
            # INTER_AREA is the correct filter for downsampling: it averages the
            # pixels that collapse together instead of point-sampling them
            bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
            sx, sy = new_w / w, new_h / h
            w, h = new_w, new_h
        else:
            sx = sy = 1.0

        shapes, n_unknown = [], 0
        for s in d.get("shapes", []):
            raw_lab = s.get("label")
            label_before[raw_lab] += 1
            lab = LABEL_MAP.get(str(raw_lab).strip().lower())
            if lab is None:
                n_unknown += 1
                continue
            label_after[lab] += 1
            pts = s.get("points", [])
            if s.get("shape_type") != "circle" or len(pts) != 2:
                n_unknown += 1
                label_after[lab] -= 1
                continue
            (cx, cy), (ex, ey) = pts
            r = circle_radius(pts) * ((sx + sy) / 2)
            shapes.append({"label": lab, "shape_type": "circle",
                           "cx": round(cx * sx, 3), "cy": round(cy * sy, 3),
                           "r": round(r, 3)})
        if n_unknown:
            say(f"  [warn] {stem}: skipped {n_unknown} shape(s) with an "
                f"unrecognised label or geometry")
        if not shapes:
            dropped_bad.append((stem, "no usable shapes after cleaning"))
            continue

        cv2.imwrite(str(out_dir / "images" / f"{stem}.png"), bgr,
                    [cv2.IMWRITE_PNG_COMPRESSION, 1])
        nv = sum(1 for s in shapes if s["label"] == "viable")
        nn = len(shapes) - nv
        (out_dir / "annots" / f"{stem}.json").write_text(
            json.dumps({"stem": stem, "width": w, "height": h,
                        "scale_applied": scale, "source_image": ip.name,
                        "source_annot": jp.name, "shapes": shapes},
                       ensure_ascii=False, indent=1), encoding="utf-8")

        recs.append(dict(stem=stem, family=family_of(stem), scale=scale,
                         w=w, h=h, viable=nv, non_viable=nn, total=len(shapes),
                         med_r=float(np.median([s["r"] for s in shapes]))))

    say(f"dropped, known-bad annotation     : {len(dropped_bad)}")
    for s, why in dropped_bad:
        say(f"    {s}: {why}")
    say(f"filenames normalised (smart quotes): {n_renamed}")
    say(f"images downsampled by {BIG_DOWNSCALE} : {n_down}")
    if n_skipped:
        say(f"reused from a previous run (resume): {n_skipped}")
    say("")
    say(f"labels BEFORE : {dict(label_before)}")
    say(f"labels AFTER  : {dict(label_after)}")
    say(f"kept images   : {len(recs)}   grains: {sum(r['total'] for r in recs)}")

    med = np.array([r["med_r"] for r in recs])
    say(f"median grain radius across images: mean={med.mean():.2f} "
        f"p5={np.percentile(med,5):.2f} p95={np.percentile(med,95):.2f}  "
        f"(should now be one tight population)")
    for fam in sorted({r["family"] for r in recs}):
        sub = [r for r in recs if r["family"] == fam]
        say(f"    {fam:<12} n={len(sub):>4}  median r="
            f"{np.median([r['med_r'] for r in sub]):.2f}  "
            f"median w={np.median([r['w'] for r in sub]):.0f}")
    return recs


# --------------------------------------------------------------------------- #
# stage 1b -- split                                                           #
# --------------------------------------------------------------------------- #

def make_split(recs, seed, ratios, report):
    from sklearn.model_selection import train_test_split

    def say(msg=""):
        print(msg)
        report.append(msg)

    tr_p, va_p, te_p = ratios
    say("")
    say("=" * 78)
    say(f"STAGE 2  SPLIT   {tr_p:.0%} / {va_p:.0%} / {te_p:.0%}   random_state={seed}")
    say("=" * 78)

    # Stratify on acquisition family x non-viable-ratio tercile computed WITHIN
    # the family. Family matters because contrast differs a lot between them;
    # the viability tercile matters because non_viable is the minority class and
    # a random split can easily hand one split an unrepresentative mix.
    for fam in {r["family"] for r in recs}:
        sub = [r for r in recs if r["family"] == fam]
        ratio = np.array([r["non_viable"] / max(r["total"], 1) for r in sub])
        q1, q2 = np.percentile(ratio, [33.33, 66.67])
        for r, x in zip(sub, ratio):
            r["nv_bin"] = 0 if x <= q1 else (1 if x <= q2 else 2)
    for r in recs:
        r["stratum"] = f"{r['family']}|{r['nv_bin']}"

    # Guard: sklearn needs at least 2 members per stratum at every split step.
    counts = Counter(r["stratum"] for r in recs)
    small = [k for k, v in counts.items() if v < 4]
    for k in small:                       # merge tiny strata into their family
        for r in recs:
            if r["stratum"] == k:
                r["stratum"] = r["family"]
    if small:
        say(f"merged {len(small)} stratum(s) with <4 images into their family: {small}")

    stems = np.array([r["stem"] for r in recs])
    strat = np.array([r["stratum"] for r in recs])

    # two stage: carve out test first, then split the remainder into train/val
    tr_va_idx, te_idx = train_test_split(
        np.arange(len(recs)), test_size=te_p, random_state=seed, stratify=strat)
    val_share = va_p / (tr_p + va_p)
    tr_idx, va_idx = train_test_split(
        tr_va_idx, test_size=val_share, random_state=seed, stratify=strat[tr_va_idx])

    assign = {}
    for i in tr_idx:
        assign[stems[i]] = "train"
    for i in va_idx:
        assign[stems[i]] = "val"
    for i in te_idx:
        assign[stems[i]] = "test"
    for r in recs:
        r["split"] = assign[r["stem"]]

    say(f"train {len(tr_idx)}   val {len(va_idx)}   test {len(te_idx)}")
    say("")
    say(f"{'split':<8}{'n':>5}{'grains':>9}{'viable':>9}{'non_viable':>12}"
        f"{'%non_v':>9}{'grains/img':>12}")
    for sp in ("train", "val", "test"):
        sub = [r for r in recs if r["split"] == sp]
        g = sum(r["total"] for r in sub)
        v = sum(r["viable"] for r in sub)
        n = sum(r["non_viable"] for r in sub)
        say(f"{sp:<8}{len(sub):>5}{g:>9}{v:>9}{n:>12}{100*n/max(g,1):>8.1f}%"
            f"{g/max(len(sub),1):>12.1f}")

    say("")
    say("family balance across splits (this is what the stratification protects):")
    fams = sorted({r["family"] for r in recs})
    say(f"{'split':<8}" + "".join(f"{f:>14}" for f in fams))
    for sp in ("train", "val", "test"):
        sub = [r for r in recs if r["split"] == sp]
        row = f"{sp:<8}"
        for f in fams:
            k = sum(1 for r in sub if r["family"] == f)
            row += f"{k:>8} ({100*k/max(len(sub),1):>3.0f}%)"
        say(row)
    return recs


# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", default="0.70,0.15,0.15")
    ap.add_argument("--no-resume", action="store_true",
                    help="rebuild every image even if it already exists")
    a = ap.parse_args()

    ratios = tuple(float(x) for x in a.ratios.split(","))
    assert abs(sum(ratios) - 1.0) < 1e-6, "ratios must sum to 1"

    raw, out = Path(a.raw_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report: list[str] = []

    recs = clean(raw, out, report, resume=not a.no_resume)
    recs = make_split(recs, a.seed, ratios, report)

    import csv
    cols = ["stem", "split", "family", "stratum", "scale", "w", "h",
            "viable", "non_viable", "total", "med_r"]
    with open(out / "splits.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(sorted(recs, key=lambda r: (r["split"], r["stem"])))

    hdr = (f"build_clean_v4  seed={a.seed}  ratios={a.ratios}\n"
           f"raw={raw}\nout={out}\n")
    (out / "BUILD_REPORT.txt").write_text(hdr + "\n".join(report), encoding="utf-8")
    print(f"\n-> {out/'splits.csv'}")
    print(f"-> {out/'BUILD_REPORT.txt'}")


if __name__ == "__main__":
    main()
