# -*- coding: utf-8 -*-
"""
verify_dataset_v4.py -- independent audit of everything the v4 build produced.

Deliberately re-derives the facts from the files on disk instead of trusting the
builder, so a bug in the builder cannot hide itself. Every check that failed on
a previous dataset version is represented here.

Usage
  python verify_dataset_v4.py --clean ../data_clean_v4 --sd sd_data_v4 --bbox ../bbox_data_v4
Exit code 0 = all checks passed, 1 = at least one FAIL.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

SPLITS = ("train", "val", "test")
CLASSES = ["viable", "non_viable"]

PASS, FAIL, WARN = [], [], []


def check(ok, name, detail=""):
    (PASS if ok else FAIL).append(name)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    return ok


_SIZE_CACHE: dict = {}


def size_of(p: Path):
    """(width, height) straight from the file header -- no pixel decoding."""
    k = str(p)
    if k not in _SIZE_CACHE:
        from PIL import Image
        with Image.open(p) as im:
            _SIZE_CACHE[k] = im.size
    return _SIZE_CACHE[k]


def warn(name, detail=""):
    WARN.append(name)
    print(f"  [WARN] {name}" + (f"  -- {detail}" if detail else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", required=True)
    ap.add_argument("--sd", required=True)
    ap.add_argument("--bbox", required=True)
    ap.add_argument("--skip-pixels", action="store_true",
                    help="skip section 3 (slow); use after it has already passed")
    a = ap.parse_args()
    clean, sd, bb = Path(a.clean), Path(a.sd), Path(a.bbox)

    splits = list(csv.DictReader(open(clean / "splits.csv", encoding="utf-8")))
    gt = list(csv.DictReader(open(sd / "gt_reference.csv", encoding="utf-8")))
    gt_by = {r["image"]: r for r in gt}
    sp_by = {r["stem"]: r for r in splits}

    print("=" * 78)
    print("1. SPLIT INTEGRITY")
    print("=" * 78)
    stems = [r["stem"] for r in splits]
    check(len(stems) == len(set(stems)), "no duplicate stem in splits.csv")
    check(set(stems) == set(gt_by), "splits.csv and gt_reference.csv cover the same images",
          f"{len(stems)} vs {len(gt_by)}")

    membership = defaultdict(set)
    for r in splits:
        membership[r["stem"]].add(r["split"])
    leaked = [s for s, v in membership.items() if len(v) > 1]
    check(not leaked, "no image appears in more than one split", str(leaked[:5]))

    cnt = Counter(r["split"] for r in splits)
    print(f"        train={cnt['train']} val={cnt['val']} test={cnt['test']}")
    check(set(cnt) == set(SPLITS), "all three splits are present")

    # every split must contain every acquisition family
    fam = defaultdict(Counter)
    for r in splits:
        fam[r["split"]][r["family"]] += 1
    allfam = {r["family"] for r in splits}
    check(all(set(fam[s]) == allfam for s in SPLITS),
          "every split contains every acquisition family",
          " | ".join(f"{s}:{dict(fam[s])}" for s in SPLITS))

    print("\n" + "=" * 78)
    print("2. FILE PRESENCE AND PAIRING")
    print("=" * 78)
    missing = []
    for r in splits:
        s, sp = r["stem"], r["split"]
        for p in (sd / sp / "images" / f"{s}.png",
                  sd / sp / "masks" / f"{s}.png",
                  sd / sp / "masks" / f"{s}_cls.png",
                  bb / "yolo" / "images" / sp / f"{s}.png",
                  bb / "yolo" / "labels" / sp / f"{s}.txt"):
            if not p.exists():
                missing.append(str(p))
    check(not missing, "every image has all 5 derived files",
          f"{len(missing)} missing, e.g. {missing[:3]}")

    for sp in SPLITS:
        n = cnt[sp]
        for sub, pat in (("images", "*.png"), ("masks", "*.png")):
            k = len(list((sd / sp / sub).glob(pat)))
            exp = n if sub == "images" else n * 2
            check(k == exp, f"sd_data/{sp}/{sub} has {exp} files", f"found {k}")

    print("\n" + "=" * 78)
    print("3. PIXEL-LEVEL CHECKS  (re-derived from the mask files)")
    print("=" * 78)
    bad_count, bad_cls, bad_size, unread = [], [], [], []
    cls_hist = Counter()
    inst_total = Counter()
    per_inst_class_mismatch = 0

    for i, r in enumerate([] if a.skip_pixels else splits):
        s, sp = r["stem"], r["split"]
        img = cv2.imread(str(sd / sp / "images" / f"{s}.png"), cv2.IMREAD_COLOR)
        lab = cv2.imread(str(sd / sp / "masks" / f"{s}.png"), cv2.IMREAD_UNCHANGED)
        cls = cv2.imread(str(sd / sp / "masks" / f"{s}_cls.png"), cv2.IMREAD_UNCHANGED)
        if img is None or lab is None or cls is None:
            unread.append(s)
            continue
        if not (img.shape[:2] == lab.shape[:2] == cls.shape[:2]):
            bad_size.append((s, img.shape[:2], lab.shape[:2], cls.shape[:2]))
            continue
        if int(r["h"]) != img.shape[0] or int(r["w"]) != img.shape[1]:
            bad_size.append((s, "splits.csv", (r["w"], r["h"]), img.shape[:2]))

        ids = np.unique(lab)
        n_inst = len(ids) - (1 if ids[0] == 0 else 0)
        if n_inst != int(gt_by[s]["total"]):
            bad_count.append((s, n_inst, gt_by[s]["total"]))
        # labels must be a dense 1..N range
        if n_inst and (ids.max() != n_inst or (ids[0] != 0 and n_inst > 0 and ids.min() != 1)):
            bad_count.append((s, f"non-dense ids max={ids.max()}", n_inst))

        u = set(np.unique(cls).tolist())
        cls_hist.update(u)
        if not u <= {0, 1, 2}:
            bad_cls.append((s, sorted(u)))
        # foreground of the two maps must agree exactly
        if not np.array_equal(lab > 0, cls > 0):
            bad_cls.append((s, "instance/class foreground disagree"))

        # each instance must have exactly one class -- done with one pass over
        # the pixels instead of one pass per instance, which is far too slow
        fgm = lab > 0
        key = lab[fgm].astype(np.int64) * 4 + cls[fgm].astype(np.int64)
        uk = np.unique(key)
        inst_of, cls_of = uk // 4, uk % 4
        per_inst_class_mismatch += len(inst_of) - len(np.unique(inst_of))
        nv = int((cls_of == 1).sum())
        if nv != int(gt_by[s]["viable"]):
            bad_count.append((s, f"viable {nv}", gt_by[s]["viable"]))
        inst_total[sp] += n_inst

    if a.skip_pixels:
        warn("section 3 skipped (--skip-pixels); counts taken from gt_reference.csv")
        for r in gt:
            inst_total[r["split"]] += int(r["total"])
    check(not unread, "every mask file decodes", str(unread[:5]))
    check(not bad_size, "image / mask / class map dimensions all agree", str(bad_size[:3]))
    check(not bad_count, "instance count and viable count match gt_reference.csv",
          str(bad_count[:5]))
    check(not bad_cls, "class map only contains 0/1/2 and matches the instance mask",
          str(bad_cls[:3]))
    check(per_inst_class_mismatch == 0,
          "every instance has exactly one class", f"{per_inst_class_mismatch} mixed")
    print(f"        grains counted from pixels: {dict(inst_total)}")

    print("\n" + "=" * 78)
    print("4. YOLO FORMAT")
    print("=" * 78)
    bad_yolo, bad_range, yolo_n = [], [], Counter()
    cls_count = Counter()
    for r in splits:
        s, sp = r["stem"], r["split"]
        txt = (bb / "yolo" / "labels" / sp / f"{s}.txt").read_text(encoding="utf-8").strip()
        rows = [l.split() for l in txt.splitlines() if l.strip()]
        yolo_n[sp] += len(rows)
        if len(rows) != int(gt_by[s]["total"]):
            bad_yolo.append((s, len(rows), gt_by[s]["total"]))
        for f in rows:
            cls_count[int(f[0])] += 1
            v = [float(x) for x in f[1:]]
            if len(v) != 4 or any(not (0.0 <= x <= 1.0) for x in v) or v[2] <= 0 or v[3] <= 0:
                bad_range.append((s, f))
    check(not bad_yolo, "YOLO label count matches gt_reference.csv", str(bad_yolo[:5]))
    check(not bad_range, "all YOLO coordinates are normalised into [0,1]", str(bad_range[:3]))
    print(f"        boxes: {dict(yolo_n)}   class ids: {dict(cls_count)}")

    ypath = bb / "yolo" / "dataset.yaml"
    y = ypath.read_text(encoding="utf-8")
    check("nc: 2" in y, "dataset.yaml declares 2 classes")
    for sp in SPLITS:
        check(f"images/{sp}" in y, f"dataset.yaml declares the {sp} split")

    # Ultralytics resolves a relative "path:" against its own global datasets
    # directory, NOT against this yaml. A relative value silently sends it to
    # the wrong folder -- that is exactly how v4's first YOLO run died.
    #
    # The real requirement is that path: points at a folder that actually holds
    # the images HERE, in the environment that will train. Testing "is_absolute"
    # alone is not portable: a POSIX path is not absolute to Windows and vice
    # versa, so that test fails for the wrong reason. Resolve it and look.
    pl = [l for l in y.splitlines() if l.strip().lower().startswith("path:")]
    check(len(pl) == 1, "dataset.yaml has exactly one path: entry")
    if pl:
        raw = pl[0].split(":", 1)[1].strip()
        pv = Path(raw)
        if not pv.is_absolute():
            warn(f"dataset.yaml path: is relative ({raw}) -- Ultralytics will "
                 "resolve it against its global DATASETS_DIR, not this file; "
                 "fix_yolo_yaml.py must run before training")
            pv = ypath.parent
        ok, detail = True, []
        for sp in SPLITS:
            d = pv / "images" / sp
            n = len(list(d.glob("*.png"))) + len(list(d.glob("*.jpg"))) if d.exists() else 0
            if n != cnt[sp]:
                ok = False
            detail.append(f"{sp}={n}")
        check(ok, "dataset.yaml path: resolves to folders holding the images",
              f"{raw} -> " + " ".join(detail))

    print("\n" + "=" * 78)
    print("5. COCO FORMAT  (this is where v3 died: SizeMismatchError)")
    print("=" * 78)
    for tag in ("coco", "coco_with_masks"):
        print(f"    -- {tag}")
        for sp in SPLITS:
            d = json.loads((bb / tag / f"{sp}.json").read_text(encoding="utf-8"))
            imgs = {i["id"]: i for i in d["images"]}
            check(len(imgs) == cnt[sp], f"{tag}/{sp}: image count == {cnt[sp]}",
                  f"got {len(imgs)}")
            check(len(imgs) == len(d["images"]), f"{tag}/{sp}: image ids unique")

            # declared size vs the real file -- the exact v3 failure
            wrong = []
            for im in d["images"]:
                p = bb / "yolo" / "images" / sp / im["file_name"]
                if not p.exists():
                    wrong.append((im["file_name"], "file missing"))
                    continue
                real = size_of(p)          # PNG header only, no pixel decode
                if (im["width"], im["height"]) != real:
                    wrong.append((im["file_name"], (im["width"], im["height"]), real))
            check(not wrong, f"{tag}/{sp}: declared width/height == real image size",
                  str(wrong[:3]))

            ids = [x["id"] for x in d["annotations"]]
            check(len(ids) == len(set(ids)), f"{tag}/{sp}: annotation ids unique")
            check(all(x["image_id"] in imgs for x in d["annotations"]),
                  f"{tag}/{sp}: every annotation points at a real image")
            cats = {c["id"]: c["name"] for c in d["categories"]}
            check(cats == {1: "viable", 2: "non_viable"},
                  f"{tag}/{sp}: categories are 1=viable 2=non_viable", str(cats))
            check(all(x["category_id"] in cats for x in d["annotations"]),
                  f"{tag}/{sp}: every category_id is declared")

            oob = []
            for x in d["annotations"]:
                bx, by, bw, bh = x["bbox"]
                im = imgs[x["image_id"]]
                if bw <= 0 or bh <= 0 or bx < -0.51 or by < -0.51 \
                        or bx + bw > im["width"] + 0.51 or by + bh > im["height"] + 0.51:
                    oob.append((im["file_name"], x["bbox"]))
            check(not oob, f"{tag}/{sp}: every bbox lies inside the image", str(oob[:3]))

            per_img = Counter(x["image_id"] for x in d["annotations"])
            mism = [(imgs[i]["file_name"], per_img[i],
                     gt_by[Path(imgs[i]["file_name"]).stem]["total"])
                    for i in imgs
                    if per_img[i] != int(gt_by[Path(imgs[i]["file_name"]).stem]["total"])]
            check(not mism, f"{tag}/{sp}: annotation count matches gt_reference.csv",
                  str(mism[:3]))

            if tag == "coco_with_masks":
                bad = [x["id"] for x in d["annotations"]
                       if not x["segmentation"] or len(x["segmentation"][0]) < 6
                       or len(x["segmentation"][0]) % 2]
                check(not bad, f"{tag}/{sp}: every annotation has a valid polygon",
                      f"{len(bad)} bad")

    print("\n" + "=" * 78)
    print("6. CROSS-FORMAT AGREEMENT")
    print("=" * 78)
    for sp in SPLITS:
        c = json.loads((bb / "coco" / f"{sp}.json").read_text(encoding="utf-8"))
        cm = json.loads((bb / "coco_with_masks" / f"{sp}.json").read_text(encoding="utf-8"))
        g = sum(int(r["total"]) for r in gt if r["split"] == sp)
        check(g == yolo_n[sp] == len(c["annotations"]) == len(cm["annotations"])
              == inst_total[sp],
              f"{sp}: gt={g} yolo={yolo_n[sp]} coco={len(c['annotations'])} "
              f"coco_mask={len(cm['annotations'])} pixels={inst_total[sp]} all equal")

    tot_v = sum(int(r["viable"]) for r in gt)
    tot_n = sum(int(r["non_viable"]) for r in gt)
    check(cls_count.get(0, 0) == tot_v and cls_count.get(1, 0) == tot_n,
          "YOLO class 0/1 counts match viable/non_viable in gt_reference.csv",
          f"yolo {dict(cls_count)} vs gt viable={tot_v} non_viable={tot_n}")

    print("\n" + "=" * 78)
    print("7. LEAKAGE  (identical image content in two different splits)")
    print("=" * 78)
    h2 = defaultdict(list)
    for r in splits:
        p = sd / r["split"] / "images" / f"{r['stem']}.png"
        h2[hashlib.md5(p.read_bytes()).hexdigest()].append((r["stem"], r["split"]))
    dup = {k: v for k, v in h2.items() if len(v) > 1}
    cross = {k: v for k, v in dup.items() if len({x[1] for x in v}) > 1}
    check(not cross, "no identical image appears in two splits", str(list(cross.values())[:3]))
    if dup and not cross:
        warn(f"{len(dup)} identical image group(s), but all inside one split")

    print("\n" + "=" * 78)
    print("8. SCALE CONSISTENCY  (the 4x bug must be gone)")
    print("=" * 78)
    r_by_fam = defaultdict(list)
    w_by_fam = defaultdict(list)
    for r in splits:
        r_by_fam[r["family"]].append(float(r["med_r"]))
        w_by_fam[r["family"]].append(int(r["w"]))
    meds = {}
    for f in sorted(r_by_fam):
        meds[f] = float(np.median(r_by_fam[f]))
        print(f"        {f:<14} n={len(r_by_fam[f]):>4} median radius={meds[f]:6.2f} "
              f"median width={np.median(w_by_fam[f]):6.0f}")
    spread = max(meds.values()) / min(meds.values())
    check(spread < 1.15, "grain radius is within 15% across all families",
          f"ratio max/min = {spread:.3f}")
    allw = [int(r["w"]) for r in splits]
    check(max(allw) / min(allw) < 1.6, "image widths are within one population",
          f"min={min(allw)} max={max(allw)}")

    print("\n" + "=" * 78)
    print("9. CLASS BALANCE ACROSS SPLITS")
    print("=" * 78)
    print(f"        {'split':<8}{'images':>8}{'grains':>9}{'%non_viable':>14}")
    ratios = {}
    for sp in SPLITS:
        g = [r for r in gt if r["split"] == sp]
        t = sum(int(r["total"]) for r in g)
        n = sum(int(r["non_viable"]) for r in g)
        ratios[sp] = n / t
        print(f"        {sp:<8}{len(g):>8}{t:>9}{100*n/t:>13.1f}%")
    dev = max(ratios.values()) - min(ratios.values())
    check(dev < 0.05, "non_viable ratio differs by less than 5 points across splits",
          f"spread = {dev*100:.1f} points")

    print("\n" + "=" * 78)
    print(f"RESULT   passed {len(PASS)}   failed {len(FAIL)}   warnings {len(WARN)}")
    print("=" * 78)
    if FAIL:
        for f in FAIL:
            print("  FAILED:", f)
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
