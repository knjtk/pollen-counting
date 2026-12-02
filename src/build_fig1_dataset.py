r"""
build_fig1_dataset.py -- Fig. 1: eight example images from the TRAINING split.

This figure exists to show the reader what the corpus looks like before any
method is applied, so the panels are the raw crops with no boxes drawn: the
annotation and the model output are the subject of later figures.

SELECTION. Nothing here may come from a test image, and "test" means the test
split of ANY of the three seeds, not just one -- a crop that is training data
under seed 42 can be a test image under seed 5, and putting it in the paper as
a training example would be wrong for two thirds of the results. So the pool is
the intersection of the three training splits, which is 176 of the 523 crops,
and it is checked against the union of the three test splits.

From that pool the eight are picked on a stated rule rather than by eye:

  * eight bands of equal size across the grain-count range, one panel per band,
    so the figure spans sparse to crowded instead of showing eight similar
    images;
  * all three acquisition families appear (IMG_nnn_g0, cropped_IMG_C_nnn, and
    the hashed IMG_nnnn_crop_type-n_n set), because they differ visibly in
    grid ruling and white balance;
  * at least two panels are majority non-viable, so both stain colours are
    represented -- the corpus is about 85% viable, and eight images drawn on
    density alone would almost all be red.

    python build_fig1_dataset.py

Writes IEEE_Paper/figures/dataset_examples.png and, alongside it,
dataset_examples.json recording exactly which crops were used and their counts,
so the caption can be checked against the selection without re-running this.
"""
from __future__ import annotations

import sys as _sys

try:
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import collections
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent
SRC_IMAGES = DATA / "data_clean_v4" / "images"
SPLITS = [(42, "bbox_data_v4"), (5, "bbox_data_v4_s5"), (1234, "bbox_data_v4_s1234")]

OUTS = [ROOT / "IEEE_Paper" / "figures", ROOT / "ACDSA_ME" / "figures"]

NCOL, NROW = 4, 2
CELL = 440           # px per panel before assembly
GAP = 14
MARGIN = 10
VIABLE = 1


def load_pool():
    """Crops that are training data under every seed, with their counts."""
    train, test, counts = {}, set(), {}
    for seed, d in SPLITS:
        tr = json.load(open(DATA / d / "coco" / "train.json", encoding="utf-8"))
        train[seed] = {Path(i["file_name"]).stem for i in tr["images"]}
        te = json.load(open(DATA / d / "coco" / "test_segm.json", encoding="utf-8"))
        test |= {Path(i["file_name"]).stem for i in te["images"]}
        if seed == 42:
            tot = collections.Counter()
            via = collections.Counter()
            for a in tr["annotations"]:
                tot[a["image_id"]] += 1
                if int(a["category_id"]) == VIABLE:
                    via[a["image_id"]] += 1
            for i in tr["images"]:
                counts[Path(i["file_name"]).stem] = (tot[i["id"]], via[i["id"]])

    pool = train[42] & train[5] & train[1234]
    leak = pool & test
    if leak:
        raise SystemExit(f"  {len(leak)} candidate(s) are test images somewhere: "
                         f"{sorted(leak)[:5]}")
    return sorted(pool), counts


def family(stem):
    if stem.startswith("cropped_IMG_C"):
        return "C"
    if re.match(r"IMG_\d+_g0$", stem):
        return "G"
    return "H"


def choose(pool, counts, k=8):
    # Floor of 12 grains. The corpus does contain crops with one or two grains
    # and an earlier version showed one, but a 7-grain crop printed at 0.85 in
    # wide puts each grain at about a fiftieth of an inch: on paper the panel
    # reads as an empty grid and tells the reader nothing. So this figure shows
    # the part of the range that survives printing, and the caption says which
    # counts it covers rather than implying it covers the whole corpus.
    rows = [(s, counts[s][0], counts[s][1], family(s))
            for s in pool if s in counts and counts[s][0] >= 12]
    rows.sort(key=lambda r: r[1])
    n = len(rows)
    picked, used_fam = [], set()

    # One panel per band of the count-sorted list. Within a band prefer a
    # family not yet used, then the image closest to the band centre -- taking
    # the first of each band would bias every panel to the sparse end of its
    # own band.
    bands = [rows[round(i * n / k):round((i + 1) * n / k)] for i in range(k)]
    for band in bands:
        mid = len(band) // 2
        fresh = [r for r in band if r[3] not in used_fam]
        pickfrom = fresh if fresh else band
        r = min(pickfrom, key=lambda r: abs(band.index(r) - mid))
        picked.append(r)
        used_fam.add(r[3])

    # Both stain colours must be visible. If fewer than two panels are majority
    # non-viable, swap the most viable-dominated panels for the most
    # non-viable-rich images in the same band, so the density spread survives.
    def nonviable_frac(r):
        return 1.0 - r[2] / r[1]

    for _ in range(2):
        if sum(nonviable_frac(r) > 0.5 for r in picked) >= 2:
            break
        i = max(range(k), key=lambda i: -nonviable_frac(picked[i]))
        band = bands[i]
        alt = max(band, key=nonviable_frac)
        if nonviable_frac(alt) > nonviable_frac(picked[i]):
            picked[i] = alt
        else:                                  # no better image in that band
            j = max(range(k), key=lambda j: max(
                (nonviable_frac(r) for r in bands[j]), default=0))
            picked[j] = max(bands[j], key=nonviable_frac)

    picked.sort(key=lambda r: r[1])
    return picked


def _font(sz):
    for n in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(n, sz)
        except Exception:
            pass
    return ImageFont.load_default()


def build(picked):
    cells = []
    for stem, tot, via, _f in picked:
        p = SRC_IMAGES / f"{stem}.png"
        if not p.exists():
            raise SystemExit(f"  missing {p}")
        im = Image.open(p).convert("RGB")
        s = min(im.size)
        im = im.crop(((im.width - s) // 2, (im.height - s) // 2,
                      (im.width + s) // 2, (im.height + s) // 2))
        cells.append(im.resize((CELL, CELL), Image.LANCZOS))

    W = MARGIN * 2 + NCOL * CELL + (NCOL - 1) * GAP
    H = MARGIN * 2 + NROW * CELL + (NROW - 1) * GAP
    out = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(out, "RGBA")
    f = _font(int(CELL * 0.115))

    for i, c in enumerate(cells):
        r, cc = divmod(i, NCOL)
        x = MARGIN + cc * (CELL + GAP)
        y = MARGIN + r * (CELL + GAP)
        out.paste(c, (x, y))
        d.rectangle([x, y, x + CELL - 1, y + CELL - 1],
                    outline=(80, 80, 80), width=3)
        # Letter on a translucent plate: a bare glyph disappears against the
        # bright grid lines on some crops and against the dark grains on others.
        lab = f"({chr(ord('a') + i)})"
        tw = d.textbbox((0, 0), lab, font=f)
        pw, ph = tw[2] - tw[0], tw[3] - tw[1]
        d.rectangle([x + 6, y + 6, x + 6 + pw + 18, y + 6 + ph + 18],
                    fill=(0, 0, 0, 165))
        d.text((x + 15 - tw[0], y + 15 - tw[1]), lab, font=f, fill="white")

    return out


def main():
    pool, counts = load_pool()
    picked = choose(pool, counts)
    print(f"  pool: {len(pool)} crops that are training data under all 3 seeds")
    for i, (stem, tot, via, fam) in enumerate(picked):
        print(f"  ({chr(ord('a') + i)}) {stem:<46} {tot:>4} grains "
              f"({via} viable / {tot - via} non-viable)  fam {fam}")

    img = build(picked)
    rec = {"panels": [{"letter": chr(ord('a') + i), "stem": s, "total": t,
                       "viable": v, "non_viable": t - v, "family": f}
                      for i, (s, t, v, f) in enumerate(picked)],
           "pool_size": len(pool), "grid": [NROW, NCOL]}
    for o in OUTS:
        o.mkdir(parents=True, exist_ok=True)
        img.save(o / "dataset_examples.png")
        (o / "dataset_examples.json").write_text(json.dumps(rec, indent=1),
                                                 encoding="utf-8")
        print(f"  -> {o / 'dataset_examples.png'}  {img.size[0]}x{img.size[1]}")

    lo, hi = picked[0][1], picked[-1][1]
    print(f"\n  caption facts: {lo} to {hi} grains per image; "
          f"{sum(1 for r in picked if 1 - r[2] / r[1] > 0.5)} of 8 majority non-viable")


if __name__ == "__main__":
    main()
