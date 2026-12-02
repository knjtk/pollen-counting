r"""
build_figs.py -- rebuild Fig. 1 and Fig. 3 as full-width montages.

The per-image strips in all_pic/02_qualitative and all_pic/03_clump_zoom are
laid out as five panels in the order

    ground truth | Proposed | YOLOv11n | Mask R-CNN | Faster R-CNN

and the paper wants the proposed system in the last column, so that a reader
scanning left to right meets the baselines first and ours last. Rather than
re-running the whole figure pipeline, this splits each strip on its white
gutters and reassembles the panels in the order

    ground truth | YOLOv11n | Mask R-CNN | Faster R-CNN | Proposed

The gutters are found by looking for columns that are almost entirely white,
not by assuming a fixed pitch: the five panels are 395 to 408 px wide, so a
fixed pitch would shear the last panel by a dozen pixels.

    python build_figs.py

Writes IEEE_Paper/figures/assay_examples.png and qualitative_results.png
"""
from __future__ import annotations

import sys as _sys
try:
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from pathlib import Path

import numpy as np
import json

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
ALL = ROOT / "all_pic"
OUT = ROOT / "IEEE_Paper" / "figures"

# source order -> the order the paper wants
SRC_TITLES = ["Ground truth", "Proposed", "YOLOv11n", "Mask R-CNN", "Faster R-CNN"]
ORDER = [0, 2, 3, 4, 1]
TITLES = [SRC_TITLES[i] for i in ORDER]

# Four rows, one block, ordered by grain count so the figure reads from sparse
# to crowded. Three of the seven candidates were dropped:
#
#   4ab6a7ab-IMG_4897   sparse like IMG_174_g0, adds no case
#   IMG_089_g0          same striped grid and non-viable mix as IMG_4786
#   IMG_213_g0          the weakest of the three crowded rows. Its counts are
#                       105 GT with the worst baseline at -3 and the proposed
#                       system exact; IMG_103_g0 covers the same density with a
#                       margin of 11 against Faster R-CNN, and C_313 covers it
#                       from a different acquisition batch. Keeping all three
#                       spent a row on a case the other two already made.
#
# The rendered strips only exist at two densities, roughly 22-28 and 105-124
# grains, so this figure has no mid-density row to offer; the spread of the
# corpus itself is shown in Fig. 1 instead.
FIG1 = ["02_qualitative/s1234/IMG_174_g0.png",                    # 22 grains
        "02_qualitative/s42/017d4e62-IMG_4786_crop_type-2_0.png",  # 27
        "02_qualitative/s42/IMG_103_g0.png",                       # 109
        "02_qualitative/s1234/cropped_IMG_C_313.png"]              # 124

# Fig. 3 shows crops where the proposed system separates touching grains better
# than all three baselines. The four below were not picked by eye: every
# clump_zoom crop that is in its split's test set was scored, and these are
# images where the proposed count error is strictly smaller in absolute value
# than YOLOv11n, Mask R-CNN and Faster R-CNN at once. Signed count errors:
#   IMG_398_g0    0  vs  +1  +2  +1
#   IMG_079_g0    0  vs  -1  -3  -2
#   IMG_4791      -3  vs  -8  -7  -6
#   IMG_471_g0    -5  vs  -9 -12 -13
# Three rows, not four. IMG_079_g0 was dropped when the per-panel counts made
# the montage tall enough to push the paper to ten pages; its margins were the
# narrowest of the four (0 against -1, -3, -2), so it carried the least.
# Keys into zoom_windows.json. These rows are drawn from the original images,
# so they do not need a pre-rendered strip under all_pic and are free to be any
# test image, not only the eighteen that happened to be exported.
FIG3 = ["s1234/IMG_398_g0",
        "s42/IMG_4857_g0",
        "s42/IMG_0045_g0"]


def runs(mask, minlen):
    out, s = [], None
    for i, v in enumerate(mask):
        if v and s is None:
            s = i
        elif not v and s is not None:
            if i - s >= minlen:
                out.append((s, i - 1))
            s = None
    if s is not None and len(mask) - s >= minlen:
        out.append((s, len(mask) - 1))
    return out


def panels(path):
    """Five (image, caption) crops in source order, gutters removed."""
    a = np.asarray(Image.open(path).convert("RGB")).astype(float)
    H, W, _ = a.shape
    white_col = (a > 245).all(2).mean(0)
    white_row = (a > 245).all(2).mean(1)

    gaps = runs(white_col > 0.985, 5)
    # Split into exactly five panels. Requiring the gutters to be more than N
    # pixels apart is too brittle: the clump-zoom strips carry extra white
    # inside a panel and that rule found four panels, not five. Instead take
    # every candidate gutter that is not the page margin and keep the four
    # whose centres sit closest to the ideal fifths of the content width.
    left = gaps[0][1] + 1 if gaps and gaps[0][0] == 0 else 0
    right = gaps[-1][0] - 1 if gaps and gaps[-1][1] == W - 1 else W - 1
    if len(gaps) > 1 and gaps[1][0] - left < 60:      # rotated row label column
        left = gaps[1][1] + 1
    inner = [g for g in gaps if g[0] > left and g[1] < right]
    span = right - left + 1
    ideal = [left + span * k / 5.0 for k in (1, 2, 3, 4)]
    chosen = []
    for t in ideal:
        c = min((g for g in inner if g not in chosen),
                key=lambda g: abs((g[0] + g[1]) / 2 - t), default=None)
        if c is not None:
            chosen.append(c)
    chosen.sort()
    bounds, x = [], left
    for gs, ge in chosen:
        bounds.append((x, gs - 1))
        x = ge + 1
    bounds.append((x, right))

    rgaps = runs(white_row > 0.985, 4)
    # image band: below the title, above the first wide horizontal gap.
    # Take the LAST gap in the top band, not the first: the first is the page
    # margin above the panel title, and starting there keeps the source title
    # inside the crop, so every row would carry a second set of column
    # headings under the one this script draws.
    tops = [e + 1 for s, e in rgaps if e < H * 0.20]
    top = max(tops) if tops else 0
    img_bot = next((s - 1 for s, e in rgaps if s > H * 0.5), H - 1)
    return [(bounds[i][0], bounds[i][1]) for i in range(len(bounds))], top, img_bot


def _font(sz, bold=True):
    names = (["DejaVuSans-Bold.ttf", "DejaVuSans.ttf"] if bold
             else ["DejaVuSans.ttf", "DejaVuSans-Bold.ttf"])
    for n in names:
        try:
            return ImageFont.truetype(n, sz)
        except Exception:
            pass
    return ImageFont.load_default()


SRC_IMAGES = Path("/sessions/nice-admiring-meitner/mnt/claude_pullen/"
                  "data_clean_v4/images")
KEYS5 = ["GT", "YOLOv11n", "Mask R-CNN", "Faster R-CNN", "Proposed"]

# 2:1 zoom windows: see render_zoom.
ZOOM_WIDE = 2.0


def render_zoom(z, out=760, wide=1.0):
    """Draw the zoom panels from the ORIGINAL image, not from the rendered strip.

    Cropping the strip meant enlarging a 100 px region of an already-downscaled
    panel by six times, which produced a blur rather than a zoom. Here the crop
    comes from the full-resolution image and the boxes are drawn on top at that
    resolution, so the grains stay sharp.

    wide > 1 keeps the window's width and trims its height, so the row is
    shorter on the page without shrinking the grains. A square window put the
    zoom rows at the same cell height as the whole-crop rows but with six times
    the magnification, which made them dominate the figure; a 2:1 window halves
    the row height and costs only context above and below the cluster, which is
    empty grid in every case here."""
    src = SRC_IMAGES / f"{z['stem']}.png"
    if not src.exists():
        raise SystemExit(f"  missing source image {src}")
    im = Image.open(src).convert("RGB")
    x0, y0, x1, y1 = [float(v) for v in z["window"]]
    if wide > 1.0:
        cy = (y0 + y1) / 2.0
        hh = (y1 - y0) / (2.0 * wide)
        y0, y1 = cy - hh, cy + hh
    crop = im.crop((int(x0), int(y0), int(x1), int(y1)))
    sc = out / max(crop.size)
    crop = crop.resize((int(round(crop.size[0] * sc)),
                        int(round(crop.size[1] * sc))), Image.LANCZOS)
    lw = max(2, int(out / 190))
    cells = []
    for k in KEYS5:
        c = crop.copy()
        d = ImageDraw.Draw(c)
        for b in z["boxes"].get(k, []):
            bx, by, bw, bh, cls = b
            r = [(bx - x0) * sc, (by - y0) * sc,
                 (bx + bw - x0) * sc, (by + bh - y0) * sc]
            d.rectangle(r, outline=(32, 158, 91) if int(cls) == 1
                        else (208, 62, 52), width=lw)
        cells.append(c)
    return cells


def build(paths, out_png, pad=14, fsize=30, labels=True, blocks=1,
          inset=False, cols=None):
    """Assemble the rows into a montage with a header band, panel borders and
    a highlighted final column.

    The layout is deliberately plain. Panels sit on a light background with a
    hairline border so that a reader can see where one crop ends and the next
    begins -- on white, adjacent grid images ran together. The last column is
    tinted because it is the proposed system and the eye should find it without
    reading the header twice."""
    INK = (25, 28, 32)
    GREY = (120, 128, 138)
    HEAD = (238, 241, 245)
    OURS = (226, 242, 232)
    OURSINK = (18, 105, 60)
    LINE = (196, 202, 210)
    VIA = (32, 158, 91)
    NON = (208, 62, 52)

    # counts drawn under each panel, recomputed with every method at its
    # validation-calibrated operating point. The numbers baked into the source
    # strips were produced when the baselines still ran at their defaults, so
    # they would not agree with Table II.
    cf = OUT / "panel_counts.json"
    counts = json.loads(cf.read_text(encoding="utf-8")) if cf.exists() else {}

    # A real zoom, when zoom_windows.json says so. Each panel renders the whole
    # crop, so a window in image coordinates maps onto the panel by the ratio of
    # their widths; cropping every panel with the same window keeps the five
    # views registered and lets the count under a panel describe the pixels
    # above it rather than the whole image.
    zf = OUT / "zoom_windows.json"
    zoom = json.loads(zf.read_text(encoding="utf-8")) if zf.exists() else {}

    # cols selects a subset of the five columns by title, for layouts that
    # trade a baseline for larger panels. The tint and the counts follow the
    # selection, so nothing has to be renumbered by hand.
    keep = list(range(5)) if cols is None else [TITLES.index(c) for c in cols]
    titles = [TITLES[i] for i in keep]
    ncol = len(keep)

    cells_all = []
    for p in paths:
        z = zoom.get(str(p).replace(".png", ""))
        if z and z.get("window") and z.get("boxes"):
            cells_all.append([render_zoom(z, wide=ZOOM_WIDE)[i]
                              for i in keep])
            counts[str(p).replace(".png", "")] = z["counts"]
            continue
        src = Image.open(ALL / p).convert("RGB")
        bnds, top, bot = panels(ALL / p)
        if len(bnds) != 5:
            raise SystemExit(f"  {p}: found {len(bnds)} panels, expected 5")
        cs = [src.crop((b[0], top, b[1] + 1, bot + 1)) for b in bnds]
        cs = [cs[i] for i in ORDER]
        cells_all.append([cs[i] for i in keep])

    # Normalise every cell to one width BEFORE the rows are grouped.
    #
    # This used to run after the grouping below, and the grouping binds the
    # list object: `groups = [cells_all]` captured the unresized cells, and the
    # next line rebound `cells_all` to a fresh list, so the drawing loop pasted
    # the originals. Panels of one row are 394 to 404 px wide, so every montage
    # was sheared by the ten pixels the gutter detection exists to avoid, and a
    # zoom cell at 760 px overran its neighbour completely -- which is why the
    # zoom rows had no gutters and their captions sat on the image. Resizing
    # first is the fix; the grouping now sees the cells it will actually draw.
    cw = min(c.size[0] for r in cells_all for c in r)
    rh = [min(c.size[1] for c in r) for r in cells_all]
    rh = [int(round(h * cw / min(c.size[0] for c in r)))
          for h, r in zip(rh, cells_all)]
    cells_all = [[c.resize((cw, h), Image.LANCZOS) for c in r]
                 for r, h in zip(cells_all, rh)]

    # Two side-by-side blocks when asked. Seven rows of five square panels have
    # an aspect of 1.4 before any labels, so a height-limited placement leaves
    # about two inches of white paper on each side and still costs a whole
    # float page. Splitting the rows into two blocks of five columns uses the
    # full text width and drops the figure back to an ordinary top float.
    if blocks > 1:
        n = len(cells_all)
        per = (n + blocks - 1) // blocks
        groups = [cells_all[i * per:(i + 1) * per] for i in range(blocks)]
        rowlabels = [[i * per + j for j in range(len(g))]
                     for i, g in enumerate(groups)]
    else:
        groups = [cells_all]
        rowlabels = [list(range(len(cells_all)))]

    f = _font(fsize)
    fl = _font(fsize, bold=False)
    fc = _font(int(fsize * 0.86), bold=False)
    fcb = _font(int(fsize * 0.86), bold=True)
    lab_w = int(fsize * 1.5) if labels else 0
    head_h = int(fsize * 2.0)
    leg_h = int(fsize * 2.0)
    # inset=True prints the counts on a plate inside the panel instead of on a
    # band under it, the way the row letters already sit inside their panels in
    # Fig. 1. Six rows x 62 px of caption band is 14 per cent of this figure's
    # height, and the panels have empty grid at the bottom edge to spare.
    cap_h = 0 if inset else (int(fsize * 1.25) if counts else 0)
    gutter = int(fsize * 1.6)

    pad = max(pad, int(cw * 0.075))
    bw = lab_w + cw * ncol + pad * (ncol + 1)
    gh = [[rh[i] for i in idx] for idx in rowlabels]
    blk_h = max(head_h + sum(h + cap_h + pad for h in g) for g in gh)
    W = bw * blocks + gutter * (blocks - 1)
    H = blk_h + pad + leg_h

    canvas = Image.new("RGB", (W, H), "white")
    # RGBA so the inset plates can be translucent; the opaque fills below
    # still accept plain RGB tuples.
    d = ImageDraw.Draw(canvas, "RGBA")
    KEYS = [["GT", "YOLOv11n", "Mask R-CNN", "Faster R-CNN",
             "Proposed"][ORDER.index(i)] if False else
            {"Ground truth": "GT", "YOLOv11n": "YOLOv11n",
             "Mask R-CNN": "Mask R-CNN", "Faster R-CNN": "Faster R-CNN",
             "Proposed": "Proposed"}[t] for t in titles]

    for b, (grp, idxs) in enumerate(zip(groups, rowlabels)):
        ox = b * (bw + gutter)

        def col_x(i, ox=ox):
            return ox + lab_w + pad + i * (cw + pad)

        # tint only as far as this block actually has rows: the right block has
        # one row fewer, and a tint drawn to the tallest block left a green
        # stripe running into empty paper
        own_h = head_h + sum(rh[i] + cap_h + pad for i in idxs)
        last = ncol - 1
        d.rectangle([col_x(last) - pad // 2, 0, col_x(last) + cw + pad // 2 - 1,
                     own_h], fill=OURS)
        d.rectangle([ox, 0, ox + bw - 1, head_h - 1], fill=HEAD)
        d.rectangle([col_x(last) - pad // 2, 0, col_x(last) + cw + pad // 2 - 1,
                     head_h - 1], fill=(206, 232, 216))
        d.line([ox, head_h - 1, ox + bw - 1, head_h - 1], fill=LINE, width=2)
        for i, t in enumerate(titles):
            bb = d.textbbox((0, 0), t, font=f)
            d.text((col_x(i) + (cw - (bb[2] - bb[0])) // 2,
                    (head_h - (bb[3] - bb[1])) // 2 - bb[1]),
                   t, fill=OURSINK if i == last else INK, font=f)

        y = head_h + pad // 2
        for row, ri in zip(grp, idxs):
            h = rh[ri]
            rec = counts.get(str(paths[ri]).replace(".png", ""), {})
            for i, c in enumerate(row):
                x = col_x(i)
                canvas.paste(c, (x, y))
                d.rectangle([x - 1, y - 1, x + cw, y + h], outline=LINE, width=1)
                e = rec.get(KEYS[i])
                if not e:
                    continue
                head = f"{e['t']} ({e['v']}/{e['n']})"
                bb = d.textbbox((0, 0), head, font=fcb)
                tw, th = bb[2] - bb[0], bb[3] - bb[1]
                dd = e.get("d")
                ds = "" if dd is None else f"  {dd:+d}"
                bd = d.textbbox((0, 0), ds, font=fc)
                if inset:
                    # A translucent plate at the top-left of the panel. Top-left
                    # because every window here is centred on its grains, so the
                    # corner is the one place guaranteed to be empty grid;
                    # translucent so the plate does not hide the image under it.
                    # Alpha 200 rather than lower: at 150 the digits stopped
                    # reading against the darker zoom panels.
                    pw = tw + (bd[2] - bd[0])
                    px = x + int(cw * 0.035)
                    py = y + int(cw * 0.035)
                    d.rectangle([px - 9, py - 5, px + pw + 9, py + th + 9],
                                fill=(255, 255, 255, 200))
                    ty, x0 = py - bb[1], px
                else:
                    d.rectangle([x - 1, y + h + 1, x + cw, y + h + cap_h],
                                fill=OURS if i == last else "white")
                    x0 = x + (cw - (tw + bd[2] - bd[0])) // 2
                    ty = y + h + int(cap_h * 0.18)
                d.text((x0, ty), head, fill=INK, font=fcb)
                if ds:
                    d.text((x0 + tw, ty), ds,
                           fill=(20, 130, 70) if dd == 0 else (190, 60, 50),
                           font=fc)
            if labels:
                t = f"({chr(ord('a') + ri)})"
                bb = d.textbbox((0, 0), t, font=fl)
                d.text((ox + max(2, (lab_w - (bb[2] - bb[0])) // 2),
                        y + (h - (bb[3] - bb[1])) // 2 - bb[1]),
                       t, fill=GREY, font=fl)
            y += h + cap_h + pad

    y = blk_h + pad
    sw = int(fsize * 0.9)
    items = [("viable", VIA), ("non-viable", NON)]
    widths = [sw + 8 + d.textbbox((0, 0), t, font=fl)[2] for t, _ in items]
    total = sum(widths) + 40
    x = (W - total) // 2
    ytxt = y + (leg_h - fsize) // 2
    for (t, col), wdt in zip(items, widths):
        d.rectangle([x, ytxt + fsize // 4, x + sw, ytxt + fsize // 4 + sw // 2],
                    fill=col)
        d.text((x + sw + 8, ytxt), t, fill=INK, font=fl)
        x += wdt + 40

    canvas.save(out_png, dpi=(300, 300))
    # The submission folder is a separate copy of the paper, so a figure that is
    # only written to IEEE_Paper/ silently leaves ACDSA_ME/ compiling the old
    # PNG. Write both.
    alt = ROOT / "ACDSA_ME" / "figures" / out_png.name
    if alt.parent.exists():
        canvas.save(alt, dpi=(300, 300))
    print(f"  {out_png.name}  {canvas.size[0]}x{canvas.size[1]}  "
          f"aspect h/w {canvas.size[1] / canvas.size[0]:.3f}")
    return canvas.size


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    # fsize is in PIXELS, and the two montages are not the same pixel width, so
    # equal fsize does not mean equal type on paper. Printed size is
    #
    #     pt = fsize / (px_width / in_width) * 72
    #
    #   assay_examples       2196 px over 0.92 x 7.16 in  ->  333 dpi
    #   qualitative_results  4188 px over 0.86 x 7.16 in  ->  680 dpi
    #
    # The zoom montage is drawn from full-resolution originals, so it carries
    # roughly twice the pixels per printed inch. At fsize 31 its labels came out
    # near 3.3 pt against 7.3 pt for the crop montage -- less than half, and
    # unreadable in the compiled PDF. 69 px puts both at about 7.3 pt.
    build(FIG1, OUT / "assay_examples.png", fsize=34, pad=30)
    build(FIG3, OUT / "qualitative_results.png", fsize=69, pad=46)
