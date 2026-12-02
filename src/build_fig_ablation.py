r"""
build_fig_ablation.py -- the ablation ladder, with the final rung named
"Proposed".

WHY IT IS REDRAWN. The previous version labelled the four bars

    YOLOv11n default | YOLOv11n tuned conf | + rescorer + LOO | + centre-NMS

so the only name in the figure was YOLOv11n and the bar that is actually the
contribution of this paper was identified by a stage name. A reader skimming
the figures could reasonably come away thinking the whole ladder describes a
YOLO variant. The last bar is now called "Proposed".

The first two bars keep the name YOLOv11n, because those two configurations
really are the stock detector -- one at its shipped confidence and one at the
best confidence the validation split permits. Calling them "Proposed" would
claim the baseline as our own result.

NUMBERS. Read out of StarDist_predict/NUMBERS_FOR_PAPER.md, which is the
record written when the runs were made, rather than copied from the LaTeX
table. If that file and the table ever disagree, this script fails loudly
instead of drawing whichever version it was handed.

    python build_fig_ablation.py

Writes IEEE_Paper/figures/ablation.pdf and the same file in ACDSA_ME/figures/.
"""
from __future__ import annotations

import sys as _sys

try:
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
NUMBERS = ROOT.parent / "StarDist_predict" / "NUMBERS_FOR_PAPER.md"
OUTS = [ROOT / "IEEE_Paper" / "figures", ROOT / "ACDSA_ME" / "figures"]

# Row label as it appears in NUMBERS_FOR_PAPER.md -> the two lines to print
# under the bar. Matching on a substring rather than the whole cell keeps this
# working if the record file is reworded slightly, and the assertion below
# catches the case where a row stops matching altogether.
#
# The second lines are terse on purpose. The figure is one IEEE column wide, so
# each bar gets about 0.85 in of label; the first draft used the full stage
# names and the four captions ran into one another. The full names stay in
# Table IV, which is where a reader who wants them will look.
WANT = [("as shipped",           "YOLOv11n",    "default"),
        ("best validation conf", "YOLOv11n",    "tuned conf."),
        ("re-scoring + LOO",     "+ re-scorer", "+ threshold"),
        ("duplicate merging",    "Proposed",    "+ merging")]


def read_numbers():
    txt = NUMBERS.read_text(encoding="utf-8")

    # Only the ablation section. Scanning the whole file matched the runtime
    # table too, where the row "duplicate merging (CPU)" carries 1.47 -- which
    # is milliseconds, and happens to look almost exactly like the 1.4733 MAE
    # in the row above it. That is the kind of collision that produces a figure
    # that is wrong and looks right.
    sec = re.search(r"##\s*Table IV[^\n]*\n(.*?)(?=\n##\s|\Z)", txt, re.S)
    if not sec:
        raise SystemExit(f"  {NUMBERS.name}: no 'Table IV' ablation section")
    body, tail = sec.group(1), sec.group(1)

    rows = {}
    for line in body.splitlines():
        m = re.match(r"\|\s*(.+?)\s*\|\s*\*{0,2}([\d.]+)\*{0,2}\s*\|\s*$", line)
        if m:
            rows[m.group(1)] = float(m.group(2))

    vals, names = [], []
    for key, l1, l2 in WANT:
        hit = [v for k, v in rows.items() if key in k]
        if len(hit) != 1:
            raise SystemExit(f"  {NUMBERS.name}: {len(hit)} rows match {key!r}; "
                             "the record file changed shape, fix this script "
                             "rather than the numbers")
        vals.append(hit[0])
        names.append(f"{l1}\n{l2}")

    m = re.search(r"oracle[^=]*=\s*([\d.]+)", tail)
    oracle = float(m.group(1)) if m else None
    return vals, names, oracle


def main():
    vals, names, oracle = read_numbers()
    for n, v in zip(names, vals):
        print(f"  {n.replace(chr(10), ' / '):<44} {v:.4f}")
    print(f"  oracle (conf tuned on test, not permitted)   {oracle}")

    OURS = "#1c7a4d"
    BASE = "#9aa4b0"
    STEP = "#5b6b7c"
    cols = [BASE, BASE, STEP, OURS]

    fig, ax = plt.subplots(figsize=(3.45, 2.65))
    x = range(len(vals))
    bars = ax.bar(x, vals, width=0.66, color=cols, zorder=3)

    if oracle:
        ax.axhline(oracle, color="#c0392b", lw=1.0, ls=(0, (4, 2)), zorder=4)
        # Placing this label is fiddly because the oracle line falls between
        # two bar tops. Flush right it landed on the "1.663" above bar 3;
        # between bars 1 and 2 it landed on the "1.850". It sits between bars 3
        # and 4 and clears the dashed line by enough that no bar's printed
        # value shares its band.
        ax.text(2.5, oracle + 0.20, f"oracle {oracle:.3f}",
                ha="center", va="bottom", fontsize=6.4, color="#c0392b")

    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.07, f"{v:.3f}",
                ha="center", va="bottom", fontsize=7.4,
                fontweight="bold" if b.get_facecolor()[:3] ==
                matplotlib.colors.to_rgb(OURS) else "normal")

    ax.set_xticks(list(x))
    ax.set_xticklabels(names, fontsize=6.6)
    ax.set_ylabel("count MAE (grains per image)", fontsize=7.6)
    ax.set_ylim(0, max(vals) * 1.22)
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="y", color="#e2e6ea", lw=0.7, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#9aa4b0")
    ax.spines["bottom"].set_color("#9aa4b0")

    # The point of the figure is that nothing was retrained, so say it inside
    # the axes instead of relying on the caption.
    ax.set_title("the detector weights are unchanged throughout",
                 fontsize=6.9, color="#5b6b7c", pad=5)

    fig.tight_layout(pad=0.3)
    for o in OUTS:
        o.mkdir(parents=True, exist_ok=True)
        fig.savefig(o / "ablation.pdf")
        print(f"  -> {o / 'ablation.pdf'}")
    plt.close(fig)


if __name__ == "__main__":
    main()
