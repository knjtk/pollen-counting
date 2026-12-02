r"""
dump_per_image_v26.py -- per-image predicted and true counts, for plotting.

The thesis wants a Bland-Altman plot of the proposed system's count agreement.
figures/agreement.pdf already holds one, and its numbers are right, but it is
labelled in English and nothing in the repository regenerates it, so it cannot
be checked against the current pipeline. This writes the underlying per-image
numbers instead, and make_figs.py draws the plot from them.

Reuses reviewer_round2_v18.run(), so the configuration is exactly the one the
headline result uses: re-scorer fitted on validation, centre-NMS at 0.40, and
a leave-one-out counting threshold. CPU only; the detections are cached.

    python dump_per_image_v26.py

Writes ../stats_v26/per_image_counts.csv
"""
from __future__ import annotations

import sys as _sys

try:
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reviewer_round2_v18 import run                        # noqa: E402
from reviewer_fixes_v15 import VIABLE, NONVIABLE           # noqa: E402

SEEDS = [42, 5, 1234]
OUT = Path("../stats_v26")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in SEEDS:
        pred, gtc, _, thr = run("yolo", seed, "test", rescore=True, merge=True)
        for stem in sorted(gtc):
            g, p = gtc[stem], pred[stem]
            rows.append(dict(
                seed=seed, stem=stem,
                gt_total=g[VIABLE] + g[NONVIABLE],
                gt_viable=g[VIABLE], gt_nonviable=g[NONVIABLE],
                pred_total=p[VIABLE] + p[NONVIABLE],
                pred_viable=p[VIABLE], pred_nonviable=p[NONVIABLE]))

    with open(OUT / "per_image_counts.csv", "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    d = np.array([r["pred_total"] - r["gt_total"] for r in rows], float)
    print(f"\n  {len(rows)} images")
    print(f"  bias            {d.mean():+.4f}")
    print(f"  MAE             {np.abs(d).mean():.4f}")
    print(f"  95% limits      {d.mean() - 1.96 * d.std(ddof=1):+.2f} .. "
          f"{d.mean() + 1.96 * d.std(ddof=1):+.2f}")
    print(f"  median |error|  {np.median(np.abs(d)):.1f}")
    print(f"  IQR |error|     {np.percentile(np.abs(d), 75) - np.percentile(np.abs(d), 25):.1f}")
    print(f"  share |error|>5 {100 * (np.abs(d) > 5).mean():.1f} %")
    print(f"\n  -> {OUT}/per_image_counts.csv\n")


if __name__ == "__main__":
    main()
