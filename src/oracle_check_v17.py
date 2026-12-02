r"""
oracle_check_v17.py -- is the "oracle" row of Table V really an oracle?

THE OBJECTION. A reviewer pointed out that Table V reports

    YOLOv11n, best validation-tuned confidence      1.850
    Oracle: confidence tuned on the test split      1.863

and that this cannot be right. If the oracle is the threshold that minimises
test MAE, it must be at least as good as any other threshold, so 1.863 > 1.850
is a contradiction.

WHERE THE 1.863 CAME FROM. make_paper_figs_v12.py draws it as "the best SINGLE
confidence chosen by looking at TEST" -- one global value, 0.41, shared by all
three splits. The 1.850 row is a per-split choice. So the two rows differ in
two ways at once, and the row labelled "oracle" is handicapped by being forced
to use one number for three splits. That is not an oracle; it is a restricted
competitor, and calling it an oracle overstates the claim in Section VII.

WHAT THIS COMPUTES. Four thresholds on the same detector output, so the
comparison is like for like:

    A  per-split, chosen on validation   -- what an honest method may do
    B  per-split, chosen on TEST         -- the true oracle
    C  one global value, chosen on TEST  -- what the paper currently calls the
                                            oracle
    D  one global value, chosen on val   -- C's honest counterpart

B must be <= A and <= C by construction. If it is not, something else is wrong
and the numbers should not be used at all.

    python oracle_check_v17.py

Prints the four means and writes ../stats_v15/oracle_check.csv
"""
from __future__ import annotations

import sys as _sys

try:
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reviewer_fixes_v15 import (SEEDS, VIABLE, NONVIABLE, tpl, gt,  # noqa: E402
                                per_class_gt)

GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)
TAG = "yolo"
OUT = Path("../stats_v15/oracle_check.csv")


def mae_curve(seed, split):
    """MAE over the confidence grid for one seed and split."""
    dets = json.load(open(tpl(seed, split, TAG), encoding="utf-8"))
    g = json.load(open(gt(seed, split), encoding="utf-8"))
    stem = {im["id"]: Path(im["file_name"]).stem for im in g["images"]}
    truth = defaultdict(int)
    for a in g["annotations"]:
        if a.get("iscrowd", 0) == 0:
            truth[stem[a["image_id"]]] += 1
    for s in stem.values():
        truth.setdefault(s, 0)

    sc = np.asarray([float(d["score"]) for d in dets])
    st = np.asarray([stem[int(d["image_id"])] for d in dets])
    keys = sorted(truth)
    out = np.empty(len(GRID))
    for i, t in enumerate(GRID):
        c = defaultdict(int)
        for k in st[sc >= t]:
            c[k] += 1
        out[i] = np.mean([abs(c[k] - truth[k]) for k in keys])
    return out


def main():
    val = np.stack([mae_curve(s, "val") for s in SEEDS])
    test = np.stack([mae_curve(s, "test") for s in SEEDS])

    # A -- per split, chosen on that split's validation curve
    a_idx = val.argmin(1)
    A = float(np.mean([test[i, j] for i, j in enumerate(a_idx)]))

    # B -- per split, chosen on that split's TEST curve. The true oracle.
    B = float(np.mean(test.min(1)))
    b_idx = test.argmin(1)

    # C -- one value for all three splits, chosen on the mean TEST curve
    c_idx = int(test.mean(0).argmin())
    C = float(test.mean(0)[c_idx])

    # D -- one value for all three splits, chosen on the mean validation curve
    d_idx = int(val.mean(0).argmin())
    D = float(test.mean(0)[d_idx])

    rows = [
        ("A  per-split, chosen on validation", A,
         ", ".join(f"{GRID[j]:.2f}" for j in a_idx)),
        ("B  per-split, chosen on TEST (true oracle)", B,
         ", ".join(f"{GRID[j]:.2f}" for j in b_idx)),
        ("C  one global value, chosen on TEST", C, f"{GRID[c_idx]:.2f}"),
        ("D  one global value, chosen on validation", D, f"{GRID[d_idx]:.2f}"),
    ]
    print(f"  confidence grid {GRID[0]:.2f}..{GRID[-1]:.2f} step 0.01, "
          f"{len(GRID)} points, seeds {SEEDS}\n")
    print(f"  {'configuration':<44}{'test MAE':>9}   threshold(s)")
    for name, v, thr in rows:
        print(f"  {name:<44}{v:>9.4f}   {thr}")

    print()
    print(f"  paper Table V says 1.8500 for A and 1.8633 for the oracle row")
    ok = B <= A + 1e-9 and B <= C + 1e-9
    print(f"  B <= A and B <= C ? {'yes, as it must be' if ok else 'NO -- stop'}")
    if not ok:
        raise SystemExit("  the curves are inconsistent; do not use these numbers")
    print(f"  the proposed pipeline is 1.4733, which is "
          f"{'still ahead of' if 1.4733 < B else 'BEHIND'} the true oracle B")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["configuration", "test_MAE", "threshold"])
        for name, v, thr in rows:
            w.writerow([name.strip(), round(v, 4), thr])
    print(f"\n  -> {OUT}")


if __name__ == "__main__":
    main()
