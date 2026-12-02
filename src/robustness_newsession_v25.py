r"""
robustness_newsession_v25.py -- the "new session" robustness result, re-measured
with every method given the same calibration.

WHY THIS SCRIPT EXISTS. stats_v13/old_vs_new.csv reports that the proposed
pipeline barely degrades on 25 test images from a later photographic session
(+0.24 MAE) while the baselines fall apart (+1.30 to +1.97). That table cannot
be used as it stands, because of how its four rows were produced:

    Proposed (YOLOv11n + pipeline)   <- validation-calibrated threshold
    YOLOv11n (conf 0.25)             <- shipped default
    Mask R-CNN (conf 0.5)            <- shipped default
    Faster R-CNN (conf 0.5)          <- shipped default

Only the proposed row was calibrated. A default operating point is tuned for a
general-purpose corpus, so it is already wrong on this assay and gets wronger
as the images move further from COCO -- which is exactly the axis the table is
measuring. The gap it reports is therefore partly the method and partly the
handicap, and the two cannot be separated from those numbers.

This recomputes the same comparison with the paper's rule: every method,
baselines included, gets a leave-one-out counting threshold selected on its own
validation predictions of the same split. The proposed system additionally gets
the re-scorer and the merge stage. Nothing is selected on test.

The degradation may well shrink. That is the point: whatever survives equal
calibration is the part that was ever real.

NO GPU AND NO RETRAINING. Detections for all three seeds x three detectors x
{val, test} are already cached under ../eval_conf_v4_s{seed}_{split}_{model}/,
so this is a re-thresholding of predictions that exist, and runs on CPU.

THE SUBSET. data_clean_v4/splits.csv tags 25 of the 523 crops family
"D_newtest". They were photographed in a separate session and were never part
of the original corpus. Across the three splits they contribute 75 test
observations against 225 from the original corpus.

READ THE PAIRED COLUMN, NOT THE TWO MAE COLUMNS. The new images may simply be
harder, which would move every method. What answers the robustness question is
the proposed-minus-baseline difference computed image by image on the SAME 25
images, with a bootstrap clustered on the source photograph as everywhere else
in this work.

    python robustness_newsession_v25.py
    python robustness_newsession_v25.py --boot 20000

Writes ../stats_v25/old_vs_new_calibrated.csv and paired_newsession.csv
"""
from __future__ import annotations

import sys as _sys

try:
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reviewer_round2_v18 import run                              # noqa: E402
from reviewer_fixes_v15 import VIABLE, NONVIABLE, photo_id       # noqa: E402

SEEDS = [42, 5, 1234]
OUT = Path("../stats_v25")

# label -> (detector tag, re-scoring, merging). Every row gets the leave-one-out
# threshold regardless; that is inside run() and is not optional here, which is
# the whole correction this script makes.
ARMS = [
    ("Proposed",      "yolo",     True,  True),
    ("YOLOv11n",      "yolo",     False, False),
    ("Mask R-CNN",    "maskrcnn", False, False),
    ("Faster R-CNN",  "faster",   False, False),
]
PROPOSED = "Proposed"


def new_stems():
    """The 25 crops tagged D_newtest, wherever data_clean_v4 happens to sit."""
    for c in (Path("../data_clean_v4/splits.csv"),
              Path("data_clean_v4/splits.csv")):
        if c.exists():
            s = {r["stem"] for r in csv.DictReader(open(c, encoding="utf-8"))
                 if r.get("family") == "D_newtest"}
            if not s:
                raise SystemExit("  splits.csv has no family D_newtest rows")
            return s
    raise SystemExit("  cannot find data_clean_v4/splits.csv")


def errors(pred, gtc):
    """{stem: signed count error} for one arm on one split."""
    return {s: (pred[s][VIABLE] + pred[s][NONVIABLE])
               - (gtc[s][VIABLE] + gtc[s][NONVIABLE])
            for s in gtc}


def clustered_ci(d, groups, B, rng):
    """Percentile CI of the mean of d, resampling whole source photographs.

    Identical in form to the bootstrap used for the main results: the unit of
    resampling is the photograph, because two crops of one photograph carry
    nearly the same error and counting them as independent understates the
    width.
    """
    keys = sorted(set(groups))
    idx = defaultdict(list)
    for i, g in enumerate(groups):
        idx[g].append(i)
    d = np.asarray(d, float)
    out = np.empty(B, float)
    for b in range(B):
        pick = rng.integers(0, len(keys), len(keys))
        take = np.concatenate([idx[keys[k]] for k in pick])
        out[b] = d[take].mean()
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--boot", type=int, default=5000,
                    help="bootstrap replicates (default 5000, as in the paper)")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap RNG seed")
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    NEW = new_stems()
    rng = np.random.default_rng(a.seed)

    # err[label] = {"old": [...], "new": [...]}, pooled over the three splits.
    # keys[...] holds the matching source photograph of every observation so the
    # paired bootstrap can cluster on it.
    err = {lab: {"old": [], "new": []} for lab, *_ in ARMS}
    keys = {"old": [], "new": []}
    thresholds = defaultdict(list)

    for si, seed in enumerate(SEEDS):
        per = {}
        for lab, tag, rs, mg in ARMS:
            pred, gtc, _, thr = run(tag, seed, "test", rescore=rs, merge=mg)
            per[lab] = errors(pred, gtc)
            thresholds[lab].append(thr)

        stems = sorted(per[PROPOSED])
        for s in stems:
            side = "new" if s in NEW else "old"
            for lab in per:
                err[lab][side].append(per[lab][s])
            # the seed is part of the cluster key: the same photograph in two
            # splits is two observations, but they are not independent of each
            # other either, so they must land in one cluster
            keys[side].append(photo_id(s) or f"__{si}_{s}")

    for side in ("old", "new"):
        keys[side] = np.asarray(keys[side], dtype=object)

    n_old = len(err[PROPOSED]["old"])
    n_new = len(err[PROPOSED]["new"])
    print(f"\n  original corpus : {n_old} observations "
          f"({n_old // len(SEEDS)} images x {len(SEEDS)} splits)")
    print(f"  later session   : {n_new} observations "
          f"({n_new // len(SEEDS)} images x {len(SEEDS)} splits)")
    print("  every row below is calibrated the same way: leave-one-out "
          "threshold\n  on its own validation predictions\n")

    rows = []
    print(f"  {'method':<16}{'MAE orig':>10}{'MAE later':>11}{'change':>9}"
          f"{'  mean threshold':>17}")
    for lab, *_ in ARMS:
        o = np.abs(np.asarray(err[lab]["old"], float)).mean()
        n = np.abs(np.asarray(err[lab]["new"], float)).mean()
        t = float(np.mean(thresholds[lab]))
        mark = ">" if lab == PROPOSED else " "
        print(f" {mark}{lab:<16}{o:10.4f}{n:11.4f}{n - o:+9.4f}{t:17.4f}")
        rows.append(dict(method=lab, n_old=n_old, n_new=n_new,
                         MAE_old=round(float(o), 4),
                         MAE_new=round(float(n), 4),
                         MAE_delta=round(float(n - o), 4),
                         mean_threshold=round(t, 4)))

    with open(OUT / "old_vs_new_calibrated.csv", "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---------------------------------------------------------------- paired --
    # The two MAE columns above cannot tell "the method is robust" from "these
    # images are harder for everyone". This can: it is the same 25 images for
    # every method, differenced per image.
    print(f"\n  paired difference on the later-session images only, "
          f"n={n_new}, clustered on source photograph, B={a.boot}\n")
    print(f"  {'baseline':<16}{'delta MAE':>11}{'95% CI':>22}{'  verdict':>12}")
    prows = []
    for side in ("new", "old"):
        for lab, *_ in ARMS:
            if lab == PROPOSED:
                continue
            d = (np.abs(np.asarray(err[PROPOSED][side], float))
                 - np.abs(np.asarray(err[lab][side], float)))
            lo, hi = clustered_ci(d, keys[side], a.boot, rng)
            verdict = "excludes 0" if hi < 0 or lo > 0 else "includes 0"
            if side == "new":
                print(f"  {lab:<16}{d.mean():+11.4f}"
                      f"   [{lo:+7.4f}, {hi:+7.4f}]{verdict:>12}")
            prows.append(dict(subset=("later_session" if side == "new"
                                      else "original_corpus"),
                              baseline=lab, n=len(d),
                              delta_MAE=round(float(d.mean()), 4),
                              ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                              verdict=verdict))

    with open(OUT / "paired_newsession.csv", "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(prows[0]))
        w.writeheader()
        w.writerows(prows)

    print(f"\n  -> {OUT}/old_vs_new_calibrated.csv")
    print(f"  -> {OUT}/paired_newsession.csv\n")


if __name__ == "__main__":
    main()
