r"""
resplit_v4.py -- re-partition the SAME cleaned images under a different seed.

Repeats only the split, never the cleaning. The pixels, the label mapping and
the 4x downsampling all stay byte-identical to data_clean_v4, so anything that
differs between seeds is the partition and nothing else. Re-running
build_clean_v4.py per seed would re-encode every PNG and leave open the question
of whether some other step also changed.

    python resplit_v4.py ../data_clean_v4 --seed 5
    -> ../data_clean_v4/seeds/splits_seed5.csv

Then feed that file to export_formats_v4.py --splits.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np


def make_split(recs, seed, ratios):
    from sklearn.model_selection import train_test_split

    tr_p, va_p, te_p = ratios

    # Same stratification rule as build_clean_v4: acquisition family crossed
    # with the non-viable tercile computed inside that family.
    for fam in {r["family"] for r in recs}:
        sub = [r for r in recs if r["family"] == fam]
        ratio = np.array([int(r["non_viable"]) / max(int(r["total"]), 1) for r in sub])
        q1, q2 = np.percentile(ratio, [33.33, 66.67])
        for r, x in zip(sub, ratio):
            r["stratum"] = f"{fam}|{0 if x <= q1 else (1 if x <= q2 else 2)}"

    counts = Counter(r["stratum"] for r in recs)
    small = [k for k, v in counts.items() if v < 4]
    for r in recs:
        if r["stratum"] in small:
            r["stratum"] = r["family"]

    strat = np.array([r["stratum"] for r in recs])
    idx = np.arange(len(recs))
    tr_va, te = train_test_split(idx, test_size=te_p, random_state=seed, stratify=strat)
    tr, va = train_test_split(tr_va, test_size=va_p / (tr_p + va_p),
                              random_state=seed, stratify=strat[tr_va])
    for i in tr:
        recs[i]["split"] = "train"
    for i in va:
        recs[i]["split"] = "val"
    for i in te:
        recs[i]["split"] = "test"
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clean_dir")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--ratios", default="0.70,0.15,0.15")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    clean = Path(a.clean_dir)
    recs = list(csv.DictReader(open(clean / "splits.csv", encoding="utf-8")))
    ratios = tuple(float(x) for x in a.ratios.split(","))
    assert abs(sum(ratios) - 1.0) < 1e-6

    base_test = {r["stem"] for r in recs if r["split"] == "test"}
    recs = make_split(recs, a.seed, ratios)

    out = Path(a.out) if a.out else clean / "seeds" / f"splits_seed{a.seed}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = list(recs[0].keys())
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(recs, key=lambda r: (r["split"], r["stem"])))

    print("=" * 74)
    print(f"RESPLIT   seed={a.seed}   ratios={a.ratios}")
    print("=" * 74)
    print(f"{'split':<8}{'n':>5}{'grains':>9}{'%non_v':>9}   families")
    for sp in ("train", "val", "test"):
        s = [r for r in recs if r["split"] == sp]
        g = sum(int(r["total"]) for r in s)
        nv = sum(int(r["non_viable"]) for r in s)
        fam = Counter(r["family"] for r in s)
        print(f"{sp:<8}{len(s):>5}{g:>9}{100*nv/max(g,1):>8.1f}%   "
              + " ".join(f"{k}:{v}" for k, v in sorted(fam.items())))

    new_test = {r["stem"] for r in recs if r["split"] == "test"}
    ov = base_test & new_test
    print(f"\ntest images shared with the seed-42 test set: {len(ov)} of {len(new_test)}"
          f"  ({100*len(ov)/len(new_test):.0f}%)")
    print("  Overlap is expected and is not leakage -- each seed is a complete,\n"
          "  independent experiment: its models never see its own test images.\n"
          "  It does mean the three test results are correlated, so report them\n"
          "  as three runs, not as one test set of 225 independent images.")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
