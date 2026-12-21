"""Compare repeated judge runs: per-run scores and row-by-row flips.

Usage (from judge/):
  python compare_runs.py ..\\labels_v3.csv RUN1.csv RUN2.csv ...

Each RUN is a raw judge CSV from judge_eval.py or judge_eval_ia.py (columns
hid, rating, ...). Labels come from the labels file, not the CSV's own label
column. A rating >= --cutoff (default 7) counts as a hit; `follow` is the
truth; `unclear` rows are left out.

Prints, for each run, judge-alone precision/recall on the rows it judged; then
every row whose verdict is not the same in all runs, with each run's verdict.
"""

import argparse
import csv
from pathlib import Path


def hid_key(h):
    """Sort numeric hids as numbers and ids like 'zh-152' by text, then number."""
    head, _, tail = h.rpartition("-")
    return (head, int(tail)) if tail.isdigit() else (h, 0)


def load(path):
    with open(path, encoding="utf-8", newline="") as f:
        return {r["hid"]: float(r["rating"]) for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--cutoff", type=float, default=7)
    a = ap.parse_args()

    with open(a.labels, encoding="utf-8", newline="") as f:
        labels = {r["hid"]: r["label"] for r in csv.DictReader(f) if r["label"] != "unclear"}
    runs = {Path(p).stem: load(p) for p in a.runs}

    print("Judge alone, per run (rows each run judged):")
    for name, rr in runs.items():
        hids = [h for h in rr if h in labels]
        hit = {h: rr[h] >= a.cutoff for h in hids}
        tp = sum(hit[h] and labels[h] == "follow" for h in hids)
        fp = sum(hit[h] and labels[h] != "follow" for h in hids)
        fn = sum(not hit[h] and labels[h] == "follow" for h in hids)
        p = tp / (tp + fp) if tp + fp else float("nan")
        r = tp / (tp + fn) if tp + fn else float("nan")
        print(f"  {name}: TP={tp} FP={fp} FN={fn}  precision={p:.2f} recall={r:.2f}")

    common = sorted(set.intersection(*(set(r) for r in runs.values())) & set(labels), key=hid_key)
    names = list(runs)
    flips = [h for h in common if len({runs[n][h] >= a.cutoff for n in names}) > 1]
    print(f"\n{len(flips)} of {len(common)} rows do not get the same verdict in every run:")
    print("  hid   label                 " + "  ".join(f"{i + 1:>3}" for i in range(len(names))))
    for h in flips:
        marks = "  ".join(f"{'HIT' if runs[n][h] >= a.cutoff else '-':>3}" for n in names)
        print(f"  {h:<5} {labels[h]:<21} {marks}")
    print("\nColumns: " + ", ".join(f"{i + 1}={n}" for i, n in enumerate(names)))


if __name__ == "__main__":
    main()
