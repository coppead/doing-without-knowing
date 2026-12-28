#!/usr/bin/env python3
"""
sample_A10_filter.py: draw of the 100 documents hand-coded for the precision of the nine-marker
filter (Supplement S6.1): 50 from the window before the release and 50 from the window after it,
the two equal-length windows of Figure 2.

One random stream with seed 42: the documents of the first window are shuffled and the first 50
kept, then the same for the second window, then the 100 are shuffled together.

The hand-coded sheet is data/coding_A10_hn_filter.csv and is never written by this script. It
writes the blank form to data/coding_A10_hn_filter_blank.csv and reports whether the draw gives
the same documents, in the same order, as the coded sheet.
"""
import csv
import random
from datetime import date
from pathlib import Path

import analyze_control_tool as ct

DATA = Path(__file__).parent / "data"
CODED = DATA / "coding_A10_hn_filter.csv"
BLANK = DATA / "coding_A10_hn_filter_blank.csv"
SEED = 42
N = 50


def draw():
    rows = ct.corpus_rows("hn")
    day = lambda r: date.fromisoformat(r["date"])
    cut = date.fromisoformat(ct.SHOCK)
    length = (max(day(r) for r in rows) - cut).days
    start = date.fromordinal(cut.toordinal() - length)
    pre = [dict(r, period="PRE") for r in rows if start <= day(r) < cut]
    pos = [dict(r, period="POS") for r in rows if day(r) >= cut]
    rng = random.Random(SEED)
    rng.shuffle(pre)
    rng.shuffle(pos)
    sample = pre[:N] + pos[:N]
    rng.shuffle(sample)
    return sample


def main():
    sample = draw()
    with BLANK.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["n", "id", "date", "period", "matched_terms", "url", "text", "is_solo", "notes"])
        for n, r in enumerate(sample, 1):
            w.writerow([n, r["id"], r["date"], r["period"], "; ".join(sorted(r["terms"])),
                        f"https://news.ycombinator.com/item?id={r['id']}", r["text"][:1500], "", ""])
    print(f"{len(sample)} documents -> {BLANK}")
    if CODED.exists():
        coded = [r["id"] for r in csv.DictReader(CODED.open(encoding="utf-8"))]
        same = coded == [r["id"] for r in sample]
        print("same documents, same order as the hand-coded sheet:", "yes" if same else "NO")
        raise SystemExit(0 if same else 1)


if __name__ == "__main__":
    main()
