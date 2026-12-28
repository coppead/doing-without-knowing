#!/usr/bin/env python3
"""
clean_hn.py: literal-phrase filter between the raw Hacker News download and the corpus.

The search API matches the words of a multi-word query loosely (any order, with typo
tolerance), so most of what fetch_hn.py downloads does not contain the marker. This step
keeps an item only when at least one of the nine markers appears literally, in lower case,
in its title, story text or comment text, and records the markers found in `_terms`.

Reads data/hn_raw.jsonl (written by fetch_hn.py). Writes data/hn_clean.jsonl, the corpus
every analysis reads. The order of the raw file is kept.
"""
import json
from pathlib import Path

DATA = Path(__file__).parent / "data"
RAW = DATA / "hn_raw.jsonl"
CLEAN = DATA / "hn_clean.jsonl"

TERMS = [
    "solopreneur", "solo founder", "solo entrepreneur", "one person business",
    "one man startup", "indie hacker", "bootstrapped solo", "solo saas",
    "building in public",
]


def main():
    kept = total = 0
    with RAW.open(encoding="utf-8") as src, CLEAN.open("w", encoding="utf-8") as out:
        for line in src:
            if not line.strip():
                continue
            total += 1
            r = json.loads(line)
            blob = " ".join(str(r.get(k) or "") for k in ("title", "story_text", "comment_text")).lower()
            terms = sorted(t for t in TERMS if t in blob)
            if terms:
                r["_terms"] = terms
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                kept += 1
    print(f"{total} raw items, {kept} kept -> {CLEAN}")


if __name__ == "__main__":
    main()
