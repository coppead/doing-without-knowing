#!/usr/bin/env python3
"""
make_figure4.py: Figure 5 of the manuscript (Figure 4 until the first revision): annual number of archived posts and comments of
r/indiehackers and r/solopreneur, 2016 to 2024 (every archived item, no keyword filter; the partial
final year is omitted). Reads data/reddit_clean.jsonl (written by fetch_reddit.py) or, without the posts,
data/reddit_index.jsonl (one row per archived item: id, date, community, type; no text).
Output: figuras/fig_4_growth.png and .pdf, and data/fig5_counts.json with the count of every year and community
(the numbers quoted in the note of Figure 5 and in S1.1).
"""
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
DATA, OUT = HERE / "data", HERE / "figuras"
YEARS = list(range(2016, 2025))
# Decimal dates: technical preview of 29 June 2021, 30 November 2022, 14 March 2023. A bar is centered on its
# year, so 1 January of year Y sits at Y - 0.5 and a date is drawn at its decimal value minus 0.5.
MILESTONES = [(2021.49, "Copilot"), (2022.91, "ChatGPT"), (2023.20, "GPT-4")]
COLORS = {"indiehackers": "#3d5a80", "solopreneur": "#b5651d"}


def main():
    c = Counter()
    src = DATA / "reddit_clean.jsonl"
    if not src.exists():                  # pacote publico: o indice traz a comunidade e a data de cada item, sem o texto
        src = DATA / "reddit_index.jsonl"
    for line in src.open():
        r = json.loads(line)
        c[(r["subreddit"].lower(), int(r["created_at"][:4]))] += 1
    for y in YEARS:
        print(y, {s: c[(s, y)] for s in COLORS}, "total", sum(c[(s, y)] for s in COLORS))
    years = sorted({y for _, y in c})
    counts = {str(y): {**{s: c[(s, y)] for s in COLORS}, "total": sum(c[(s, y)] for s in COLORS)} for y in years}
    (DATA / "fig5_counts.json").write_text(json.dumps({"items": sum(c.values()), "by_year": counts}, indent=1), encoding="utf-8")
    OUT.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.3, 3.3), dpi=300)
    bottom = [0] * len(YEARS)
    for sub, col in COLORS.items():
        vals = [c[(sub, y)] for y in YEARS]
        ax.bar(YEARS, vals, bottom=bottom, color=col, width=0.75, label=f"r/{sub}")
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_ylim(0, max(bottom) * 1.12)
    for date, lab in MILESTONES:
        x = date - 0.5
        ax.axvline(x, color="#888", ls="--", lw=0.8)
        ax.text(x - 0.06, ax.get_ylim()[1] * 0.98, lab, rotation=90, ha="right", va="top", fontsize=7.5, color="#555")
    ax.text(YEARS[-1], bottom[-1] * 1.02, f"{bottom[-1]:,}", ha="center", va="bottom", fontsize=8, color="#333")
    ax.set_ylabel("posts and comments per year", fontsize=8)
    ax.tick_params(labelsize=8)
    ax.yaxis.set_major_formatter(lambda v, _: f"{int(v):,}")
    ax.set_xticks(YEARS)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#ddd", ls=":", lw=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_4_growth.png", dpi=300)
    fig.savefig(OUT / "fig_4_growth.pdf")
    print("-> figuras/fig_4_growth.png")


if __name__ == "__main__":
    main()
