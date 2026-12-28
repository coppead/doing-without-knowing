#!/usr/bin/env python3
"""
analyze_veterans.py — Section 4.2 and S4.2: veterans versus newcomers on Hacker News after the
release (R3 3.5, 7.3). A veteran is an author with at least one document in the pre-release window
(22 May 2019 to 30 November 2022); a newcomer is any other post-release author.
Reads data/timing_docs_hn.jsonl (one row per document, written by analyze_timing_users.py).
Output: stdout + data/veterans_hn.json
"""
import json
from pathlib import Path

from scipy.stats import fisher_exact

from analyze_network import SHOCK

HERE = Path(__file__).parent
DATA = HERE / "data"
PRE_START, POST_END, LATE_START = "2019-05-22", "2026-06-10", "2025-01-01"


def main():
    rows = [json.loads(l) for l in (DATA / "timing_docs_hn.jsonl").open()]
    pre = [r for r in rows if PRE_START <= r["date"] < SHOCK]
    post = [r for r in rows if SHOCK <= r["date"] <= POST_END]
    veterans = {r["author"] for r in pre}
    vet = [r for r in post if r["author"] in veterans]
    new = [r for r in post if r["author"] not in veterans]
    res = {"pre_docs": len(pre), "post_docs": len(post), "veteran_authors": len(veterans & {r["author"] for r in post}),
           "veteran_docs_pre": sum(r["author"] in veterans for r in pre), "veteran_docs_post": len(vet), "newcomer_docs_post": len(new)}

    def share(docs, key):
        return sum(bool(r[key]) for r in docs) / len(docs) if docs else float("nan")

    def fisher(a, b, key):
        x = [[sum(bool(r[key]) for r in a), sum(not r[key] for r in a)], [sum(bool(r[key]) for r in b), sum(not r[key] for r in b)]]
        return fisher_exact(x)[1]

    res["mentions_ai"] = {"veterans": share(vet, "mentions_ai"), "newcomers": share(new, "mentions_ai"), "fisher_p": fisher(vet, new, "mentions_ai")}
    res["ai_act_doc"] = {"veterans": share(vet, "ai_acts"), "newcomers": share(new, "ai_acts"), "fisher_p": fisher(vet, new, "ai_acts")}
    vm = [r for r in vet if r["mentions_ai"]]
    nm = [r for r in new if r["mentions_ai"]]
    res["ai_act_given_mention"] = {"veterans": share(vm, "ai_acts"), "newcomers": share(nm, "ai_acts"), "n": [len(vm), len(nm)]}
    vl = [r for r in vm if r["date"] >= LATE_START]
    nl = [r for r in nm if r["date"] >= LATE_START]
    res["ai_act_given_mention_2025_26"] = {"veterans": share(vl, "ai_acts"), "newcomers": share(nl, "ai_acts"), "n": [len(vl), len(nl)]}
    for k, v in res.items():
        print(f"{k}: {v}")
    (DATA / "veterans_hn.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
