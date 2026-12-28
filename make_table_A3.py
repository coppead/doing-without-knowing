#!/usr/bin/env python3
"""
make_table_A3.py — (A3) consolida a tabela de verbos dos testes de controle (data/control_tool_*.json)
para o Suplemento S2 (R3 3.1, 3.3, 4.3).

(1) Resumo: para cada verbo e cada rodada, o polo dominante (fracao das 20 sementes Louvain >= 0,5),
    com * se o vinculo ao polo IA ou ferramenta supera o nulo de configuracao (p < 0,05).
(2) Detalhe por rodada: fracoes por polo, p do nulo (IA, ferramenta), pesos das arestas diretas
    de cada polo para o verbo, atos atribuidos a IA e a ferramenta.

Saida: data/table_A3_verbs.md e data/table_A3_verbs.csv
"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE / "data"
POLES = {"<SELF>": "self", "<AI>": "AI", "<TOOL>": "tool"}

# (rotulo, arquivo, periodo, descricao)
RUNS = [
    ("HN pre, wide", "control_tool_hn_wideprep", "PRE", "HN, before (2019-05 to 2022-11), wide delegation rule"),
    ("HN post, wide", "control_tool_hn_wideprep", "POS", "HN, after (2022-12 to 2026-06), wide delegation rule"),
    ("HN 2025-26, wide", "control_tool_hn_wideprep_late", "POS", "HN, late sub-period (2025-01 to 2026-06), wide rule"),
    ("HN post, orig.", "control_tool_hn", "POS", "HN, after, original delegation rule"),
    ("HN 2022-24, orig.", "control_tool_hn_early", "POS", "HN, early sub-period (2022-12 to 2024-12), original rule"),
    ("HN 2025-26, orig.", "control_tool_hn_late", "POS", "HN, late sub-period, original rule"),
    ("Reddit post, wide", "control_tool_reddit_wideprep", "POS", "Reddit, after (2022-12 to 2025-06), wide rule"),
]


def load(run):
    _, fname, period, _ = run
    return json.load((DATA / f"{fname}.json").open())["periods"][period]["table"]


def cell(e):
    if e is None:
        return "."
    if e["top"] is None:
        return "none"
    pole = POLES[e["top"]]
    null = e.get("null") or {}
    star = ""
    if pole in ("AI", "tool"):
        p = null.get(e["top"], {}).get("p")
        star = "*" if p is not None and p < 0.05 else ""
    return pole + star + ("" if e["stability"] == "estavel" else " (m)")


def fmt_p(e, a):
    n = (e.get("null") or {}).get(a)
    return "" if n is None else f"{n['p']:.3f}"


def main():
    tables = [load(r) for r in RUNS]
    verbs = sorted(set().union(*tables))
    out = []
    out.append("# Table S2. Verb clusters by pole, period and delegation rule (Hacker News and Reddit)\n")
    out.append("Cell = pole whose community holds the verb in at least 50% of 20 Louvain seeds; "
               "(m) = marginal, 50% to 79% of seeds; none = no pole reaches 50%; . = verb absent. "
               "* = the verb's link to the AI or tool pole exceeds the weighted configuration null "
               "(200 replicates, p < 0.05). Wide rule: delegation prepositions with, by, via, on, in, "
               "through, using, inside, within; original rule: with, by, via.\n")
    out.append("| Verb | " + " | ".join(r[0] for r in RUNS) + " |")
    out.append("|---|" + "---|" * len(RUNS))
    for v in verbs:
        out.append(f"| {v} | " + " | ".join(cell(t.get(v)) for t in tables) + " |")
    out.append("")

    rows_csv = []
    for run, t in zip(RUNS, tables):
        out.append(f"## {run[3]}\n")
        out.append("| Verb | seeds self | seeds AI | seeds tool | p AI | p tool | w self | w AI | w tool | acts AI | acts tool |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for v in sorted(t):
            e = t[v]
            f = e["frac"]
            out.append(f"| {v} | {f['<SELF>']:.2f} | {f['<AI>']:.2f} | {f['<TOOL>']:.2f} | "
                       f"{fmt_p(e, '<AI>')} | {fmt_p(e, '<TOOL>')} | {e['w_self']} | {e['w_ai']} | "
                       f"{e['w_tool']} | {e['acts_ai']} | {e['acts_tool']} |")
            rows_csv.append({"run": run[0], "verb": v, "top": cell(e),
                             "frac_self": f["<SELF>"], "frac_ai": f["<AI>"], "frac_tool": f["<TOOL>"],
                             "p_ai": fmt_p(e, "<AI>"), "p_tool": fmt_p(e, "<TOOL>"),
                             "w_self": e["w_self"], "w_ai": e["w_ai"], "w_tool": e["w_tool"],
                             "acts_ai": e["acts_ai"], "acts_tool": e["acts_tool"]})
        out.append("")

    (DATA / "table_A3_verbs.md").write_text("\n".join(out))
    with (DATA / "table_A3_verbs.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows_csv[0])); w.writeheader(); w.writerows(rows_csv)
    print("\n".join(out[:len(verbs) + 6]))


if __name__ == "__main__":
    main()
