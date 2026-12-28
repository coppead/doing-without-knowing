#!/usr/bin/env python3
"""
analyze_A10_robustness.py — robustez da validacao A10: a rede do HN sem os documentos que so
dispararam o marcador "indie hacker" (precisao humana de 54,5%, o marcador fraco do filtro).

Compara cada rodada do teste de controle (data/control_tool_hn*.json, as mesmas da Tabela S2)
com a rodada gemea sem esses documentos (data/control_tool_hn*_noih.json, gerada por
analyze_control_tool.py --drop-only="indie hacker" com as mesmas janelas):
  (1) volume: docs, atos por agente efetivo, docs que mencionam IA e ferramenta
  (2) polo dominante por verbo, no formato da Tabela S2 (* = supera o nulo, p < 0,05;
      (m) = marginal, 50% a 79% das sementes)
  (3) p do nulo para os verbos da manchete (IA: code, write, craft; ferramenta: deploy, ship,
      configure, create, program)

Saida: data/table_A10_noih.md e stdout.
"""
import json
from pathlib import Path

from make_table_A3 import RUNS, cell

HERE = Path(__file__).parent
DATA = HERE / "data"
OUT = DATA / "table_A10_noih.md"
HN_RUNS = [r for r in RUNS if r[1].startswith("control_tool_hn")]
AI_VERBS = ["code", "write", "craft"]
TOOL_VERBS = ["deploy", "ship", "configure", "create", "program"]


def period(fname, per):
    return json.load((DATA / f"{fname}.json").open())["periods"][per]


def p_null(e, anchor):
    n = ((e or {}).get("null") or {}).get(anchor)
    return None if n is None else n["p"]


def fp(p):
    return "." if p is None else f"{p:.3f}"


def main():
    out = ["# Robustez A10: rede do HN sem os documentos que só dispararam \"indie hacker\"", "",
           "Gerado por `analyze_A10_robustness.py`. Cada par compara a rodada da Tabela S2 (base) com a "
           "gêmea sem esses documentos (sem IH), nas mesmas janelas.", ""]

    out += ["## 1. Volume", "",
            "| Rodada | docs base | docs sem IH | atos IA base | atos IA sem IH | atos ferr. base | "
            "atos ferr. sem IH | docs c/ IA base | docs c/ IA sem IH |",
            "|---|---|---|---|---|---|---|---|---|"]
    for label, fname, per, _ in HN_RUNS:
        b, n = period(fname, per), period(fname + "_noih", per)
        bc, nc = b["agent_counts"], n["agent_counts"]
        out.append(f"| {label} | {b['docs_mentioning']['total']} | {n['docs_mentioning']['total']} | "
                   f"{bc.get('ai', 0)} | {nc.get('ai', 0)} | {bc.get('tool', 0)} | {nc.get('tool', 0)} | "
                   f"{b['docs_mentioning']['ai']} | {n['docs_mentioning']['ai']} |")

    tables = {(fname, per): (period(fname, per)["table"], period(fname + "_noih", per)["table"])
              for _, fname, per, _ in HN_RUNS}
    verbs = sorted(set().union(*[set(b) | set(n) for b, n in tables.values()]))
    out += ["", "## 2. Polo dominante por verbo (base -> sem IH)", "",
            "| Verbo | " + " | ".join(r[0] for r in HN_RUNS) + " |",
            "|---|" + "---|" * len(HN_RUNS)]
    changed = []
    for v in verbs:
        cells = []
        for label, fname, per, _ in HN_RUNS:
            b, n = tables[(fname, per)]
            cb, cn = cell(b.get(v)), cell(n.get(v))
            if cb == cn:
                cells.append(cb)
            else:
                cells.append(f"**{cb} -> {cn}**")
                changed.append((v, label, cb, cn))
        out.append(f"| {v} | " + " | ".join(cells) + " |")

    out += ["", "## 3. Nulo de configuração, verbos da manchete (p base -> p sem IH)", "",
            "| Verbo | Polo | " + " | ".join(r[0] for r in HN_RUNS) + " |",
            "|---|---|" + "---|" * len(HN_RUNS)]
    for verbs_, anchor, name in ((AI_VERBS, "<AI>", "IA"), (TOOL_VERBS, "<TOOL>", "ferramenta")):
        for v in verbs_:
            cells = []
            for _, fname, per, _ in HN_RUNS:
                b, n = tables[(fname, per)]
                cells.append(f"{fp(p_null(b.get(v), anchor))} -> {fp(p_null(n.get(v), anchor))}")
            out.append(f"| {v} | {name} | " + " | ".join(cells) + " |")

    out += ["", "## 4. Células que mudaram", ""]
    out += [f"- {v}, {label}: {cb} -> {cn}" for v, label, cb, cn in changed] or ["- nenhuma"]
    OUT.write_text("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
