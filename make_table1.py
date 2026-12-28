#!/usr/bin/env python3
"""
make_table1.py — Tabela 1 do manuscrito revisado (a Tabela 1 submetida virou texto) (R3 4.1, 4.2, 3.8): credito a IA por comunidade
e ano, em tres instrumentos, entre posts de construcao pos-choque.

Posts de construcao (medida deterministica): documento com ao menos um ato de competencia cujo
agente efetivo e o self (data/timing_docs_*.jsonl, de analyze_timing_users.py).
  AI named / tool named: o documento menciona um token de IA / de ferramenta nao-IA.
  AI as agent / tool as agent: ao menos um ato de competencia roteado para a IA / ferramenta.
Medida semantica (Granite 4.1, data/credit_llm.jsonl, rotulos de analyze_credit_llm.py), entre
posts com builds_own, ponderada para a populacao pos-choque como em analyze_credit_summary.py:
  AI credited as producer = exec_ai. Defensive disclosure = ai_tone == hedged entre
  ai_used_own_work (nao ponderado, S1 e censo).

Saida: data/table1_credit.md e data/table1_credit.json.
"""
import json
from collections import defaultdict
from pathlib import Path

from analyze_network import SHOCK

HERE = Path(__file__).parent
DATA = HERE / "data"


def det_rows():
    out = defaultdict(lambda: {"build": 0, "ai_named": 0, "tool_named": 0, "ai_agent": 0, "tool_agent": 0})
    for label in ("hn", "reddit"):
        for line in (DATA / f"timing_docs_{label}.jsonl").open():
            r = json.loads(line)
            if r["date"] < SHOCK or r["self_acts"] < 1:
                continue
            for key in ((label, r["date"][:4]), (label, "all")):
                c = out[key]
                c["build"] += 1
                c["ai_named"] += bool(r["mentions_ai"])
                c["tool_named"] += bool(r["mentions_tool"])
                c["ai_agent"] += r["ai_acts"] > 0
                c["tool_agent"] += r["tool_acts"] > 0
    return out


def sem_rows():
    rows = [json.loads(l) for l in (DATA / "credit_llm.jsonl").open()]
    # pesos como em analyze_credit_summary.py: S1 e censo; S2 = N_resto / n_S2 por plataforma
    pop, n_s2 = defaultdict(int), defaultdict(int)
    for label in ("hn", "reddit"):
        for line in (DATA / f"timing_docs_{label}.jsonl").open():
            r = json.loads(line)
            if r["date"] >= SHOCK and not r["mentions_ai"]:
                pop[label] += 1
    for r in rows:
        if r["sample"] == "S2":
            n_s2[r["platform"]] += 1
    w = {r["id"]: (1.0 if r["sample"] == "S1" else pop[r["platform"]] / max(n_s2[r["platform"]], 1)) for r in rows}
    agg = defaultdict(lambda: {"wb": 0.0, "wexec": 0.0, "used": 0, "hedged": 0})
    for r in rows:
        if r["date"] < SHOCK:
            continue
        keys = [(r["platform"], r["year"]), (r["platform"], "all")]
        for key in keys:
            a = agg[key]
            if r["builds_own"]:
                a["wb"] += w[r["id"]]
                a["wexec"] += w[r["id"]] * bool(r["exec_ai"])
            if r["sample"] == "S1" and r["ai_used_own_work"]:
                a["used"] += 1
                a["hedged"] += r["ai_tone"] == "hedged"
    return agg


def main():
    det, sem = det_rows(), sem_rows()
    keys = [("hn", "2023"), ("hn", "2024"), ("hn", "2025"), ("hn", "2026"), ("hn", "all"),
            ("reddit", "2023"), ("reddit", "2024"), ("reddit", "all")]
    names = {"hn": "Hacker News", "reddit": "Reddit (two communities)"}
    # 2a rodada (R3 Q4): razao "agente por nomeacao" para cada instrumento; plataforma vira linha de grupo
    lines = ["| Platform and year | Building posts (n) | AI named | AI as agent | AI as agent, per post naming it (n) | Non-AI tool named | Non-AI tool as agent | Non-AI tool as agent, per post naming it (n) | AI credited as producer | Defensive disclosure (n) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    res = {}
    last = None
    for key in keys:
        d, s = det[key], sem[key]
        pct = lambda a, b: f"{100 * a / b:.1f}" if b else "n/a"
        frac = lambda a, b: f"{pct(a, b)} ({a}/{b})"
        exec_pct = pct(s["wexec"], s["wb"])
        hedged = frac(s["hedged"], s["used"]) if s["used"] else "n/a"
        res["_".join(key)] = {"build": d["build"], "ai_named": d["ai_named"], "tool_named": d["tool_named"],
                              "ai_agent": d["ai_agent"], "tool_agent": d["tool_agent"],
                              "exec_ai_pct": exec_pct, "hedged": s["hedged"], "ai_users": s["used"]}
        if key[0] != last:
            lines.append(f"| *{names[key[0]]}* |" + " |" * 9)
            last = key[0]
        year = "Nov 2022 to Jun 2026" if key == ("hn", "all") else ("Nov 2022 to Dec 2024" if key == ("reddit", "all") else key[1])
        lines.append(f"| {year} | {d['build']:,} | {pct(d['ai_named'], d['build'])} | {pct(d['ai_agent'], d['build'])} | "
                     f"{frac(d['ai_agent'], d['ai_named'])} | {pct(d['tool_named'], d['build'])} | "
                     f"{pct(d['tool_agent'], d['build'])} | {frac(d['tool_agent'], d['tool_named'])} | {exec_pct} | {hedged} |")
    md = "\n".join(lines)
    (DATA / "table1_credit.md").write_text(md + "\n")
    (DATA / "table1_credit.json").write_text(json.dumps(res, indent=2))
    print(md)


if __name__ == "__main__":
    main()
