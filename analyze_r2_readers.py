#!/usr/bin/env python3
"""
analyze_r2_readers.py: segunda rodada SSHO, os dois leitores sem conversa de consenso (nono e decimo adendos, 25/12/2026).

Grava, a partir das planilhas dos dois leitores, quatro conjuntos de rotulos para V_concepcao, V_atos e V_escrita:
  coding_R2_acordo.xlsx    um rotulo so vale quando os dois leitores, cada um por si, deram o mesmo; onde divergem, o
                           agente e a concepcao ficam `unclear` e o escopo fica `split`. E o conjunto principal.
  coding_R2_leitor2.xlsx   os rotulos do segundo leitor, sozinhos.
  coding_R2_adverso.xlsx   a combinacao menos favoravel ao artigo: o ato e da maquina so se os dois o deram a maquina; e de
                           uma ferramenta se ao menos um deu; `own` e concepcao `yes` so se os dois.
  coding_R2_favoravel.xlsx o inverso (o "melhor caso" do nono adendo): o ato e da maquina se ao menos um leitor o deu a
                           maquina; e de uma ferramenta so se os dois; `own` e concepcao `yes` se ao menos um.
Frases repetidas (as seis que estao em V_atos e em V_escrita): juntam-se as duas leituras de cada leitor, e a frase recebe
o mesmo rotulo nas duas folhas. No acordo, ela e de um instrumento se cada leitor a deu a esse instrumento em ao menos
uma das leituras. Nenhum rotulo e corrigido nem criado: so se combinam os que os leitores deram.

Depois: analyze_r2_validation.py e analyze_r2_extras.py com --labels=acordo|leitor2|adverso|favoravel; em seguida
`python3 analyze_r2_readers.py tabela`, que grava data/r2_readers.json (a tabela de sensibilidade de S9).
"""
import json
import sys
from pathlib import Path

from openpyxl import Workbook
from scipy.stats import fisher_exact

import analyze_r2_agreement as g

DATA = g.DATA
SETS = {"acordo": "coding_R2_acordo.xlsx", "leitor2": "coding_R2_leitor2.xlsx", "adverso": "coding_R2_adverso.xlsx",
        "favoravel": "coding_R2_favoravel.xlsx"}
INST = ("ai", "tool")


def agent(a, b, mode):
    if mode == "leitor2":
        return b
    if a == b:
        return a
    if mode == "adverso":
        if "tool" in (a, b):
            return "tool"
        if "ai" in (a, b):
            return b if a == "ai" else a
    if mode == "favoravel":
        if "ai" in (a, b):
            return "ai"
        if "tool" in (a, b):
            return b if a == "tool" else a
    return "unclear"


def pooled(r1, r2, mode):
    """Frase repetida: r1 e r2 sao os conjuntos de rotulos de cada leitor nas duas leituras."""
    if mode == "adverso":
        if "tool" in r1 | r2:
            return "tool"
        if "ai" in r1 and "ai" in r2:
            return "ai"
    elif mode == "favoravel":
        if "ai" in r1 | r2:
            return "ai"
        if "tool" in r1 and "tool" in r2:
            return "tool"
    else:
        hit = [x for x in INST if x in r1 and x in r2]
        if hit:
            return hit[0]
    common = sorted((r1 & r2) - set(INST))
    return common[0] if common else "unclear"


def other(a, b, mode, pos, split):
    if mode == "leitor2":
        return b
    if a == b:
        return a
    if mode == "adverso" and pos in (a, b):
        return b if a == pos else a
    if mode == "favoravel" and pos in (a, b):
        return pos
    return split


def labels():
    A = {t: g.read(src, t, cols) for t, (src, cols) in g.SHEETS.items()}
    B = {t: g.read(g.COD2, t, cols) for t, (src, cols) in g.SHEETS.items()}
    rep = g.repeated()
    for mode, name in SETS.items():
        out = {t: {n: {} for n in A[t]} for t in A}
        for t, (src, cols) in g.SHEETS.items():
            for n in A[t]:
                for c in cols:
                    a, b = A[t][n][c], B[t][n][c]
                    out[t][n][c] = (agent(a, b, mode) if c == "agente" else
                                    other(a or "other", b or "other", mode, "own", "split") if c == "escopo" else
                                    other(a, b, mode, "yes", "unclear"))
        if mode != "leitor2":
            for x, e in rep:
                r1 = {A["V_atos"][x]["agente"], A["V_escrita"][e]["agente"]}
                r2 = {B["V_atos"][x]["agente"], B["V_escrita"][e]["agente"]}
                out["V_atos"][x]["agente"] = out["V_escrita"][e]["agente"] = pooled(r1, r2, mode)
        wb = Workbook()
        wb.remove(wb.active)
        for t, (src, cols) in g.SHEETS.items():
            ws = wb.create_sheet(t)
            ws.append(["n", *cols])
            for n in sorted(out[t]):
                ws.append([n, *(out[t][n][c] for c in cols)])
        wb.save(DATA / name)
        print("->", name, {t: sum(A[t][n][c] != B[t][n][c] for n in A[t] for c in cols) for t, (s, cols) in g.SHEETS.items()})


def table():
    J = lambda n: json.loads((DATA / n).read_text())
    fi = lambda a, n, b, m: float(fisher_exact([[a, n - a], [b, m - b]])[1])
    out = {}
    for s in ("cod1", "leitor2", "acordo", "adverso", "favoravel"):
        V, X = J(f"r2_validation_{s}.json"), J(f"r2_extras_{s}.json")
        H, pa, sy = X["hand_symbolic"], V["precision"]["ai"]["original rule, all"], V["acts"]["validated"].get("symbolic", 0)
        fig = sum(1 for src, n, verb, ag in H["found"]["toolp"] if src == "atos")  # ato simbolico de ferramenta ja em V_atos
        out[s] = {"precision_ai": {k: pa[k] for k in ("x", "n", "p", "ci")}, "precision_tool": {k: V["precision"]["tool"]["original rule, all"][k] for k in ("x", "n", "p", "ci")},
                  "missed_ai": V["recall"]["ai"]["missed_in_sample"], "recall_ai": V["recall"]["ai"]["recall"],
                  "symbolic_confirmed": sy, "p_conf_gen": fi(sy, 330, 0, 81), "p_conf_toolp": fi(sy, 330, 0, 169),
                  "hand": H["x"], "p_hand_gen": H["p_both_sides"]["gen"], "p_hand_toolp": H["p_both_sides"]["toolp"],
                  "beside_40": H["beside_instrument_40"], "ai_sample_20": H["ai_sample_20"], "found": H["found"],
                  "conception_yes": V["conception"]["all"], "scope_ai": V["scope_ai"],
                  "making_confirmed": {i: X["confirmed"]["by_instrument"][i]["making"] for i in ("<AI>", "<GEN>", "<TOOLP>")},
                  "write_LATE": {k: V["networks"][f"pr12_ai_LATE"]["table"]["write"][k] for k in ("frac", "null") if k in V["networks"]["pr12_ai_LATE"]["table"]["write"]}}
    (DATA / "r2_readers.json").write_text(json.dumps(out, indent=1))
    for s, o in out.items():
        print(f"{s:8} precisao IA {o['precision_ai']['x']}/{o['precision_ai']['n']}  simbolicos confirmados {o['symbolic_confirmed']} (p {o['p_conf_gen']:.3f}, {o['p_conf_toolp']:.4f})  "
              f"leitura {o['hand']} (p {o['p_hand_gen']:.3f}, {o['p_hand_toolp']:.4f})  concepcao {o['conception_yes']['x']}/{o['conception_yes']['n']}")


if __name__ == "__main__":
    {"rotulos": labels, "tabela": table}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
