#!/usr/bin/env python3
"""
sample_r2_coding.py — segunda rodada SSHO: planilhas de codificacao humana.
Registro previo: protocolo datado de 10/11/2026 (S7.1) (PR-9, PR-10, validade de PR-3).

  data/coding_R2_segundo_codificador.xlsx   (para o SEGUNDO codificador; cega)
      B1_filtro_HN  : os 100 documentos da validacao do filtro (r1, S6.1)
      B2_credito    : os 156 documentos da validacao dos rotulos do modelo (r1, S6.2)
  data/coding_R2_validacao_parser.xlsx      (um codificador basta; cega quanto ao estrato)
      V_atos        : frases com um verbo marcado; quem executa o ato? (precisao e recall das regras)
      V_concepcao   : 100 ocorrencias dos verbos de concepcao; denotam concepcao?
  data/coding_R2_key.csv                    gabarito do pipeline (NAO abrir antes de codificar)

Sorteios com semente 42. Uso: python3 sample_r2_coding.py
"""
import csv
import json
import random
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation

from analyze_network import SHOCK, SEED
from analyze_r2_parse import load_corpus

HERE = Path(__file__).parent
DATA = HERE / "data"
N_SELF, N_OTHER, N_REC_AI, N_REC_TOOL, N_CONC = 60, 40, 100, 40, 100


def sheet(wb, title, header, rows, widths, choices):
    ws = wb.create_sheet(title)
    ws.append(header)
    for c in ws[1]:
        c.font = Font(bold=True)
    for r in rows:
        ws.append(r)
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    for col, opts in choices.items():
        dv = DataValidation(type="list", formula1='"' + ",".join(opts) + '"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{len(rows) + 1}")
    ws.freeze_panes = "A2"
    return ws


def second_coder():
    wb = Workbook()
    wb.remove(wb.active)
    src = load_workbook(DATA / "coding_revisao_SSHO.xlsx")
    a10 = list(src["A10_filtro_HN"].iter_rows(values_only=True))
    h = list(a10[0])
    rows = []
    for r in a10[1:]:
        r = list(r)
        r[h.index("is_solo")] = None
        r[h.index("notes")] = None
        rows.append(r)
    sheet(wb, "B1_filtro_HN", h, rows, {"A": 5, "B": 90, "C": 12, "D": 30}, {"C": ["yes", "no", "unclear"]})
    a6 = list(src["A6_credito"].iter_rows(values_only=True))
    h = list(a6[0])
    lab = ["builds_own", "ai_used_own_work", "exec_ai", "concep_ai", "tool_named", "ai_tone", "notes"]
    rows = []
    for r in a6[1:]:
        r = list(r)
        for k in lab:
            r[h.index(k)] = None
        rows.append(r)
    ch = {c: ["yes", "no", "unclear"] for c in "CDEFG"}
    ch["H"] = ["none", "plain", "hedged"]
    sheet(wb, "B2_credito", h, rows, {"A": 5, "B": 90, "C": 12, "D": 16, "I": 30}, ch)
    wb.save(DATA / "coding_R2_segundo_codificador.xlsx")
    print(f"segundo codificador: B1={len(a10) - 1} docs, B2={len(a6) - 1} docs")


def mark(text, a):
    """Contexto antes, frase com o verbo entre [[ ]], a partir dos offsets do parse."""
    s0, s1, t0 = a["sent_start"], a["sent_end"], a["tok_idx"]
    t1 = t0 + len(a["tok"])
    left, right = max(s0, t0 - 350), min(s1, t1 + 250)
    frase = ("... " if left > s0 else "") + text[left:t0] + "[[" + text[t0:t1] + "]]" + text[t1:right] + (" ..." if right < s1 else "")
    return text[max(0, s0 - 250):s0].strip(), frase.strip()


def parser_validation():
    rng = random.Random(SEED)
    pool, texts, dates = {}, {}, {}
    for label in ("hn", "reddit"):
        rows = load_corpus(label)
        for r in rows:
            texts[(label, r["id"], "r")] = r["text_r"]
            texts[(label, r["id"], "g")] = r["text_g"]
            dates[(label, r["id"])] = r["date"]
        pool[label] = [json.loads(l) for l in (DATA / f"r2_acts_{label}.jsonl").open()]
    post = lambda lab, a: dates[(lab, a["doc"])] >= SHOCK

    def acts(lab, fam):
        return [a for a in pool[lab] if a["fam"] == fam and a["comp"]]

    picked = {}

    def add(lab, a, stratum):
        k = (lab, a["doc"], a["tok_idx"], a["verb"])
        if k in picked:
            picked[k]["strata"].append(stratum)
            if a["fam"] == "g":
                picked[k]["agent_g"], picked[k]["agent_gw"] = a["agent"], a["agent_w"]
            return
        picked[k] = {"lab": lab, "a": a, "strata": [stratum]}
        if a["fam"] == "g":
            picked[k]["agent_g"], picked[k]["agent_gw"] = a["agent"], a["agent_w"]

    hn_r, hn_g, rd_r = acts("hn", "r"), acts("hn", "g"), acts("reddit", "r")
    for a in hn_r:                                        # censos
        if post("hn", a) and a["agent_w"] == "<AI>":
            add("hn", a, "M")
        if a["agent_w"] == "<TOOL>":
            add("hn", a, "T")
    for a in rd_r:
        if post("reddit", a) and a["agent_w"] == "<AI>":
            add("reddit", a, "RM")
    for a in hn_g:
        if a["agent_w"] == "<GEN>":
            add("hn", a, "G")
    hn_post = [a for a in hn_r if post("hn", a)]
    for stratum, cond, n in (("S", lambda a: a["agent"] == "<SELF>" and a["agent_w"] == "<SELF>", N_SELF),
                             ("O", lambda a: a["agent_w"] == "other", N_OTHER),
                             ("NA", lambda a: a["agent_w"] != "<AI>" and a["sent_ai"], N_REC_AI),
                             ("NT", lambda a: a["agent_w"] != "<TOOL>" and a["sent_tool"], N_REC_TOOL)):
        cand = [a for a in hn_post if cond(a)]
        rng.shuffle(cand)
        for a in cand[:n]:
            add("hn", a, stratum)
        print(f"  estrato {stratum}: populacao {len(cand)}, sorteados {min(n, len(cand))}")
    items = list(picked.values())
    rng.shuffle(items)
    rows, key = [], []
    for n, it in enumerate(items, 1):
        a, lab = it["a"], it["lab"]
        ctx, frase = mark(texts[(lab, a["doc"], a["fam"])], a)
        url = (f"https://news.ycombinator.com/item?id={a['doc']}" if lab == "hn"
               else f"https://www.reddit.com/comments/{a['doc'].replace('reddit_', '')}/")
        rows.append([n, ctx, frase, a["tok"], None, None, None, None, None, a["doc"], url])
        key.append({"n": n, "platform": lab, "doc": a["doc"], "tok_idx": a["tok_idx"], "verb": a["verb"],
                    "strata": "+".join(it["strata"]), "fam": a["fam"], "agent": a["agent"], "pat": a["pat"],
                    "agent_w": a["agent_w"], "pat_w": a["pat_w"], "agent_s": a.get("agent_s"),
                    "agent_g": it.get("agent_g"),
                    "agent_gw": it.get("agent_gw"), "parser_subj": a["subj"], "parser_obj": a["obj"],
                    "dep": a["dep"], "head": a["head"], "date": dates[(lab, a["doc"])]})
    wb = Workbook()
    wb.remove(wb.active)
    sheet(wb, "V_atos", ["n", "contexto_antes", "frase (verbo entre [[ ]])", "verbo", "agente", "escopo",
                         "sujeito", "instrumento", "notes", "id", "url"], rows,
          {"A": 5, "B": 45, "C": 90, "D": 12, "E": 12, "F": 12, "G": 12, "H": 16, "I": 30},
          {"E": ["self", "ai", "tool", "other", "not_act", "unclear"],
           "F": ["own", "product", "general", "other"],
           "G": ["self", "ai", "tool", "other", "none"]})
    # V_concepcao
    conc = [a for a in pool["hn"] if a["fam"] == "r" and a["conc"] and post("hn", a)]
    rng2 = random.Random(SEED)
    rng2.shuffle(conc)
    crow, ckey = [], []
    for n, a in enumerate(conc[:N_CONC], 1):
        ctx, frase = mark(texts[("hn", a["doc"], "r")], a)
        crow.append([n, ctx, frase, a["tok"], None, None, a["doc"], f"https://news.ycombinator.com/item?id={a['doc']}"])
        ckey.append({"n": n, "doc": a["doc"], "tok_idx": a["tok_idx"], "verb": a["verb"], "agent": a["agent"]})
    sheet(wb, "V_concepcao", ["n", "contexto_antes", "frase (verbo entre [[ ]])", "verbo", "concepcao", "notes",
                              "id", "url"], crow, {"A": 5, "B": 45, "C": 90, "D": 12, "E": 12, "F": 30},
          {"E": ["yes", "no", "unclear"]})
    wb.save(DATA / "coding_R2_validacao_parser.xlsx")
    with (DATA / "coding_R2_key.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(key[0].keys()))
        w.writeheader()
        w.writerows(key)
    with (DATA / "coding_R2_key_concepcao.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ckey[0].keys()))
        w.writeheader()
        w.writerows(ckey)
    from collections import Counter
    print(f"validacao do parser: V_atos={len(rows)} frases {dict(Counter(k['strata'] for k in key))}; "
          f"V_concepcao={len(crow)} (de {len(conc)} ocorrencias)")


if __name__ == "__main__":
    second_coder()
    parser_validation()
