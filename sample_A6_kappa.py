#!/usr/bin/env python3
"""
sample_A6_kappa.py — (A6) amostra cega para validacao humana dos rotulos Granite de credito a IA
(R3 3.6, 7.7; R1 Q2). Sorteia de data/credit_llm.jsonl e reconstroi o texto que o Granite leu.

Estratos (semente 42):
  R1 = 110 aleatorios do S1 (censo pos-choque dos docs que mencionam IA)  -> kappa por rotulo
  R2 =  20 aleatorios do S2 (docs sem token de IA)                        -> falsos negativos
  E1 = todos os ai_tone == hedged (rotulo raro, 9 casos)                   -> concordancia positiva
  E2 = todos os S2 com ai_used_own_work (credito sem token, 8 casos)
  E3 = 10 aleatorios de concep_ai (rotulo raro)
Kappa se calcula sobre R1+R2; E1-E3 dao concordancia nos positivos raros. A ordem e embaralhada e
o arquivo de codificacao nao traz rotulo nem estrato; o gabarito fica em data/coding_A6_key.csv.

Saidas: data/coding_A6_credit.csv (cego), data/coding_A6_key.csv (gabarito),
        data/coding_revisao_SSHO.xlsx (A6 + A10 numa planilha so, com listas suspensas).
"""
import csv
import json
import random
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation

from analyze_credit_llm import load_pool
from analyze_network import SEED

HERE = Path(__file__).parent
DATA = HERE / "data"
LABELS = ["builds_own", "ai_used_own_work", "exec_ai", "concep_ai", "tool_named", "ai_tone"]


def url(p):
    if p["platform"] == "hn":
        return f"https://news.ycombinator.com/item?id={p['id']}"
    return f"https://www.reddit.com/r/{p['community']}/comments/{p['id']}/"


def main():
    rng = random.Random(SEED)
    rows = [json.loads(l) for l in (DATA / "credit_llm.jsonl").open()]
    text = {p["id"]: p["text"] for p in load_pool()}
    missing = [r["id"] for r in rows if r["id"] not in text]
    assert not missing, f"sem texto: {missing[:5]}"

    s1 = [r for r in rows if r["sample"] == "S1"]
    s2 = [r for r in rows if r["sample"] == "S2"]
    picked = {}

    def add(group, stratum):
        for r in group:
            picked.setdefault(r["id"], (r, stratum))

    add(rng.sample(s1, 110), "R1")
    add(rng.sample(s2, 20), "R2")
    add([r for r in rows if r["ai_tone"] == "hedged"], "E1")
    add([r for r in s2 if r["ai_used_own_work"]], "E2")
    concep = [r for r in rows if r["concep_ai"] and r["id"] not in picked]
    add(rng.sample(concep, min(10, len(concep))), "E3")

    items = list(picked.values())
    rng.shuffle(items)

    blind_cols = ["n", "id", "platform", "community", "date", "url", "text"] + LABELS + ["notes"]
    key_cols = ["n", "id", "stratum", "sample"] + LABELS
    blind, key = [], []
    for i, (r, stratum) in enumerate(items, 1):
        blind.append({"n": i, "id": r["id"], "platform": r["platform"], "community": r["community"],
                      "date": r["date"], "url": url(r), "text": text[r["id"]],
                      **{k: "" for k in LABELS}, "notes": ""})
        key.append({"n": i, "id": r["id"], "stratum": stratum, "sample": r["sample"],
                    **{k: (r[k] if k == "ai_tone" else ("yes" if r[k] else "no")) for k in LABELS}})

    with (DATA / "coding_A6_credit.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, blind_cols); w.writeheader(); w.writerows(blind)
    with (DATA / "coding_A6_key.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, key_cols); w.writeheader(); w.writerows(key)

    # planilha unica para o codificador: aba A6 e aba A10, com listas suspensas
    wb = Workbook()
    ws = wb.active; ws.title = "A6_credito"
    xl_cols = ["n", "text"] + LABELS + ["notes", "id", "platform", "community", "date", "url"]
    write_sheet(ws, xl_cols, blind, {k: ('"none,plain,hedged"' if k == "ai_tone" else '"yes,no,unclear"')
                                        for k in LABELS})
    a10 = list(csv.DictReader((DATA / "coding_A10_hn_filter.csv").open()))
    ws2 = wb.create_sheet("A10_filtro_HN")
    a10_cols = ["n", "text", "is_solo", "notes", "id", "date", "period", "type", "matched_terms", "url"]
    write_sheet(ws2, a10_cols, a10, {"is_solo": '"yes,no,unclear"'})
    wb.save(DATA / "coding_revisao_SSHO.xlsx")

    from collections import Counter
    print(f"A6: {len(items)} docs; estratos {Counter(s for _, s in items)}")
    for k in LABELS[:-1]:
        print(f"  Granite {k}=yes: {sum(1 for r, _ in items if r[k])}")
    print(f"  Granite ai_tone: {Counter(r['ai_tone'] for r, _ in items)}")


def write_sheet(ws, cols, rows, choices):
    widths = {"n": 5, "text": 80, "url": 20, "notes": 30, "matched_terms": 18}
    ws.append(cols)
    for c in ws[1]:
        c.font = Font(bold=True)
    for r in rows:
        ws.append([r[c] for c in cols])
    for j, c in enumerate(cols, 1):
        letter = ws.cell(1, j).column_letter
        ws.column_dimensions[letter].width = widths.get(c, 12)
        if c in choices:
            dv = DataValidation(type="list", formula1=choices[c], allow_blank=True)
            ws.add_data_validation(dv)
            dv.add(f"{letter}2:{letter}{len(rows) + 1}")
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"


if __name__ == "__main__":
    main()
