"""Versão reduzida da planilha de validação do parser (terceiro adendo do plano, 2026-11-25).

Subamostra de data/coding_R2_validacao_parser.xlsx, mantendo o `n` original de cada linha (os gabaritos
coding_R2_key*.csv continuam valendo). Regra, escrita antes de qualquer célula preenchida:
  - censo mantido: todos os atos roteados à máquina no HN (M) e a ferramenta ou comparador (T, G);
  - sorteio com semente 42 dentro do estrato: NA 30, S 15, O 10, NT 10;
  - fora: RM (Reddit), a coluna `sujeito` e a linha n=1 (mostrada como exemplo em 25/11);
  - V_concepcao: as 50 primeiras das 100 (a ordem já era aleatória).
Uso: python3 sample_r2_coding_reduzida.py
"""
import csv
import random
from collections import Counter
from pathlib import Path

from openpyxl import Workbook, load_workbook

from sample_r2_coding import sheet

DATA = Path(__file__).parent / "data"
QUOTA = {"NA": 30, "S": 15, "O": 10, "NT": 10}
N_CONC = 50


def main():
    key = {int(r["n"]): r for r in csv.DictReader((DATA / "coding_R2_key.csv").open())}
    keep, pools = set(), {s: [] for s in QUOTA}
    for n, r in sorted(key.items()):
        st = r["strata"].split("+")
        if n == 1 or "RM" in st:
            continue
        if {"M", "T", "G"} & set(st):
            keep.add(n)
        elif st[0] in pools:
            pools[st[0]].append(n)
    rng = random.Random(42)
    for s, q in QUOTA.items():
        rng.shuffle(pools[s])
        keep.update(pools[s][:q])
    src = load_workbook(DATA / "coding_R2_validacao_parser.xlsx")
    va = [list(r) for r in src["V_atos"].iter_rows(min_row=2, values_only=True)]
    assert all(c is None for r in va for c in r[4:9]), "a planilha original já tem células preenchidas"
    rows = [[r[0], r[1], r[2], r[3], None, None, None, None, r[9], r[10]] for r in va if r[0] in keep]
    vc = [list(r) for r in src["V_concepcao"].iter_rows(min_row=2, values_only=True)][:N_CONC]
    wb = Workbook()
    wb.remove(wb.active)
    sheet(wb, "V_concepcao", ["n", "contexto_antes", "frase (verbo entre [[ ]])", "verbo", "concepcao", "notes",
                              "id", "url"], vc, {"A": 5, "B": 45, "C": 90, "D": 12, "E": 12, "F": 30},
          {"E": ["yes", "no", "unclear"]})
    sheet(wb, "V_atos", ["n", "contexto_antes", "frase (verbo entre [[ ]])", "verbo", "agente", "escopo",
                         "instrumento", "notes", "id", "url"], rows,
          {"A": 5, "B": 45, "C": 90, "D": 12, "E": 12, "F": 12, "G": 16, "H": 30},
          {"E": ["self", "ai", "tool", "other", "not_act", "unclear"],
           "F": ["own", "product", "general", "other"]})
    wb.save(DATA / "coding_R2_validacao_parser_reduzida.xlsx")
    print(f"V_atos={len(rows)} {dict(Counter(key[r[0]]['strata'] for r in rows))}; V_concepcao={len(vc)}")


if __name__ == "__main__":
    main()
