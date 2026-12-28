#!/usr/bin/env python3
"""
analyze_r2_agreement.py: segunda rodada SSHO, concordancia entre os dois codificadores (PR-10 e sexto adendo, item 5).

Passo 1, kappa (antes de qualquer conversa entre os dois):
    python3 analyze_r2_agreement.py kappa
  Le   coding_R2_validacao_parser_reduzida_cod1.xlsx (V_concepcao, V_atos), coding_R2_escrita_cod1_preenchida.xlsx
       (V_escrita), coding_A10_hn_filter.csv (B1; a aba A10 da planilha ficou vazia na 1a rodada), coding_revisao_SSHO.xlsx (B2 =
       A6_credito), coding_A6_key.csv (modelo) e coding_R2_segunda_pessoa_cod2.xlsx.
  Grava r2_agreement.json e coding_R2_desacordos.xlsx (uma aba por folha V_*, so as linhas em que os dois divergem,
       com os dois rotulos e a coluna `consenso` em branco). Nao regrava uma planilha de desacordos que ja exista.
Passo 2, consenso (depois da conversa, com a coluna `consenso` preenchida pelos dois):
    python3 analyze_r2_agreement.py consenso
  Grava coding_R2_consenso.xlsx, que os outros scripts leem com --labels=consenso.

Regras, fixadas antes de existir a planilha da segunda pessoa: kappa de Cohen por coluna; IC 95% por bootstrap de
percentil (2.000, semente 42). V_*: `unclear` e uma categoria. B1 e B2: medida principal so nas linhas que os dois
decidiram (sem `unclear`), como na primeira rodada; a versao com `unclear` como categoria tambem sai. Tom: IA usada com
tom `none` vira `plain`, a regra de 27/09. Nenhum rotulo e corrigido aqui.
Oitavo adendo (25/12): o `escopo` so vai a conversa nas linhas em que o artigo o usa (atos que a regra deu a maquina e que ao
menos um dos dois leu como `ai`); nas outras fica em branco no consenso. O kappa do escopo continua nas 168 linhas.
Opcao: --data=PASTA (para teste com dados simulados).
"""
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation

DATA = Path(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--data=")), Path(__file__).parent / "data"))
COD2 = "coding_R2_segunda_pessoa_cod2.xlsx"
AG = ["self", "ai", "tool", "other", "not_act", "unclear"]
YNU = ["yes", "no", "unclear"]
SHEETS = {"V_concepcao": ("coding_R2_validacao_parser_reduzida_cod1.xlsx", {"concepcao": YNU}),
          "V_atos": ("coding_R2_validacao_parser_reduzida_cod1.xlsx", {"agente": AG, "escopo": ["own", "product", "general", "other"]}),
          "V_escrita": ("coding_R2_escrita_cod1_preenchida.xlsx", {"agente": AG})}
B2 = {"builds_own": YNU, "ai_used_own_work": YNU, "exec_ai": YNU, "concep_ai": YNU, "tool_named": YNU,
      "ai_tone": ["none", "plain", "hedged"]}


def read(path, tab, cols):
    """{n: {coluna: rotulo}}; para com a lista de celulas vazias ou fora das opcoes."""
    rows = list(load_workbook(DATA / path, read_only=True)[tab].iter_rows(values_only=True))
    h, out, bad = list(rows[0]), {}, []
    for r in rows[1:]:
        if r[0] is None:
            continue
        rec = {}
        for c, ok in cols.items():
            v = r[h.index(c)]
            v = str(v).strip().lower() if v is not None else ""
            if v not in ok and not (c == "escopo" and rec.get("agente") == "not_act" and v == ""):
                bad.append(f"n={r[0]} {c}={v or '(vazia)'}")
            rec[c] = v
        out[int(r[0])] = rec
    if bad:
        sys.exit(f"{path} / {tab}: {len(bad)} celulas a conferir com quem codificou: " + "; ".join(bad[:40]))
    return out


def repeated():
    """Frases que estao em V_atos e em V_escrita: [(n em V_atos, n em V_escrita)], pelo documento, verbo e token."""
    at = [r for r in csv.DictReader((DATA / "coding_R2_key.csv").open()) if r["platform"] == "hn"]
    red = read(SHEETS["V_atos"][0], "V_atos", {"agente": AG})  # a planilha reduzida tem 168 das linhas da chave
    es = list(csv.DictReader((DATA / "coding_R2_key_escrita.csv").open()))
    return sorted({(int(x["n"]), int(e["n"])) for e in es for x in at
                   if int(x["n"]) in red and x["doc"] == e["doc"] and x["verb"] == e["verb"] and abs(int(x["tok_idx"]) - int(e["tok_idx"])) <= 8})


def routed_ai():
    """n das linhas de V_atos que a regra (original ou ampla) roteou a maquina: as unicas em que o artigo usa o escopo."""
    return {int(r["n"]) for r in csv.DictReader((DATA / "coding_R2_key.csv").open()) if "M" in r["strata"].split("+")}


def kappa(pairs):
    n = len(pairs)
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[c] * cb[c] for c in ca) / n ** 2
    return (sum(a == b for a, b in pairs) / n - pe) / (1 - pe) if pe < 1 else None


def stats(pairs, rng, B=2000):
    if not pairs:
        return {"n": 0, "kappa": None, "ci": None, "agree": None}
    ks = sorted(k for k in (kappa([pairs[rng.randrange(len(pairs))] for _ in pairs]) for _ in range(B)) if k is not None)
    return {"n": len(pairs), "kappa": kappa(pairs), "agree": sum(a == b for a, b in pairs) / len(pairs),
            "ci": [ks[int(.025 * len(ks))], ks[int(.975 * len(ks)) - 1]] if ks else None,
            "table": {f"{a}|{b}": c for (a, b), c in sorted(Counter(pairs).items())}}


def both(a, b, c, rng):
    pairs = [(a[n][c], b[n][c]) for n in sorted(b)]
    dec = [p for p in pairs if "unclear" not in p]
    return {"main": stats(dec, rng), "with_unclear": stats(pairs, rng), "n_unclear": len(pairs) - len(dec)}


def tone(v):
    return {n: {**r, "ai_tone": "plain" if r["ai_used_own_work"] == "yes" and r["ai_tone"] == "none" else r["ai_tone"]}
            for n, r in v.items()}


def step_kappa():
    rng, out = random.Random(42), {"V": {}, "B1": {}, "B2": {}, "B2_model_vs_cod2": {}}
    M, skipped = routed_ai(), 0
    wb = Workbook()
    wb.remove(wb.active)
    # a mesma frase com rotulos diferentes em duas folhas tambem vai para a conversa, mesmo que os dois concordem em cada folha
    L = {(who, tab): read(src, tab, {"agente": AG}) for tab in ("V_atos", "V_escrita")
         for who, src in (("cod1", SHEETS[tab][0]), ("cod2", COD2))}
    rep, force = repeated(), {"V_atos": set(), "V_escrita": set()}
    for x, e in rep:
        if len({L[w, t][n]["agente"] for w in ("cod1", "cod2") for t, n in (("V_atos", x), ("V_escrita", e))}) > 1:
            force["V_atos"].add(x), force["V_escrita"].add(e)
    out["V"]["repetidas"] = {"n": len(rep), **{w: sum(L[w, "V_atos"][x] == L[w, "V_escrita"][e] for x, e in rep) for w in ("cod1", "cod2")}}
    for tab, (src, cols) in SHEETS.items():
        a, b = read(src, tab, cols), read(COD2, tab, cols)
        assert set(a) == set(b), f"{tab}: linhas diferentes entre os dois codificadores"
        for c in cols:
            pairs = [(a[n][c], b[n][c]) for n in sorted(b) if a[n][c] and b[n][c]]
            out["V"][f"{tab}.{c}"] = stats(pairs, rng)
        text = {int(r[0]): r for r in load_workbook(DATA / COD2, read_only=True)[tab].iter_rows(min_row=2, values_only=True) if r[0]}
        ws = wb.create_sheet(tab)
        ws.append(["n", "coluna", "contexto_antes", "frase (verbo entre [[ ]])", "verbo", "codificador_1", "codificador_2", "consenso"])
        for n in sorted(b):
            for c, ok in cols.items():
                if c == "escopo" and not (n in M and "ai" in (a[n]["agente"], b[n]["agente"])):
                    skipped += a[n][c] != b[n][c]
                    continue
                if a[n][c] != b[n][c] or (c == "agente" and n in force.get(tab, ())):
                    ws.append([n, c, text[n][1], text[n][2], text[n][3], a[n][c], b[n][c], None])
                    dv = DataValidation(type="list", formula1='"' + ",".join(ok) + '"', allow_blank=True)
                    ws.add_data_validation(dv)
                    dv.add(f"H{ws.max_row}")
        for col, w in zip("ABCDEFGH", (6, 11, 60, 70, 12, 14, 14, 14)):
            ws.column_dimensions[col].width = w
        for row in ws.iter_rows():
            for x in row:
                x.alignment = Alignment(wrap_text=True, vertical="top")
                if x.row == 1:
                    x.font = Font(bold=True)
        ws.freeze_panes = "A2"
        out["V"][f"{tab}.n_na_conversa"] = ws.max_row - 1
    out["V"]["escopo_fora_da_conversa"] = skipped

    ref = "coding_revisao_SSHO.xlsx"
    b = read(COD2, "B1_filtro_HN", {"is_solo": YNU})
    a = {int(r["n"]): {"is_solo": r["is_solo"].strip().lower()} for r in
         csv.DictReader((DATA / "coding_A10_hn_filter.csv").open(encoding="utf-8", newline=""))}
    assert all(a[n]["is_solo"] in YNU for n in b)
    out["B1"]["is_solo"] = both(a, b, "is_solo", rng)
    b = tone(read(COD2, "B2_credito", B2))
    a = tone(read(ref, "A6_credito", B2))
    m = {int(r["n"]): r for r in csv.DictReader((DATA / "coding_A6_key.csv").open(encoding="utf-8", newline=""))}
    for c in B2:
        out["B2"][c] = both(a, b, c, rng)
        out["B2_model_vs_cod2"][c] = both(m, b, c, rng)
    (DATA / "r2_agreement.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    des = DATA / "coding_R2_desacordos.xlsx"
    if des.exists():
        print(f"{des.name} ja existe e nao foi regravada")
    else:
        wb.save(des)
        print("->", des)

    f = lambda s: "n/a" if s["kappa"] is None else f"n={s['n']:>3}  kappa {s['kappa']:.2f} [{s['ci'][0]:.2f}, {s['ci'][1]:.2f}]  acordo {s['agree']:.0%}"
    for k, s in out["V"].items():
        print(f"  {k:24}", s if isinstance(s, int) or k == "repetidas" else f(s))
    for part in ("B1", "B2", "B2_model_vs_cod2"):
        for k, s in out[part].items():
            print(f"  {part}.{k:24}", f(s["main"]), f"| unclear {s['n_unclear']}")


def step_consensus():
    M = routed_ai()
    des = load_workbook(DATA / "coding_R2_desacordos.xlsx", read_only=True)
    wb = Workbook()
    wb.remove(wb.active)
    for tab, (src, cols) in SHEETS.items():
        a, b = read(src, tab, cols), read(COD2, tab, cols)
        fix = {(int(r[0]), r[1]): (str(r[7]).strip().lower() if r[7] is not None else "") for r in
               des[tab].iter_rows(min_row=2, values_only=True) if r[0]}
        ws = wb.create_sheet(tab)
        ws.append(["n", *cols])
        for n in sorted(a):
            row = []
            for c, ok in cols.items():
                v = a[n][c]
                if a[n][c] != b[n][c] or (n, c) in fix:
                    v = fix.get((n, c), "")
                    if c == "escopo" and v == "" and (n not in M or row[0] != "ai"):
                        row.append(None)  # escopo sem uso no artigo (oitavo adendo)
                        continue
                    if v not in ok:
                        sys.exit(f"{tab} n={n} {c}: falta o consenso (cod1={a[n][c]}, cod2={b[n][c]})")
                row.append(v)
            ws.append([n, *row])
    got = {t: {r[0]: r[1] for r in wb[t].iter_rows(min_row=2, values_only=True)} for t in ("V_atos", "V_escrita")}
    dif = [f"V_atos n={x} e V_escrita n={e}" for x, e in repeated() if got["V_atos"][x] != got["V_escrita"][e]]
    if dif:
        sys.exit("a mesma frase ficou com dois rotulos no consenso: " + "; ".join(dif))
    wb.save(DATA / "coding_R2_consenso.xlsx")
    print("->", DATA / "coding_R2_consenso.xlsx")
    key = {int(r["n"]): r for r in csv.DictReader((DATA / "coding_R2_key_escrita.csv").open())}
    ws = list(wb["V_escrita"].iter_rows(min_row=2, values_only=True))
    print("V_escrita por grupo e verbo:")
    grp = next(c for c in ("stratum",) if c in next(iter(key.values())))
    for (g, v, lab), c in sorted(Counter((key[n][grp], key[n]["verb"], lab) for n, lab in ws).items()):
        print(f"  {g:10} {v:10} {lab:8} {c}")


if __name__ == "__main__":
    step = next((a for a in sys.argv[1:] if not a.startswith("--")), "")
    {"kappa": step_kappa, "consenso": step_consensus}.get(step, lambda: sys.exit(__doc__))()
