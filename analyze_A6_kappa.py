#!/usr/bin/env python3
"""
analyze_A6_kappa.py — (A6) concordancia entre os rotulos Granite 4.1 de credito a IA e a codificacao
humana cega de um autor (R3 3.6, 7.7). Le a aba `A6_credito` de data/coding_revisao_SSHO.xlsx e o
gabarito data/coding_A6_key.csv (amostra de sample_A6_kappa.py, semente 42).

Kappa de Cohen por rotulo sobre R1+R2 (130 posts sorteados ao acaso), IC 95% por bootstrap de
percentil (2.000 reamostragens dos posts). O modelo e binario; o humano tem `unclear`. Medida
principal: `unclear` fora (so posts decididos); conservadora: `unclear` conta como `no`. Para o tom,
regra de desempate de 27/09: IA usada (`ai_used_own_work` = yes) com tom `none` vira `plain`, como o
O codificador resolveu as seis linhas desse tipo na primeira leitura; a versao sem a regra tambem sai.
Estratos de proposito (E1 hedged, E2 credito sem token, E3 concep_ai): concordancia nos positivos
do modelo. Prevalencia humano vs modelo no R1 (amostra aleatoria do S1, a base das taxas do 4.4).

Uso: python3 analyze_A6_kappa.py [--from caminho/do/xlsx/codificado]
  --from copia a planilha codificada (por exemplo a do Drive) para data/coding_revisao_SSHO.xlsx.

Saida: data/validation_A6.json (Suplemento S6).
"""
import argparse
import csv
import json
import random
import shutil
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook

from analyze_network import SEED

HERE = Path(__file__).parent
DATA = HERE / "data"
XLSX = DATA / "coding_revisao_SSHO.xlsx"
KEY = DATA / "coding_A6_key.csv"
OUT = DATA / "validation_A6.json"
BINARY = ["builds_own", "ai_used_own_work", "exec_ai", "concep_ai", "tool_named"]
TONES = ["none", "plain", "hedged"]
N_BOOT = 2000


def load():
    ws = load_workbook(XLSX, read_only=True)["A6_credito"]
    rows = list(ws.iter_rows(values_only=True))
    head = list(rows[0])
    human = [dict(zip(head, r)) for r in rows[1:] if r[0] is not None]
    key = {int(r["n"]): r for r in csv.DictReader(open(KEY, encoding="utf-8", newline=""))}
    out = []
    for h in human:
        k = key[int(h["n"])]
        assert str(h["id"]) == k["id"], f"id diferente na linha {h['n']}"
        rec = {"n": int(h["n"]), "id": k["id"], "stratum": k["stratum"], "platform": h["platform"]}
        for lab in BINARY + ["ai_tone"]:
            rec[f"h_{lab}"] = str(h[lab]).strip().lower()
            rec[f"m_{lab}"] = k[lab]
        rec["h_ai_tone_raw"] = rec["h_ai_tone"]
        if rec["h_ai_used_own_work"] == "yes" and rec["h_ai_tone"] == "none":
            rec["h_ai_tone"] = "plain"
        out.append(rec)
    assert len(out) == len(key), "planilha e gabarito com tamanhos diferentes"
    return out


def kappa(pairs, cats):
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[c] * cb[c] for c in cats) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else None


def boot_ci(pairs, cats, rng):
    vals = []
    for _ in range(N_BOOT):
        k = kappa([pairs[rng.randrange(len(pairs))] for _ in pairs], cats)
        if k is not None:
            vals.append(k)
    vals.sort()
    return [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]]


def summarize(pairs, cats, rng):
    k = kappa(pairs, cats)
    return {"n": len(pairs), "kappa": k, "ci95": boot_ci(pairs, cats, rng) if k is not None else None,
            "agreement": sum(a == b for a, b in pairs) / len(pairs),
            "confusion_human_model": {f"{a}|{b}": c for (a, b), c in sorted(Counter(pairs).items())}}


def binary_stats(rows, lab, rng):
    raw = [(r[f"h_{lab}"], r[f"m_{lab}"]) for r in rows]
    decided = [(a, b) for a, b in raw if a != "unclear"]
    conserv = [("no" if a == "unclear" else a, b) for a, b in raw]
    res = {"main": summarize(decided, ["yes", "no"], rng),
           "conservative": summarize(conserv, ["yes", "no"], rng),
           "human_unclear": len(raw) - len(decided),
           "model_on_human_unclear": dict(Counter(b for a, b in raw if a == "unclear"))}
    hy = sum(a == "yes" for a, _ in decided)
    my = sum(b == "yes" for _, b in decided)
    both = sum(a == b == "yes" for a, b in decided)
    res["main"]["human_yes"], res["main"]["model_yes"], res["main"]["both_yes"] = hy, my, both
    res["main"]["model_precision"] = both / my if my else None
    res["main"]["model_recall"] = both / hy if hy else None
    return res


def fmt(label, s):
    if s["kappa"] is None:
        return f"  {label:<14} n={s['n']:>3}  kappa n/a  concordancia={s['agreement']:.0%}"
    return (f"  {label:<14} n={s['n']:>3}  kappa={s['kappa']:.2f} [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}]"
            f"  concordancia={s['agreement']:.0%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src")
    args = ap.parse_args()
    if args.src:
        shutil.copyfile(args.src, XLSX)
        print(f"copia: {args.src} -> {XLSX}", flush=True)

    rng = random.Random(SEED)
    rows = load()
    main_rows = [r for r in rows if r["stratum"] in ("R1", "R2")]
    fixed = [r["n"] for r in rows if r["h_ai_tone"] != r["h_ai_tone_raw"]]
    print(f"A6: {len(rows)} posts, {len(main_rows)} em R1+R2; regra de tom aplicada em {len(fixed)}: {fixed}")

    res = {"n_total": len(rows), "n_main": len(main_rows), "strata": dict(Counter(r["stratum"] for r in rows)),
           "tone_rule_rows": fixed, "labels": {}, "rare_strata": {}, "prevalence_R1": {}}

    print("Kappa sobre R1+R2 (principal: sem unclear | conservadora: unclear = no)")
    for lab in BINARY:
        s = binary_stats(main_rows, lab, rng)
        res["labels"][lab] = s
        m = s["main"]
        print(fmt(lab, m) + f"  | conserv. {s['conservative']['kappa']:.2f}  unclear={s['human_unclear']}"
              f"  precisao do modelo={m['model_precision'] if m['model_precision'] is None else round(m['model_precision'], 2)}"
              f"  recall={m['model_recall'] if m['model_recall'] is None else round(m['model_recall'], 2)}")

    for name, field in (("ai_tone", "h_ai_tone"), ("ai_tone_raw", "h_ai_tone_raw")):
        pairs = [(r[field], r["m_ai_tone"]) for r in main_rows]
        res["labels"][name] = {"main": summarize(pairs, TONES, rng)}
        print(fmt(name, res["labels"][name]["main"]))
    # tom so onde os dois dizem que houve uso de IA: plain vs hedged
    used = [(r["h_ai_tone"], r["m_ai_tone"]) for r in main_rows
            if r["h_ai_used_own_work"] == "yes" and r["m_ai_used_own_work"] == "yes"]
    res["labels"]["ai_tone_given_use"] = {"main": summarize(used, TONES, rng)}
    print(fmt("tom|uso", res["labels"]["ai_tone_given_use"]["main"]))

    # estratos de proposito: o humano confirma o positivo do modelo?
    checks = {"E1": ("ai_tone", "hedged"), "E2": ("ai_used_own_work", "yes"), "E3": ("concep_ai", "yes")}
    print("Estratos de proposito (positivos do modelo confirmados pelo humano)")
    for st, (lab, pos) in checks.items():
        sub = [r for r in rows if r[f"m_{lab}"] == pos and r["stratum"] == st]
        allpos = [r for r in rows if r[f"m_{lab}"] == pos]
        c = Counter(r[f"h_{lab}"] for r in allpos)
        res["rare_strata"][st] = {"label": lab, "model_value": pos, "n_stratum": len(sub),
                                  "n_model_positive_all": len(allpos), "human": dict(c)}
        print(f"  {st} {lab}={pos}: estrato {len(sub)}, todos os positivos do modelo {len(allpos)}; humano {dict(c)}")

    # prevalencia no R1 (aleatorio do S1): o modelo super ou subestima as taxas do 4.4?
    r1 = [r for r in rows if r["stratum"] == "R1"]
    print(f"Prevalencia no R1 (n={len(r1)}): humano (yes / decididos; yes / todos) vs modelo")
    for lab in BINARY:
        h = Counter(r[f"h_{lab}"] for r in r1)
        dec = h["yes"] + h["no"]
        m = sum(r[f"m_{lab}"] == "yes" for r in r1)
        res["prevalence_R1"][lab] = {"human_yes": h["yes"], "human_no": h["no"], "human_unclear": h["unclear"],
                                     "model_yes": m, "n": len(r1)}
        print(f"  {lab:<17} humano {h['yes'] / dec:.0%} ({h['yes']}/{dec}); {h['yes'] / len(r1):.0%} de todos;"
              f" unclear {h['unclear']}  | modelo {m / len(r1):.0%} ({m}/{len(r1)})")
    t = Counter(r["h_ai_tone"] for r in r1)
    tm = Counter(r["m_ai_tone"] for r in r1)
    res["prevalence_R1"]["ai_tone"] = {"human": dict(t), "model": dict(tm)}
    print(f"  ai_tone           humano {dict(t)} | modelo {dict(tm)}")

    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
