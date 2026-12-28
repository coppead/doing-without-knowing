#!/usr/bin/env python3
"""
analyze_A10_filter.py — (A10) precisao do filtro de 9 marcadores do HN contra codificacao humana
(R1 Q2). Le data/coding_A10_hn_filter.csv com `is_solo` preenchido pelo codificador (100 docs, 50 pre e
50 pos-choque, semente 42).

Precisao = yes / (yes + no), IC exato de Clopper-Pearson a 95%; `unclear` fica fora do denominador
na medida principal e entra como `no` na medida conservadora (yes / total). Diferenca pre vs pos por
teste exato de Fisher. Quebras por periodo, tipo de documento e marcador que disparou.

Uso: python3 analyze_A10_filter.py [--merge caminho/do/csv/codificado]
  --merge copia `is_solo` e `notes` de um CSV codificado (por exemplo o salvo pelo Excel no Drive,
  que troca as datas para M/D/AAAA) para data/coding_A10_hn_filter.csv, casando por `id`.

Saida: data/validation_A10.json (base do Suplemento S6).
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from scipy.stats import beta, fisher_exact

HERE = Path(__file__).parent
DATA = HERE / "data"
CODED = DATA / "coding_A10_hn_filter.csv"
OUT = DATA / "validation_A10.json"
VALUES = {"yes", "no", "unclear"}


def merge(src):
    coded = {r["id"]: r for r in csv.DictReader(open(src, encoding="utf-8-sig", newline=""))}
    rows = list(csv.DictReader(open(CODED, encoding="utf-8", newline="")))
    assert set(coded) == {r["id"] for r in rows}, "ids do CSV codificado nao batem com o original"
    for r in rows:
        r["is_solo"] = coded[r["id"]]["is_solo"].strip().lower()
        r["notes"] = coded[r["id"]]["notes"].strip()
    with open(CODED, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"merge: {len(rows)} linhas de {src} -> {CODED}", flush=True)


def clopper_pearson(k, n, alpha=0.05):
    lo = beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def precision(rows):
    c = Counter(r["is_solo"] for r in rows)
    yes, no, unc = c["yes"], c["no"], c["unclear"]
    decided = yes + no
    out = {"n": len(rows), "yes": yes, "no": no, "unclear": unc}
    if decided:
        out["precision"] = yes / decided
        out["ci95"] = clopper_pearson(yes, decided)
    out["precision_conservative"] = yes / len(rows)
    out["ci95_conservative"] = clopper_pearson(yes, len(rows))
    return out


def fmt(label, p):
    pr = f"{p['precision']:.1%} [{p['ci95'][0]:.1%}, {p['ci95'][1]:.1%}]" if "precision" in p else "n/a"
    return (f"{label:<24} n={p['n']:>3}  yes={p['yes']:>2} no={p['no']:>2} unclear={p['unclear']:>2}  "
            f"precisao={pr}  conservadora={p['precision_conservative']:.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge")
    args = ap.parse_args()
    if args.merge:
        merge(args.merge)

    rows = list(csv.DictReader(open(CODED, encoding="utf-8", newline="")))
    for r in rows:
        r["is_solo"] = r["is_solo"].strip().lower()
    bad = [r["n"] for r in rows if r["is_solo"] not in VALUES]
    assert not bad, f"is_solo vazio ou fora do vocabulario nas linhas {bad}"

    res = {"overall": precision(rows), "by_period": {}, "by_type": {}, "by_marker": {}}
    print(fmt("geral", res["overall"]))
    for key, field in (("by_period", "period"), ("by_type", "type")):
        for v in sorted({r[field] for r in rows}):
            res[key][v] = precision([r for r in rows if r[field] == v])
            print(fmt(f"{field}={v}", res[key][v]))

    # marcador: um doc pode ter disparado mais de um; conta em cada um
    markers = Counter(m.strip() for r in rows for m in r["matched_terms"].split(";") if m.strip())
    for m, _ in markers.most_common():
        sub = [r for r in rows if m in [x.strip() for x in r["matched_terms"].split(";")]]
        res["by_marker"][m] = precision(sub)
        print(fmt(f"marcador={m}", res["by_marker"][m]))

    pre, pos = res["by_period"]["PRE"], res["by_period"]["POS"]
    _, p = fisher_exact([[pre["yes"], pre["no"]], [pos["yes"], pos["no"]]])
    res["pre_vs_pos_fisher_p"] = float(p)
    print(f"pre vs pos (Fisher, yes/no): p = {p:.3f}", flush=True)

    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
