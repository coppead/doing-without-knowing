#!/usr/bin/env python3
"""
analyze_r2_validation.py — segunda rodada SSHO: validacao humana do parser e das regras (PR-9), do conjunto
de concepcao (PR-3) e rede so com atos validados (PR-12). Com a planilha da segunda pessoa, tambem o kappa.

Rotulos usados: --labels=cod1 (so o primeiro leitor), --labels=acordo (o que os dois leitores deram igual; e o conjunto
principal desde o decimo adendo), --labels=leitor2, --labels=adverso (analyze_r2_readers.py), ou --labels=consenso
(data/coding_R2_consenso.xlsx, se houver reconciliacao).
Uso:   python3 -u analyze_r2_validation.py [--labels=cod1] [--null=200] [--jobs=8]
Saida: data/r2_validation_<labels>.json
"""
import csv
import json
import pickle
import random
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

from openpyxl import load_workbook
from scipy.stats import fisher_exact

from analyze_network import SHOCK, SELF_NODE, AI_NODE, COMPETENCE
from analyze_r2_networks import run_one, windows, d
from analyze_r2_parse import TOOL_NODE, load_corpus

DATA = Path(__file__).parent / "data"
arg = lambda k, v: next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{k}=")), v)
LABELS, N_NULL, JOBS = arg("labels", "cod1"), int(arg("null", "200")), int(arg("jobs", "8"))
FILES = {"cod1": "coding_R2_validacao_parser_reduzida_cod1.xlsx", "consenso": "coding_R2_consenso.xlsx",
         "cod2": "coding_R2_segunda_pessoa_cod2.xlsx",
         # dois leitores sem conversa de consenso (decimo adendo): ver analyze_r2_readers.py
         "acordo": "coding_R2_acordo.xlsx", "leitor2": "coding_R2_leitor2.xlsx", "adverso": "coding_R2_adverso.xlsx",
         "favoravel": "coding_R2_favoravel.xlsx"}
POLE = {AI_NODE: "ai", TOOL_NODE: "tool", "<GEN>": "tool", "<TOOLP>": "tool", SELF_NODE: "self", "other": "other"}


def wilson(x, n, z=1.96):
    if not n:
        return [None, None]
    p = x / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return [max(0, c - h), min(1, c + h)]


def rate(x, n):
    return {"x": x, "n": n, "p": x / n if n else None, "ci": wilson(x, n)}


def read(which, tab, cols):
    ws = load_workbook(DATA / FILES[which], read_only=True)[tab]
    rows = list(ws.iter_rows(values_only=True))
    h = list(rows[0])
    return {int(r[0]): {c: (str(r[h.index(c)]).strip().lower() if r[h.index(c)] is not None else None) for c in cols}
            for r in rows[1:] if r[0] is not None}


def kappa(pairs):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[c] * cb[c] for c in ca) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else None


def kappa_ci(pairs, rng, B=2000):
    ks = sorted(k for k in (kappa([pairs[rng.randrange(len(pairs))] for _ in pairs]) for _ in range(B)) if k is not None)
    return {"n": len(pairs), "kappa": kappa(pairs), "ci": [ks[int(.025 * len(ks))], ks[int(.975 * len(ks)) - 1]],
            "agree": sum(a == b for a, b in pairs) / len(pairs)}


def main():
    out = {"labels": LABELS}
    key = {int(r["n"]): r for r in csv.DictReader((DATA / "coding_R2_key.csv").open())}
    va = read(LABELS, "V_atos", ["agente", "escopo"])
    strata = {n: set(key[n]["strata"].split("+")) for n in va}
    assert all(v["agente"] for v in va.values())

    # 1. precisao por regra (regra original; os seis casos so da regra ampla a parte)
    prec = defaultdict(lambda: defaultdict(Counter))
    for n, v in va.items():
        k = key[n]
        if "M" in strata[n]:
            (prec["ai"][k["pat"]] if k["agent"] == AI_NODE else prec["ai"]["wide only"])[v["agente"]] += 1
        if strata[n] & {"T", "G"}:
            ag, pat = (k["agent_g"], k["pat"]) if "G" in strata[n] and k["agent_g"] else (k["agent"], k["pat"])
            prec["tool"][pat if ag in (TOOL_NODE, "<GEN>") else "wide only"][v["agente"]] += 1
    out["precision"] = {}
    for pole, pats in prec.items():
        tab = {p: {**rate(c[pole], sum(c.values())), "labels": dict(c)} for p, c in sorted(pats.items())}
        allc = sum((c for p, c in pats.items() if p != "wide only"), Counter())
        tab["original rule, all"] = {**rate(allc[pole], sum(allc.values())), "labels": dict(allc)}
        out["precision"][pole] = tab
    s = Counter(v["agente"] for n, v in va.items() if "S" in strata[n])
    out["precision"]["self"] = {**rate(s["self"], sum(s.values())), "labels": dict(s)}
    # escopo dos atos confirmados como da maquina
    out["scope_ai"] = dict(Counter(v["escopo"] for n, v in va.items()
                                   if "M" in strata[n] and key[n]["agent"] == AI_NODE and v["agente"] == "ai"))

    # 2. recall: frases com o instrumento em que nenhuma regra disparou
    rows = load_corpus("hn")
    date_of = {r["id"]: r["date"] for r in rows}
    acts = [json.loads(l) for l in (DATA / "r2_acts_hn.jsonl").open()]
    R = [a for a in acts if a["fam"] == "r" and a["comp"] and date_of[a["doc"]] >= SHOCK]
    lab = {(key[n]["doc"], int(key[n]["tok_idx"]), key[n]["verb"]): v for n, v in va.items()}
    out["recall"] = {}
    for st, pole, node, flag in (("NA", "ai", AI_NODE, "sent_ai"), ("NT", "tool", TOOL_NODE, "sent_tool")):
        c = Counter(v["agente"] for n, v in va.items() if st in strata[n] and not strata[n] & {"M", "T", "G"})
        pop = sum(1 for a in R if a["agent_w"] != node and a[flag])
        miss = rate(c[pole], sum(c.values()))
        # numerador na mesma base da populacao sem regra: atos pos-choque roteados a esse polo pela regra original e
        # confirmados (corrigido em 16/12: para a ferramenta contava tambem atos pre-choque e do comparador)
        tp = sum(1 for x in R if x["agent"] == node and lab[(x["doc"], x["tok_idx"], x["verb"])]["agente"] == pole)
        out["recall"][pole] = {"missed_in_sample": miss, "population_no_rule": pop, "labels": dict(c), "true_found": tp,
                               "recall": tp / (tp + miss["p"] * pop) if tp else None,
                               "recall_ci": [tp / (tp + miss["ci"][1] * pop), tp / (tp + miss["ci"][0] * pop)]}

    # 3. contraste no nivel do ato com os atos validados
    den = {"symbolic": 330, "making": 1767, "operation": 180, "learning": 194}
    M = [a for a in R if a["agent"] == AI_NODE]
    assert len(M) == 60
    val = Counter(a["cls"] for a in M if lab[(a["doc"], a["tok_idx"], a["verb"])]["agente"] == "ai")
    vb = Counter(a["verb"] for a in M if lab[(a["doc"], a["tok_idx"], a["verb"])]["agente"] == "ai")
    f = lambda a, b, c, e: dict(zip(("or", "p"), map(float, fisher_exact([[a, b - a], [c, e - c]]))))
    out["acts"] = {"routed": dict(Counter(a["cls"] for a in M)), "validated": dict(val), "by_verb": dict(vb),
                   "rates": {c: rate(val[c], den[c]) for c in den},
                   "symbolic_vs_GEN": f(val["symbolic"], 330, 0, 81), "symbolic_vs_TOOL": f(val["symbolic"], 330, 0, 169),
                   "symbolic_vs_making": f(val["symbolic"], 330, val["making"], 1767)}
    docs = {a["doc"] for a in M if lab[(a["doc"], a["tok_idx"], a["verb"])]["agente"] == "ai"}
    SB = {a["doc"] for a in R if a["agent"] == SELF_NODE}
    out["ladder"] = {"building_posts_ai_agent": rate(len(docs & SB), 1046), "per_naming": rate(len(docs & SB), 452),
                     "docs_any": len(docs)}

    # 4. conjunto de concepcao
    kc = {int(r["n"]): r for r in csv.DictReader((DATA / "coding_R2_key_concepcao.csv").open())}
    vc = read(LABELS, "V_concepcao", ["concepcao"])
    byv = defaultdict(Counter)
    for n, v in vc.items():
        byv[kc[n]["verb"]][v["concepcao"]] += 1
    tot = sum(byv.values(), Counter())
    out["conception"] = {"all": {**rate(tot["yes"], sum(tot.values())), "labels": dict(tot)},
                         "by_verb": {v: dict(c) for v, c in sorted(byv.items(), key=lambda x: -sum(x[1].values()))}}

    # 5. segunda pessoa: kappa por coluna
    if (DATA / FILES["cod2"]).exists():
        rng = random.Random(42)
        K = {}
        for tab, cols, ref in (("V_atos", ["agente", "escopo"], None), ("V_concepcao", ["concepcao"], None)):
            a, b = read("cod1", tab, cols), read("cod2", tab, cols)
            for c in cols:
                K[c] = kappa_ci([(a[n][c], b[n][c]) for n in b if a[n][c] and b[n][c]], rng)
        out["kappa"] = K

    # 6. PR-12: rede so com atos validados, paineis (b), (c) e pos agregado
    P = pickle.load((DATA / "r2_edges_hn.pkl").open("rb"))
    assert P["ids"] == [r["id"] for r in rows]
    pos = {r: i for i, r in enumerate(P["ids"])}
    win = windows(rows)
    jobs = []
    for variant, ok in (("ai", lambda v: v["agente"] == "ai"),
                        ("ai_own", lambda v: v["agente"] == "ai" and v["escopo"] == "own")):
        E = [list(e) for e in P["edges"]["r1"]]
        n_drop = 0
        for a in M:
            v = lab[(a["doc"], a["tok_idx"], a["verb"])]
            if ok(v):
                continue
            n_drop += 1
            e = E[pos[a["doc"]]]
            rm = [(AI_NODE, a["verb"], "agent_eff")]
            if a["deleg"]:
                rm.append((SELF_NODE, AI_NODE, "delegate"))
            if a["pat"] == "subj":
                rm.append((AI_NODE, a["verb"], "agent"))
            for x in rm:
                assert x in e, (x, a)
                e.remove(x)
            to = {"self": SELF_NODE, "tool": TOOL_NODE}.get(v["agente"])
            if to:
                e.append((to, a["verb"], "agent_eff"))
        out[f"pr12_{variant}_dropped"] = n_drop
        for p in ("EARLY", "LATE", "POS"):
            lo, hi = win[p]
            ii = [i for i, r in enumerate(rows) if lo <= d(r["date"]) <= hi]
            jobs.append((f"pr12_{variant}_{p}", [E[i] for i in ii], [SELF_NODE, AI_NODE, TOOL_NODE], sorted(COMPETENCE), N_NULL))
    with Pool(JOBS) as pool:
        out["networks"] = {}
        for r in pool.imap_unordered(run_one, jobs):
            out["networks"][r["name"]] = r
            print("  rede", r["name"], r["graph"], flush=True)
    (DATA / f"r2_validation_{LABELS}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

    pr = lambda r: f"{r['x']}/{r['n']} = {r['p']:.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]" if r["n"] else "n/a"
    for pole in ("ai", "tool"):
        print("PRECISAO", pole)
        for p, r in out["precision"][pole].items():
            print(f"   {p or '(vazio)':20} {pr(r)}  {r['labels']}")
    print("PRECISAO self", pr(out["precision"]["self"]))
    print("ESCOPO dos atos ai:", out["scope_ai"])
    for pole, r in out["recall"].items():
        print("RECALL", pole, pr(r["missed_in_sample"]), "pop", r["population_no_rule"], "recall", r["recall"], r["recall_ci"])
    print("ATOS", json.dumps(out["acts"], indent=0)[:1500])
    print("ESCADA", out["ladder"])
    print("CONCEPCAO", pr(out["conception"]["all"]), out["conception"]["by_verb"])
    print("KAPPA", out.get("kappa"))
    for name, r in sorted(out["networks"].items()):
        print(name, "forca IA", r["node_stats_pruned"][AI_NODE])
        for t in ("write", "code", "craft", "build", "prototype", "learn", "create", "design"):
            if t in r["table"]:
                row = r["table"][t]
                print(f"   {t:10} self {row['frac'][SELF_NODE]:.2f} IA {row['frac'][AI_NODE]:.2f} ferr {row['frac'][TOOL_NODE]:.2f}"
                      f"  w_IA {row['w'][AI_NODE]}  p_IA {row.get('null', {}).get(AI_NODE, {}).get('p')}")


if __name__ == "__main__":
    main()
