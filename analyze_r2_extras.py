#!/usr/bin/env python3
"""
analyze_r2_extras.py: tres contas pedidas pela leitura critica da 2a rodada (16/12/2026), sem modelo novo.

1. p do nulo tambem para o polo self nas redes de base (regra original; paineis a, b, c e pos agregado).
2. A escada de reconhecimento numa base so: os posts de construcao da Tabela 1.
3. Atos confirmados por leitura, por instrumento e grupo de verbos (a maquina, o comparador, as outras).
4. Producao simbolica achada por leitura dos dois lados (V_atos e V_escrita; setimo adendo), com Fisher.

Uso: python3 analyze_r2_extras.py [--labels=cod1|consenso] [--jobs=8]   Saida: data/r2_extras_<labels>.json
"""
import csv
import json
import pickle
import sys
from collections import Counter
from multiprocessing import Pool

from openpyxl import load_workbook
from scipy.stats import fisher_exact

from analyze_r2_validation import COMPETENCE, DATA, FILES, AI_NODE, SELF_NODE, TOOL_NODE, SHOCK, d, load_corpus, rate, read, run_one, windows

arg = lambda k, v: next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{k}=")), v)
LABELS, JOBS = arg("labels", "cod1"), int(arg("jobs", "8"))


def self_null(rows):
    P = pickle.load((DATA / "r2_edges_hn.pkl").open("rb"))
    assert P["ids"] == [r["id"] for r in rows]
    win, jobs = windows(rows), []
    for p in ("PRE", "EARLY", "LATE", "POS"):
        lo, hi = win[p]
        ii = [i for i, r in enumerate(rows) if lo <= d(r["date"]) <= hi]
        jobs.append((p, [P["edges"]["r1"][i] for i in ii], [SELF_NODE, AI_NODE, TOOL_NODE], sorted(COMPETENCE), 200))
    with Pool(min(JOBS, 4)) as pool:
        return {r["name"]: {v: {"self": t["frac"][SELF_NODE], "p_self": t["null"][SELF_NODE]["p"]}
                            for v, t in r["table"].items() if "null" in t} for r in pool.imap_unordered(run_one, jobs)}


def ladder():
    out = {}
    for pl in ("hn", "reddit"):
        B = [r for r in map(json.loads, (DATA / f"timing_docs_{pl}.jsonl").open()) if r["date"] >= SHOCK and r["self_acts"] >= 1]
        lab = {str(r["id"]): r for r in map(json.loads, (DATA / "credit_llm.jsonl").open()) if r["platform"] == pl and r["sample"] == "S1"}
        n = len(B)
        named = [r for r in B if r["mentions_ai"]]
        assert all(str(r["id"]) in lab for r in named)
        used = sum(bool(lab[str(r["id"])]["ai_used_own_work"]) for r in named)
        prod = sum(bool(lab[str(r["id"])]["exec_ai"]) for r in named)
        out[pl] = {"building": n, "named": rate(len(named), n), "used_own_work": rate(used, n), "produced": rate(prod, n),
                   "agent": rate(sum(r["ai_acts"] > 0 for r in named), n)}
    return out


def confirmed(rows):
    key = {int(r["n"]): r for r in csv.DictReader((DATA / "coding_R2_key.csv").open())}
    va = read(LABELS, "V_atos", ["agente", "escopo"])
    lab = {(key[n]["doc"], int(key[n]["tok_idx"]), key[n]["verb"]): v["agente"] for n, v in va.items()}
    date_of = {r["id"]: r["date"] for r in rows}
    out, pend = {}, 0
    for a in map(json.loads, (DATA / "r2_acts_hn.jsonl").open()):
        if a["fam"] != "g" or not a["comp"] or date_of[a["doc"]] < SHOCK or a["agent"] in ("other", SELF_NODE):
            continue
        # a familia g normaliza nomes compostos antes do parse, o que pode deslocar o indice do token
        near = [(abs(t - a["tok_idx"]), v) for (dc, t, vb), v in lab.items() if dc == a["doc"] and vb == a["verb"]]
        ok = min(near)[1] if near and min(near)[0] <= 8 else None
        pend += ok is None
        want = "ai" if a["agent"] == AI_NODE else "tool"
        c = out.setdefault(a["agent"], {}).setdefault(a["cls"], {"routed": 0, "confirmed": 0})
        c["routed"] += 1
        c["confirmed"] += ok == want
    return {"by_instrument": out, "without_label": pend}


def hand_symbolic():
    """Atos de producao simbolica que a leitura da a cada instrumento, com a regra do parser ou sem ela.

    Uma frase que esta nas duas folhas conta uma vez, com o rotulo de V_escrita. Base: 330, 81 e 169 atos (S7.1).
    Decimo primeiro adendo (descritivo): `pooled_within_reader` repete a conta juntando as duas leituras da frase
    repetida dentro do mesmo conjunto de rotulos (e de um instrumento se o foi em ao menos uma das leituras)."""
    esc = "coding_R2_escrita_cod1_preenchida.xlsx" if LABELS == "cod1" else FILES[LABELS]
    rows = list(load_workbook(DATA / esc, read_only=True)["V_escrita"].iter_rows(values_only=True))
    c = rows[0].index("agente")
    le = {int(r[0]): r[c].strip().lower() for r in rows[1:] if r[0]}
    ke = {int(r["n"]): r for r in csv.DictReader((DATA / "coding_R2_key_escrita.csv").open())}
    ka = {int(r["n"]): r for r in csv.DictReader((DATA / "coding_R2_key.csv").open())}
    la = {n: v["agente"] for n, v in read(LABELS, "V_atos", ["agente"]).items()}
    docs = {r["id"]: r for r in map(json.loads, (DATA / "r2_docs_hn.jsonl").open())}
    sym = {"code", "program", "write", "draw", "design", "debug"}
    seen, rep, hits = [], [], []
    near = lambda k: next((m for dc, vb, t, m in seen if dc == k["doc"] and vb == k["verb"] and abs(t - int(k["tok_idx"])) <= 8), None)
    for n, k in ke.items():
        seen.append((k["doc"], k["verb"], int(k["tok_idx"]), n))
        hits.append((le[n], k, "escrita", n))
    for n, v in la.items():
        k = ka[n]
        if k["platform"] != "hn" or k["verb"] not in sym or k["date"] < SHOCK:
            continue
        m = near(k)
        if m is not None:
            rep.append({"V_atos": n, "V_escrita": m, "verb": k["verb"], "labels": [v, le[m]]})
            continue
        seen.append((k["doc"], k["verb"], int(k["tok_idx"]), None))
        hits.append((v, k, "atos", n))
    def tally(lab):
        found = {"ai": [], "gen": [], "toolp": []}
        for v, k, src, n in hits:
            v = lab[n] if src == "escrita" else v
            dd = docs[k["doc"]]
            if v == "ai":
                assert dd["m_ai"], (src, n)
                found["ai"].append((src, n, k["verb"], k["agent"]))
            elif v == "tool":
                gen = k["stratum"] == "GEN" if src == "escrita" else "GEN" in (k["agent_g"] + k["agent_gw"])
                if dd["m_gen" if gen else "m_toolp"]:  # fora da base: o post nao cita instrumento dessa classe
                    found["gen" if gen else "toolp"].append((src, n, k["verb"], k["agent"]))
        return found

    found = tally(le)
    base = {"ai": 330, "gen": 81, "toolp": 169}
    x = {i: len(v) for i, v in found.items()}
    lp, moved = dict(le), []
    for r in rep:
        a, e = r["labels"]
        assert not (a in ("ai", "tool") and e in ("ai", "tool") and a != e), r
        if e not in ("ai", "tool") and a in ("ai", "tool"):
            lp[r["V_escrita"]] = a
            moved.append({"V_escrita": r["V_escrita"], "V_atos": r["V_atos"], "from": e, "to": a})
    fp = tally(lp)
    xp = {i: len(v) for i, v in fp.items()}
    fip = lambda i: float(fisher_exact([[xp["ai"], 330 - xp["ai"]], [xp[i], base[i] - xp[i]]])[1])
    fi = lambda a, i: float(fisher_exact([[a, 330 - a], [x[i], base[i] - x[i]]])[1])
    ok = sum(a == AI_NODE for *_, a in found["ai"])
    st = Counter((k["stratum"], le[n]) for n, k in ke.items())
    beside = {v: sum(st[g, v] for g in ("GEN", "TOOLP")) for v in ("tool", "ai")}
    return {"found": found, "x": x, "base": base, "ai_confirmed_routed": ok, "repeated": rep, "beside_instrument_40": beside, "ai_sample_20": st["AI", "ai"],
            "p_both_sides": {i: fi(x["ai"], i) for i in ("gen", "toolp")}, "p_confirmed_only_vs_all_found": {i: fi(ok, i) for i in ("gen", "toolp")},
            "pooled_within_reader": {"x": xp, "moved": moved, "p_both_sides": {i: fip(i) for i in ("gen", "toolp")}}}


if __name__ == "__main__":
    rows = load_corpus("hn")
    res = {"labels": LABELS, "ladder": ladder(), "confirmed": confirmed(rows), "hand_symbolic": hand_symbolic(), "self_null": None}
    old = DATA / f"r2_extras_{LABELS}.json"
    if "--keep-null" in sys.argv and old.exists():
        res["self_null"] = json.loads(old.read_text())["self_null"]
    else:
        res["self_null"] = self_null(rows)
    (DATA / f"r2_extras_{LABELS}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "self_null"}, indent=1))
    for p, t in res["self_null"].items():
        print(p, {v: (x["self"], x["p_self"]) for v, x in t.items() if x["self"] >= .5})
