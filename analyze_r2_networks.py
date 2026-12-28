#!/usr/bin/env python3
"""
analyze_r2_networks.py — segunda rodada SSHO: todas as corridas de rede (Louvain K=20, nulo de
configuracao ponderado, ablacoes) a partir das arestas de analyze_r2_parse.py.
Registro previo: protocolo datado de 10/11/2026 (S7.1) (PR-1, PR-3, PR-5, PR-6).

Corridas (por corpus):
  repro_*   especificacao r1 (tres polos), para conferir contra data/control_tool_*.json
  pr1_*     quatro polos (SELF, AI, TOOL', GEN), regra original (g) e ampla (gw)
  pr3_*     tres polos da r1 + reroteamento dos verbos de concepcao (c1)
  sens_*    r1 sem texto citado, sem reposts e sem autores automaticos ou nao identificaveis (PR-5)
  llm_*     r1 sem os documentos com marcas de LLM (PR-6)
  pr11_*    regra estrita (s1): sem sujeito passivo, padrao (ii) restrito, sem aresta duplicada
  pr1s_*    quatro polos com o GEN separado em dois nos (NOCODE e ARTEF); exploratorio

Uso:   python3 -u analyze_r2_networks.py hn|reddit [N_NULL=200] [--jobs=16]
Saida: data/r2_network_<label>.json
"""
import json
import gzip
import pickle
import random
import re
import sys
import zlib
from collections import Counter, defaultdict
from datetime import date
from multiprocessing import Pool
from pathlib import Path

import networkx as nx

from analyze_network import SHOCK, COMPETENCE, SELF_NODE, AI_NODE, build_graph, prune
import analyze_control_tool as ct
from analyze_r2_parse import (TOOL_NODE, GEN_NODE, TOOLP_NODE, CONC_IDS, load_corpus)

HERE = Path(__file__).parent
DATA = HERE / "data"
K_OBS, K_NULL = 20, 10
LLM_MARKERS = ["delve", "tapestry", "testament", "seamless", "seamlessly", "game-changer", "ever-evolving",
               "in today's", "it's not just", "not only", "here's the thing", "let's dive", "dive into",
               "navigate", "unlock", "elevate", "streamline", "landscape", "realm", "foster", "harness",
               "crucial", "comprehensive"]


def d(s):
    return date(int(s[:4]), int(s[5:7]), int(s[8:10]))


def windows(docs):
    cutoff = d(SHOCK)
    post_end = max(d(x["date"]) for x in docs if d(x["date"]) >= cutoff)
    L = (post_end - cutoff).days
    pre_start = date.fromordinal(cutoff.toordinal() - L)
    return {"PRE": (pre_start, date.fromordinal(cutoff.toordinal() - 1)), "POS": (cutoff, post_end),
            "EARLY": (cutoff, d("2024-12-31")), "LATE": (d("2025-01-01"), post_end)}  # como na r1


# ----------------------------------------------------------------------------- PR-5 e PR-6
def shingles(text, n=5):
    w = re.findall(r"[a-z0-9']+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(max(len(w) - n + 1, 1))}


def jacc(a, b):
    return len(a & b) / max(len(a | b), 1)


def doc_flags(rows, stored=None):
    """rows: load_corpus(). Devolve {id: {dup, botlike, llm, emdash, lex}} e os limiares de PR-6.
    Sem o texto (pacote publico, Reddit), as marcas que saem do texto (dup, botlike, emdash, lex) vem do arquivo
    gravado por este script (stored); os limiares e a marca llm sao refeitos a partir delas."""
    if rows and "text_r" not in rows[0]:
        flags = json.load(stored.open())
        assert list(flags) == [r["id"] for r in rows]
        return flag_llm(rows, flags)
    flags = {r["id"]: {"dup": False, "botlike": False} for r in rows}
    # reposts: texto normalizado identico (300 primeiros alfanumericos), fica o mais antigo
    seen = {}
    for r in sorted(rows, key=lambda r: (r["date"], r["id"])):
        key = re.sub(r"[^a-z0-9]", "", r["text_r"].lower())[:300]
        if key in seen:
            flags[r["id"]]["dup"] = True
        else:
            seen[key] = r["id"]
    # quase-duplicatas do mesmo autor (Jaccard >= 0,8 em 5-gramas de palavras)
    by_author = defaultdict(list)
    for r in sorted(rows, key=lambda r: (r["date"], r["id"])):
        by_author[r["author"]].append(r)
    cutoff = SHOCK
    for a, rs in by_author.items():
        if a in ("?", "[deleted]") or re.search(r"(bot$|_bot|automod)", a, re.I):
            for r in rs:
                flags[r["id"]]["botlike"] = True
            continue
        if len(rs) < 2:
            continue
        sh = [shingles(r["text_r"]) for r in rs]
        if len(rs) <= 400:
            for j in range(1, len(rs)):
                if any(jacc(sh[j], sh[k]) >= 0.8 for k in range(j) if not flags[rs[k]["id"]]["dup"]):
                    flags[rs[j]["id"]]["dup"] = True
        for per in ("pre", "pos"):
            idx = [k for k, r in enumerate(rs) if (r["date"] < cutoff) == (per == "pre")]
            if len(idx) >= 20:
                pairs = [(i, j) for ii, i in enumerate(idx) for j in idx[ii + 1:]]
                if sum(jacc(sh[i], sh[j]) for i, j in pairs) / len(pairs) >= 0.5:
                    for k in idx:
                        flags[rs[k]["id"]]["botlike"] = True
    # PR-6: indice de marcas de LLM, limiar = percentil 99 no pre-choque
    for r in rows:
        t = r["text_r"]
        low = t.lower()
        nw = max(len(low.split()), 1)
        f = flags[r["id"]]
        f["emdash"] = 1000 * t.count("—") / max(len(t), 1)
        f["lex"] = 1000 * sum(1 for m in LLM_MARKERS if re.search(r"(?<![a-z])" + re.escape(m) + r"(?![a-z])", low)) / nw
    return flag_llm(rows, flags)


def flag_llm(rows, flags):
    pre = [flags[r["id"]] for r in rows if r["date"] < SHOCK]

    def p99(vals):
        vals = sorted(vals)
        return vals[min(int(0.99 * len(vals)), len(vals) - 1)]
    thr = {"emdash": p99([f["emdash"] for f in pre]), "lex": p99([f["lex"] for f in pre]), "n_pre": len(pre)}
    for f in flags.values():
        f["llm"] = bool(f["emdash"] > thr["emdash"] or f["lex"] > thr["lex"])
    return flags, thr


# ----------------------------------------------------------------------------- rede
def run_one(job):
    name, edge_lists, anchors, targets, n_null = job
    rng = random.Random(zlib.crc32(name.encode()))
    G_raw = build_graph(edge_lists)
    G = prune(G_raw, min_w=2)
    U = ct.undirected_weighted(G)
    co, pr = ct.consensus_on(U, anchors, targets, range(K_OBS))
    frac = ct.fractions(co, pr, anchors, targets)
    out = {"name": name, "n_docs": len(edge_lists),
           "graph": {"V": G.number_of_nodes(), "E": G.number_of_edges(),
                     "V_raw": G_raw.number_of_nodes(), "E_raw": G_raw.number_of_edges()},
           "node_stats_pruned": {a: ct.node_edge_stats(G, a) for a in anchors},
           "node_stats_raw": {a: ct.node_edge_stats(G_raw, a) for a in anchors},
           "anchors_present": {a: a in U for a in anchors}, "table": {}}
    # ablacoes: tira cada instrumento, e todos
    inst = [a for a in anchors if a != SELF_NODE]
    abl = {}
    for drop in [[a] for a in inst] + ([inst] if len(inst) > 1 else []):
        H = U.copy()
        H.remove_nodes_from([n for n in drop if n in H])
        rest = [a for a in anchors if a not in drop]
        co_a, pr_a = ct.consensus_on(H, rest, targets, range(K_OBS))
        abl["sem_" + "+".join(drop)] = ct.fractions(co_a, pr_a, rest, targets)
    # nulo
    null = {t: {a: [] for a in anchors} for t in targets}
    for _ in range(n_null):
        Hn = ct.weighted_config_null(U, rng)
        seeds = [rng.randrange(10 ** 9) for _ in range(K_NULL)]
        co_n, pr_n = ct.consensus_on(Hn, anchors, targets, seeds)
        for t in targets:
            if pr_n[t]:
                for a in anchors:
                    null[t][a].append(co_n[t][a] / pr_n[t])
    for t in targets:
        if t not in frac:
            continue
        row = {"frac": frac[t], "w": {a: ct.w(G_raw, a, t) for a in anchors},
               "w_pruned": {a: ct.w(G, a, t) for a in anchors},
               "ablation": {k: v.get(t) for k, v in abl.items()}}
        if n_null and null[t][anchors[0]]:
            row["null"] = {a: {"mean": sum(null[t][a]) / len(null[t][a]),
                               "p": sum(1 for x in null[t][a] if x >= frac[t][a]) / len(null[t][a])}
                           for a in anchors}
        out["table"][t] = row
    return out


def load_edges(name):
    """Arestas por documento gravadas por analyze_r2_parse.py (.pkl). Sem o .pkl (pacote publico, Reddit, cujos posts
    nao sao redistribuidos), le a mesma estrutura de <name>.json.gz."""
    p = DATA / f"{name}.pkl"
    if p.exists():
        return pickle.load(p.open("rb"))
    with gzip.open(DATA / f"{name}.json.gz", "rt", encoding="utf-8") as fh:
        P = json.load(fh)
    return {"ids": P["ids"], "edges": {k: [[tuple(e) for e in doc] for doc in v] for k, v in P["edges"].items()}}


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "hn"
    n_null = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 200
    jobs_n = int(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--jobs=")), "16"))
    rows = load_corpus(label, "base")
    P = load_edges(f"r2_edges_{label}")
    assert P["ids"] == [r["id"] for r in rows]
    rows_s = load_corpus(label, "sens")
    Ps = load_edges(f"r2_edges_{label}_sens")
    assert Ps["ids"] == [r["id"] for r in rows_s]
    win = windows(rows)
    flags, thr = doc_flags(rows, DATA / f"r2_flags_{label}.json")
    flags_s, _ = doc_flags(rows_s, DATA / f"r2_flags_{label}_sens.json")
    chars = lambda r: len(r["text_r"]) if "text_r" in r else r["n_chars"]

    def idx(rs, period, keep=lambda r: True):
        a, b = win[period]
        return [i for i, r in enumerate(rs) if a <= d(r["date"]) <= b and keep(r)]

    comp = sorted(COMPETENCE)
    comp_conc = sorted(COMPETENCE | CONC_IDS)
    A3 = [SELF_NODE, AI_NODE, TOOL_NODE]
    A4 = [SELF_NODE, AI_NODE, TOOLP_NODE, GEN_NODE]
    A5 = [SELF_NODE, AI_NODE, TOOLP_NODE, "<GEN:NOCODE>", "<GEN:ARTEF>"]
    periods = ("PRE", "POS", "EARLY", "LATE") if label == "hn" else ("PRE", "POS")
    jobs, meta = [], {}
    for p in periods:
        ii = idx(rows, p)
        meta[p] = {"window": [str(win[p][0]), str(win[p][1])], "n_docs": len(ii)}
        E = P["edges"]
        jobs.append((f"repro_{p}_r1", [E["r1"][i] for i in ii], A3, comp_conc, 0))
        jobs.append((f"repro_{p}_r1w", [E["r1w"][i] for i in ii], A3, comp, 0))
        jobs.append((f"pr1_{p}_g", [E["g"][i] for i in ii], A4, comp, n_null))
        jobs.append((f"pr1_{p}_gw", [E["gw"][i] for i in ii], A4, comp, n_null))
        jobs.append((f"pr3_{p}_c1", [E["c1"][i] for i in ii], A3, comp_conc, n_null))
        jobs.append((f"pr11_{p}_s1", [E["s1"][i] for i in ii], A3, comp, n_null))          # regra estrita
        jobs.append((f"pr1s_{p}_gs", [E["gs"][i] for i in ii], A5, comp, n_null))           # GEN em dois nos
        # PR-5: sem citacoes (texto), sem reposts, sem autores automaticos ou nao identificaveis
        js = idx(rows_s, p, keep=lambda r: not flags_s[r["id"]]["dup"] and not flags_s[r["id"]]["botlike"])
        meta[p]["sens_n_docs"] = len(js)
        jobs.append((f"sens_{p}_r1", [Ps["edges"]["r1"][i] for i in js], A3, comp, n_null))
        # PR-6: sem os documentos com marcas de LLM
        jl = idx(rows, p, keep=lambda r: not flags[r["id"]]["llm"])
        meta[p]["nollm_n_docs"] = len(jl)
        jobs.append((f"llm_{p}_r1", [E["r1"][i] for i in jl], A3, comp, n_null))
    print(f"corpus={label}  corridas={len(jobs)}  nulo={n_null}  processos={jobs_n}", flush=True)
    res = {}
    with Pool(jobs_n) as pool:
        for k, r in enumerate(pool.imap_unordered(run_one, jobs), 1):
            res[r["name"]] = r
            print(f"  [{k}/{len(jobs)}] {r['name']}: docs={r['n_docs']} V={r['graph']['V']} E={r['graph']['E']}", flush=True)

    # contagens dos filtros (PR-5, PR-6)
    filt = {}
    for p in periods:
        ii = idx(rows, p)
        ids = [rows[i]["id"] for i in ii]
        ids_s = {rows_s[i]["id"] for i in idx(rows_s, p)}
        filt[p] = {"n": len(ids), "dup": sum(flags[i]["dup"] for i in ids),
                   "botlike": sum(flags[i]["botlike"] for i in ids),
                   "llm": sum(flags[i]["llm"] for i in ids),
                   "lost_after_quote_removal": len(set(ids) - ids_s),
                   "chars_base": sum(chars(rows[i]) for i in ii),
                   "chars_sens": sum(chars(r) for r in rows_s if r["id"] in set(ids))}
    out = {"label": label, "n_null": n_null, "periods": meta, "filters": filt, "llm_thresholds": thr, "runs": res}
    (DATA / f"r2_network_{label}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    (DATA / f"r2_flags_{label}.json").write_text(json.dumps(flags, ensure_ascii=False))
    (DATA / f"r2_flags_{label}_sens.json").write_text(json.dumps(flags_s, ensure_ascii=False))
    print(f"json salvo: data/r2_network_{label}.json")

    # conferencia contra a r1
    if label == "hn":
        for p, tag in (("POS", ""), ("EARLY", "_early"), ("LATE", "_late"), ("PRE", "")):
            ref = json.load((DATA / f"control_tool_hn{tag}.json").open())["periods"]["PRE" if p == "PRE" else "POS"]
            mine = res[f"repro_{p}_r1"]
            ok_g = (mine["graph"]["V"], mine["graph"]["E"]) == (ref["graph"]["V"], ref["graph"]["E"])
            diffs = []
            for t, row in ref["table"].items():
                for a in A3:
                    if abs(row["frac"][a] - mine["table"][t]["frac"][a]) > 1e-9:
                        diffs.append((t, a, row["frac"][a], mine["table"][t]["frac"][a]))
            print(f"  conferencia r1 {p}: grafo {'OK' if ok_g else 'DIFERE'} "
                  f"({mine['graph']['V']}/{mine['graph']['E']} vs {ref['graph']['V']}/{ref['graph']['E']}); "
                  f"fracoes {'OK' if not diffs else 'DIFEREM: ' + str(diffs[:6])}")


if __name__ == "__main__":
    main()
