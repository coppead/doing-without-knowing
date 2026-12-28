#!/usr/bin/env python3
"""
analyze_network_deleg.py — duas correcoes ao analyze_network.py:

(A) ARESTA DE DELEGACAO. Uma rede sujeito->verbo pura tem um ponto cego: "I use AI to
    build" mantem "I" como sujeito gramatical de "build", entao a delegacao — mecanismo
    central da tese (Stiegler) — fica INVISIVEL e infla o share de SELF. Aqui detectamos
    a construcao de delegacao e emitimos o caminho efetivo  <SELF> --delega--> <AI> --faz--> oficio.
    Com isso medimos a AGENCIA EFETIVA (nao a gramatical):
        SELF_genuino  = sujeito EU, sem delegacao
        AI_efetivo    = IA sujeito direto  OU  delegada (I use AI to ...)

(B) CONSENSO MULTI-SEED nas comunidades. Louvain eh estocastico; "code/craft/design/write
    -> cluster IA" pode ser artefato de seed. Rodamos K seeds e medimos, por verbo de oficio,
    a FRACAO de seeds em que ele co-clusteriza com <AI> vs com <SELF>. So vira afirmacao se
    for estavel (ex.: >0.6).

Reusa a infra de analyze_network.py.
"""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import spacy

from analyze_network import (
    DATA, SHOCK, SEED, COMPETENCE, SELF, AI_TOKENS, SELF_NODE, AI_NODE,
    clean, node_id, build_graph, prune, draw_panel,
)

random.seed(SEED)
OUTFIG = Path(__file__).parent / "data" / "network_pre_pos_deleg.png"

DELEG_VERBS = {
    "use", "let", "have", "ask", "get", "make", "tell", "prompt", "instruct",
    "task", "leverage", "employ", "rely", "delegate", "outsource",
}


def is_ai_tok(tok):
    return tok.text.lower() in AI_TOKENS or tok.lemma_.lower() in AI_TOKENS


def is_self_tok(tok):
    return tok.text.lower() in SELF or tok.lemma_.lower() in SELF


def effective_agent(V):
    """Para um verbo de competencia V, retorna ('ai'|'self'|'other', delegou?).
    Reusa a logica de analyze_delegation.classify, mas devolve agente efetivo."""
    subj = [c for c in V.children if c.dep_ in ("nsubj", "nsubjpass")]
    if any(is_ai_tok(s) for s in subj):
        return "ai", False  # IA sujeito direto
    self_subj = any(is_self_tok(s) for s in subj)

    deleg = False
    head = V.head
    if head is not V and V.dep_ in ("xcomp", "ccomp", "advcl", "acl", "conj", "pcomp"):
        if head.lemma_.lower() in DELEG_VERBS:
            parts = [c for c in head.children
                     if c.dep_ in ("dobj", "obj", "dative", "nsubj", "nsubjpass", "pobj", "attr")]
            for c in head.children:
                if c.dep_ == "prep":
                    parts += list(c.children)
            if any(is_ai_tok(p) for p in parts):
                deleg = True
        if any(is_ai_tok(c) for c in head.children if c.dep_ in ("nsubj", "nsubjpass")):
            deleg = True
    for c in V.children:
        if c.dep_ == "prep" and c.text.lower() in ("with", "by", "via"):
            if any(is_ai_tok(g) for g in c.children):
                deleg = True
        if c.dep_ == "advcl" and c.lemma_.lower() in ("use", "leverage", "employ"):
            if any(is_ai_tok(g) for g in c.children):
                deleg = True

    if deleg:
        return "ai", True
    if self_subj:
        return "self", False
    return "other", False


def doc_edges_deleg(doc):
    """Como doc_edges, mas com aresta efetiva de delegacao.
    Emite (src,dst,kind). kinds: agent / patient / agent_eff / delegate."""
    edges = []
    for tok in doc:
        if tok.pos_ != "VERB":
            continue
        vid = node_id(tok)
        subs = [c for c in tok.children if c.dep_ in ("nsubj", "nsubjpass")]
        objs = [c for c in tok.children if c.dep_ in ("dobj", "obj", "dative", "attr")]
        for s in subs:
            sid = node_id(s)
            if sid and vid and sid != vid:
                edges.append((sid, vid, "agent"))
        for o in objs:
            oid = node_id(o)
            if oid and vid and oid != vid:
                edges.append((vid, oid, "patient"))

        # aresta efetiva so para verbos de competencia
        if tok.lemma_.lower() in COMPETENCE and vid:
            ag, deleg = effective_agent(tok)
            if ag == "ai":
                edges.append((AI_NODE, vid, "agent_eff"))   # IA faz o oficio
                if deleg:
                    edges.append((SELF_NODE, AI_NODE, "delegate"))  # eu delego
    return edges


def effective_share(edge_lists, parsed):
    """Conta agencia efetiva por verbo de competencia (nivel token, do parse)."""
    c = Counter()
    for ag in parsed:
        c[ag] += 1
    return c


def consensus_communities(G, anchors, targets, K=20):
    """Para cada target, fracao de K seeds em que co-clusteriza com cada anchor."""
    U = G.to_undirected()
    for u, v, d in U.edges(data=True):
        d.setdefault("weight", 1)
    co = {t: {a: 0 for a in anchors} for t in targets}
    present = {t: 0 for t in targets}
    for s in range(K):
        comms = nx.community.louvain_communities(U, weight="weight", seed=s)
        n2c = {n: i for i, com in enumerate(comms) for n in com}
        for t in targets:
            if t not in n2c:
                continue
            present[t] += 1
            for a in anchors:
                if a in n2c and n2c[a] == n2c[t]:
                    co[t][a] += 1
    return co, present, K


def main():
    import sys
    # argv: [corpus.jsonl] [subreddit_filter] [label]
    corpus = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA
    subfilter = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else None
    label = sys.argv[3] if len(sys.argv) > 3 else corpus.stem
    global OUTFIG
    OUTFIG = Path(__file__).parent / "data" / f"network_{label}.png"

    rows = [json.loads(l) for l in corpus.open()]
    if subfilter:
        rows = [r for r in rows if r.get("subreddit") == subfilter]
    print(f"corpus={corpus.name}  filtro={subfilter}  label={label}  ({len(rows)} registros)")
    nlp = spacy.load("en_core_web_sm", disable=["ner"])

    docs = []
    for r in rows:
        txt = (clean(r.get("title")) + ". " +
               clean(r.get("story_text") or r.get("comment_text"))).strip(". ").strip()
        if len(txt) < 5:
            continue
        period = "POS" if r["created_at"][:10] >= SHOCK else "PRE"
        docs.append((txt[:4000], period))

    # BALANCEAMENTO: size-match PRE/POS (senao a rede POS so reflete 'a comunidade cresceu')
    pre_docs = [d for d in docs if d[1] == "PRE"]
    pos_docs = [d for d in docs if d[1] == "POS"]
    n = min(len(pre_docs), len(pos_docs))
    if max(len(pre_docs), len(pos_docs)) > 1.5 * n:
        random.shuffle(pre_docs); random.shuffle(pos_docs)
        docs = pre_docs[:n] + pos_docs[:n]
        print(f"  balanceado: PRE={len(pre_docs)}->{n}, POS={len(pos_docs)}->{n} (size-match)")

    print(f"parseando {len(docs)} docs...", flush=True)
    edge_lists = {"PRE": [], "POS": []}
    agency = {"PRE": Counter(), "POS": Counter()}   # SELF_genuino / AI_efetivo / OUTRO
    deleg_examples = []
    done = 0
    for doc, period in nlp.pipe(docs, batch_size=64, as_tuples=True):
        edge_lists[period].append(doc_edges_deleg(doc))
        for tok in doc:
            if tok.pos_ == "VERB" and tok.lemma_.lower() in COMPETENCE:
                ag, deleg = effective_agent(tok)
                if ag == "ai" and deleg:
                    agency[period]["AI_efetivo"] += 1
                    if period == "POS" and len(deleg_examples) < 10:
                        deleg_examples.append(tok.sent.text.strip()[:150])
                elif ag == "ai":
                    agency[period]["AI_efetivo"] += 1
                elif ag == "self":
                    agency[period]["SELF_genuino"] += 1
                else:
                    agency[period]["OUTRO"] += 1
        done += 1
        if done % 1000 == 0:
            print(f"  {done}/{len(docs)}", flush=True)

    print(f"\ndocs: PRE={len(edge_lists['PRE'])}  POS={len(edge_lists['POS'])}")

    # ---------- (A) AGENCIA EFETIVA (com delegacao) ----------
    print("\n" + "=" * 64)
    print("(A) AGENCIA EFETIVA com delegacao  (I use AI to build -> AI faz)")
    print("=" * 64)
    print("Predicao: SELF_genuino perde share; AI_efetivo ganha.\n")
    for p in ("PRE", "POS"):
        c = agency[p]
        tot = c["SELF_genuino"] + c["AI_efetivo"] + c["OUTRO"]
        print(f"  {p}: SELF_genuino={c['SELF_genuino']}  AI_efetivo={c['AI_efetivo']}  "
              f"OUTRO={c['OUTRO']}  (tot={tot})")
        if tot:
            print(f"       share SELF_genuino = {c['SELF_genuino']/tot*100:5.1f}%")
            print(f"       share AI_efetivo   = {c['AI_efetivo']/tot*100:5.1f}%")
        print()
    # comparacao direta com a rede gramatical pura do script anterior
    print("  (no script anterior, sem delegacao: AI ia de 0% -> 2.1%; SELF subia 63->75%)")
    print("  exemplos POS de delegacao capturada:")
    for s in deleg_examples:
        print("    •", s)

    # ---------- grafos efetivos ----------
    G = {p: build_graph(edge_lists[p]) for p in ("PRE", "POS")}
    Gp = {p: prune(G[p], min_w=2) for p in ("PRE", "POS")}

    # ---------- (B) CONSENSO MULTI-SEED das comunidades ----------
    print("\n" + "=" * 64)
    print("(B) CONSENSO MULTI-SEED (K=20) — verbos de oficio co-clusterizam com quem?")
    print("=" * 64)
    print("Fracao de seeds em que cada verbo cai no cluster de <SELF> vs <AI>.")
    print("So eh afirmavel se estavel (>0.6). Grafo COM aresta de delegacao.\n")
    anchors = [SELF_NODE, AI_NODE]
    targets = sorted(COMPETENCE)
    for p in ("PRE", "POS"):
        co, present, K = consensus_communities(Gp[p], anchors, targets, K=20)
        print(f"  --- {p} ---")
        print(f"  {'verbo':<12} {'%seeds c/SELF':>14} {'%seeds c/AI':>12}  {'presente':>9}")
        rows_sorted = sorted(targets, key=lambda t: -(co[t][AI_NODE]))
        for t in rows_sorted:
            if present[t] == 0:
                continue
            ps = co[t][SELF_NODE] / present[t] * 100
            pa = co[t][AI_NODE] / present[t] * 100
            flag = "  <-- com IA" if pa >= 60 else ("  (eu)" if ps >= 60 else "")
            print(f"  {t:<12} {ps:>13.0f}% {pa:>11.0f}%  {present[t]:>6}/{K}{flag}")
        print()

    # ---------- figura efetiva ----------
    fig, axes = plt.subplots(1, 2, figsize=(18, 9))
    draw_panel(axes[0], Gp["PRE"], f"PRE-choque (<{SHOCK})")
    draw_panel(axes[1], Gp["POS"], f"POS-choque (>={SHOCK}) — com delegacao")
    fig.suptitle("Re-fiacao COM delegacao: <SELF> (azul) delega-> <AI> (vermelho) -> oficio",
                 fontsize=14)
    plt.tight_layout()
    fig.savefig(OUTFIG, dpi=130, bbox_inches="tight")
    print(f"figura salva: {OUTFIG}")


if __name__ == "__main__":
    main()
