#!/usr/bin/env python3
"""
analyze_network.py — comparacao ESTRUTURAL de duas redes semanticas (PRE vs POS choque).

A ideia: nao medir so uma metrica, mas caracterizar e comparar a ESTRUTURA das
duas redes agente->acao e ver ONDE ela se rompe atravessando 2022-11-30.

Constroi UM grafo dirigido e ponderado por periodo a partir de triplas sintaticas
sujeito->verbo->objeto (spaCy dependency parsing). Tokens de "eu" -> no <SELF>;
tokens de IA -> no <AI>. Sobre esse objeto roda uma BATERIA estrutural, cada metrica
amarrada a uma predicao Simondon/Stiegler:

  1. SHARE de agencia da competencia (livre de escala) — dos vinculos sujeito->verbo-de-
     oficio, que fracao parte de <SELF> vs <AI>?  Predicao: SELF perde share, AI ganha.
     Com bootstrap CI (a mudanca eh real ou ruido?).
  2. PAPEL/CENTRALIDADE de <SELF> e <AI> (size-matched, pois centralidade depende de N).
     Predicao: <AI> herda a posicao estrutural de agente-do-oficio antes ocupada por <SELF>.
  3. COMUNIDADES (Louvain): em qual cluster vivem os verbos de oficio — junto de <SELF>
     (pre) ou de <AI> (pos)?  Predicao: cluster craft/maestria encolhe; automacao/alavanca cresce.
  4. CORENESS (k-core): o oficio migra do nucleo pra periferia?  (externalizacao stiegleriana)

CONFOUND conhecido: PRE e POS tem tamanhos diferentes e "AI" eh muito mais frequente pos.
Por isso a metrica-tese (1) eh CONDICIONAL (livre de escala) e a centralidade (2) roda em
amostra size-matched. O que NAO fazemos: distancia de grafo inteiro como headline (so diz
"sao diferentes", coisa que ja sabemos — confound puro).

Saida: metricas no stdout + figura data/network_pre_pos.png (duas redes lado a lado).
"""

import html
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import spacy

DATA = Path(__file__).parent / "data" / "hn_clean.jsonl"
OUTFIG = Path(__file__).parent / "data" / "network_pre_pos.png"
SHOCK = "2022-11-30"
SEED = 42
random.seed(SEED)

COMPETENCE = {
    "build", "code", "write", "design", "learn", "make", "create", "develop",
    "program", "ship", "debug", "fix", "draw", "engineer", "architect",
    "implement", "prototype", "craft", "configure", "deploy",
}
SELF = {"i", "we", "me", "us", "myself", "ourselves"}
AI_TOKENS = {
    "ai", "genai", "gpt", "chatgpt", "gpt-4", "gpt4", "claude", "copilot",
    "llm", "llms", "model", "cursor", "codex", "midjourney", "bot", "agent",
    "gemini", "bard", "chatbot",
}
SELF_NODE = "<SELF>"
AI_NODE = "<AI>"
CONTENT_POS = {"NOUN", "PROPN", "VERB", "ADJ"}
STOP_EXTRA = {"be", "have", "do", "thing", "way", "lot", "time", "year", "people",
              "use", "get", "go", "know", "want", "need", "see", "say", "think"}


def clean(text):
    if not text or text == "None":
        return ""
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def node_id(tok):
    """Mapeia token -> id de no, colapsando SELF e IA em super-nos."""
    low = tok.text.lower()
    lem = tok.lemma_.lower()
    if low in SELF or lem in SELF:
        return SELF_NODE
    if low in AI_TOKENS or lem in AI_TOKENS:
        return AI_NODE
    if tok.pos_ in CONTENT_POS and lem not in STOP_EXTRA and len(lem) > 1 and lem.isalpha():
        return lem
    return None


def doc_edges(doc):
    """Extrai triplas sintaticas como arestas dirigidas (src, dst, kind).
    kind: 'agent' = sujeito->verbo ; 'patient' = verbo->objeto."""
    edges = []
    for tok in doc:
        if tok.pos_ != "VERB":
            continue
        vid = node_id(tok)  # o proprio verbo eh um no (se for de conteudo)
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
    return edges


def build_graph(edge_lists):
    """edge_lists: lista de listas de (src,dst,kind) por doc. Retorna DiGraph ponderado."""
    G = nx.DiGraph()
    for edges in edge_lists:
        for src, dst, kind in edges:
            if G.has_edge(src, dst):
                G[src][dst]["weight"] += 1
            else:
                G.add_edge(src, dst, weight=1)
    return G


def competence_agent_share(edge_lists):
    """Dos vinculos sujeito->verbo-de-oficio, conta o sujeito (SELF/AI/outro)."""
    c = Counter()
    for edges in edge_lists:
        for src, dst, kind in edges:
            if kind == "agent" and dst in COMPETENCE:
                if src == SELF_NODE:
                    c["SELF"] += 1
                elif src == AI_NODE:
                    c["AI"] += 1
                else:
                    c["OTHER"] += 1
    return c


def bootstrap_share(edge_lists, n=1000):
    """Bootstrap por documento das fracoes SELF e AI nos atos de competencia."""
    idx = list(range(len(edge_lists)))
    self_fr, ai_fr = [], []
    for _ in range(n):
        samp = [edge_lists[random.choice(idx)] for _ in idx]
        c = competence_agent_share(samp)
        tot = c["SELF"] + c["AI"] + c["OTHER"]
        if tot == 0:
            continue
        self_fr.append(c["SELF"] / tot)
        ai_fr.append(c["AI"] / tot)
    self_fr.sort(); ai_fr.sort()

    def ci(v):
        if not v:
            return (0.0, 0.0)
        return (v[int(0.025 * len(v))], v[int(0.975 * len(v))])

    return ci(self_fr), ci(ai_fr)


def prune(G, min_w=2):
    H = nx.DiGraph()
    for u, v, d in G.edges(data=True):
        if d["weight"] >= min_w:
            H.add_edge(u, v, weight=d["weight"])
    return H


def centralities(G):
    U = G.to_undirected()
    for u, v, d in U.edges(data=True):
        d.setdefault("weight", 1)
    deg = dict(U.degree(weight="weight"))
    try:
        eig = nx.eigenvector_centrality(U, weight="weight", max_iter=1000)
    except Exception:
        eig = {n: 0.0 for n in U}
    try:
        bet = nx.betweenness_centrality(U, weight=None, k=min(300, len(U)) or None, seed=SEED)
    except Exception:
        bet = {n: 0.0 for n in U}
    return deg, eig, bet


def communities(G):
    U = G.to_undirected()
    for u, v, d in U.edges(data=True):
        d.setdefault("weight", 1)
    if U.number_of_edges() == 0:
        return []
    comms = nx.community.louvain_communities(U, weight="weight", seed=SEED)
    return sorted(comms, key=len, reverse=True)


def community_of(comms, node):
    for i, com in enumerate(comms):
        if node in com:
            return i
    return None


def coreness(G):
    U = G.to_undirected()
    U.remove_edges_from(nx.selfloop_edges(U))
    return nx.core_number(U)


# ---------------------------------------------------------------- figura

def draw_panel(ax, G, title):
    """Ego-rede dos verbos de oficio com <SELF> e <AI>."""
    keep = {SELF_NODE, AI_NODE}
    for comp in COMPETENCE:
        if comp in G:
            keep.add(comp)
    sub_nodes = set(keep)
    H = G.subgraph([n for n in G.nodes if n in sub_nodes]).copy()
    H.remove_nodes_from([n for n in list(H.nodes) if H.degree(n) == 0])
    if H.number_of_nodes() == 0:
        ax.set_title(title + "\n(vazio)")
        ax.axis("off")
        return

    pos = nx.spring_layout(H, seed=SEED, k=0.9, weight="weight")
    colors, sizes = [], []
    for n in H.nodes:
        if n == SELF_NODE:
            colors.append("#1f77b4"); sizes.append(1400)
        elif n == AI_NODE:
            colors.append("#d62728"); sizes.append(1400)
        else:
            colors.append("#cccccc"); sizes.append(500)
    ws = [H[u][v]["weight"] for u, v in H.edges]
    mw = max(ws) if ws else 1
    ecolors = []
    for u, v in H.edges:
        if u == SELF_NODE:
            ecolors.append("#1f77b4")
        elif u == AI_NODE:
            ecolors.append("#d62728")
        else:
            ecolors.append("#bbbbbb")
    nx.draw_networkx_nodes(H, pos, node_color=colors, node_size=sizes, ax=ax, alpha=0.9)
    nx.draw_networkx_edges(H, pos, width=[0.5 + 4 * w / mw for w in ws],
                           edge_color=ecolors, alpha=0.6, ax=ax,
                           arrows=True, arrowsize=8, connectionstyle="arc3,rad=0.05")
    nx.draw_networkx_labels(H, pos, font_size=8, ax=ax)
    ax.set_title(title)
    ax.axis("off")


def main():
    rows = [json.loads(l) for l in DATA.open()]
    nlp = spacy.load("en_core_web_sm", disable=["ner"])

    docs = []
    for r in rows:
        txt = (clean(r.get("title")) + ". " +
               clean(r.get("story_text") or r.get("comment_text"))).strip(". ").strip()
        if len(txt) < 5:
            continue
        period = "POS" if r["created_at"][:10] >= SHOCK else "PRE"
        docs.append((txt[:4000], period))

    print(f"parseando {len(docs)} docs...", flush=True)
    edge_lists = {"PRE": [], "POS": []}
    done = 0
    for doc, period in nlp.pipe(docs, batch_size=64, as_tuples=True):
        edge_lists[period].append(doc_edges(doc))
        done += 1
        if done % 1000 == 0:
            print(f"  {done}/{len(docs)}", flush=True)

    print(f"\ndocs: PRE={len(edge_lists['PRE'])}  POS={len(edge_lists['POS'])}")

    G = {p: build_graph(edge_lists[p]) for p in ("PRE", "POS")}
    Gp = {p: prune(G[p], min_w=2) for p in ("PRE", "POS")}

    # ---------- 1. SHARE de agencia da competencia (livre de escala) ----------
    print("\n" + "=" * 64)
    print("1. SHARE DE AGENCIA DA COMPETENCIA  (sujeito->verbo-de-oficio)")
    print("=" * 64)
    print("Predicao Stiegler: SELF perde share relativo; AI ganha.\n")
    for p in ("PRE", "POS"):
        c = competence_agent_share(edge_lists[p])
        tot = c["SELF"] + c["AI"] + c["OTHER"]
        (sl, sh), (al, ah) = bootstrap_share(edge_lists[p], n=500)
        print(f"  {p}: SELF={c['SELF']}  AI={c['AI']}  OUTRO={c['OTHER']}  (tot={tot})")
        if tot:
            print(f"       share SELF = {c['SELF']/tot*100:5.1f}%  [IC95 {sl*100:.1f}–{sh*100:.1f}]")
            print(f"       share AI   = {c['AI']/tot*100:5.1f}%  [IC95 {al*100:.1f}–{ah*100:.1f}]")
        print()

    # ---------- 2. PAPEL / CENTRALIDADE size-matched ----------
    print("=" * 64)
    print("2. PAPEL ESTRUTURAL de <SELF> e <AI>  (size-matched)")
    print("=" * 64)
    print("Predicao: <AI> herda a posicao de agente-do-oficio antes de <SELF>.\n")
    nmin = min(len(edge_lists["PRE"]), len(edge_lists["POS"]))
    for p in ("PRE", "POS"):
        samp = random.sample(edge_lists[p], nmin)
        Gm = prune(build_graph(samp), min_w=2)
        deg, eig, bet = centralities(Gm)

        def rank(node, d):
            if node not in d:
                return "—"
            order = sorted(d, key=d.get, reverse=True)
            return f"{d[node]:.4f} (rank {order.index(node)+1}/{len(order)})"

        print(f"  {p} (n={nmin} docs, |V|={Gm.number_of_nodes()}, |E|={Gm.number_of_edges()})")
        for node, lbl in ((SELF_NODE, "SELF"), (AI_NODE, "AI  ")):
            print(f"    {lbl}: deg={rank(node,deg)}  eig={rank(node,eig)}  bet={rank(node,bet)}")
        print()

    # ---------- 3. COMUNIDADES ----------
    print("=" * 64)
    print("3. COMUNIDADES (Louvain)  — onde vivem os verbos de oficio?")
    print("=" * 64)
    print("Predicao: cluster craft/maestria encolhe; automacao/alavanca cresce.\n")
    for p in ("PRE", "POS"):
        comms = communities(Gp[p])
        cs = community_of(comms, SELF_NODE)
        ca = community_of(comms, AI_NODE)
        print(f"  {p}: {len(comms)} comunidades  | <SELF> no cluster {cs}, <AI> no cluster {ca}")
        comp_in = defaultdict(list)
        for comp in COMPETENCE:
            ci = community_of(comms, comp)
            if ci is not None:
                comp_in[ci].append(comp)
        with_self = comp_in.get(cs, [])
        with_ai = comp_in.get(ca, [])
        print(f"     verbos-oficio junto de <SELF>: {sorted(with_self)}")
        print(f"     verbos-oficio junto de <AI>  : {sorted(with_ai)}")
        # amostra de conteudo do cluster do AI (frames de automacao/alavanca)
        if ca is not None and ca < len(comms):
            sample = [n for n in comms[ca] if n not in (SELF_NODE, AI_NODE)][:18]
            print(f"     amostra cluster <AI>: {sorted(sample)}")
        print()

    # ---------- 4. CORENESS ----------
    print("=" * 64)
    print("4. CORENESS (k-core) — oficio migra do nucleo pra periferia?")
    print("=" * 64)
    print("Predicao Stiegler (externalizacao): saber-fazer sai do nucleo.\n")
    for p in ("PRE", "POS"):
        core = coreness(Gp[p])
        kmax = max(core.values()) if core else 0
        comp_cores = {comp: core[comp] for comp in COMPETENCE if comp in core}
        avg_comp = sum(comp_cores.values()) / max(len(comp_cores), 1)
        print(f"  {p}: k-core max={kmax}  | core(<SELF>)={core.get(SELF_NODE,'—')}  "
              f"core(<AI>)={core.get(AI_NODE,'—')}")
        print(f"     coreness media dos verbos-oficio = {avg_comp:.2f}  "
              f"(normalizado: {avg_comp/max(kmax,1):.2f} do nucleo)")
        print()

    # ---------- figura ----------
    fig, axes = plt.subplots(1, 2, figsize=(18, 9))
    draw_panel(axes[0], Gp["PRE"], f"PRE-choque (<{SHOCK})")
    draw_panel(axes[1], Gp["POS"], f"POS-choque (>={SHOCK})")
    fig.suptitle("Re-fiacao agente->oficio: <SELF> (azul) vs <AI> (vermelho)", fontsize=14)
    plt.tight_layout()
    fig.savefig(OUTFIG, dpi=130, bbox_inches="tight")
    print(f"figura salva: {OUTFIG}")


if __name__ == "__main__":
    main()
