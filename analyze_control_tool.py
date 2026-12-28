#!/usr/bin/env python3
"""
analyze_control_tool.py — TESTE DE CONTROLE pedido pelo Revisor 3 do SSHO (itens 3.4, 4.4,
7.1 e "major concern" 4): o polo maquina atrai verbos de execucao porque eh IA, ou apenas
porque eh FERRAMENTA (o substantivo novo que verbos de execucao passam a tomar)?

Introduz um terceiro polo <TOOL> — instrumentos NAO-IA presentes nos dois periodos
(ambiente de desenvolvimento, pagamento, hospedagem, construtores) — com EXATAMENTE as
mesmas regras do polo <AI>: colapso de mencoes num super-no, agencia efetiva, e
reroteamento por delegacao ("I used Webflow to build the site" -> TOOL faz).

Para cada corpus (HN ou Reddit; filtro unificado de 9 termos; janelas equalizadas como na
Figura 2; medida limpa de analyze_clean):
  (1) VOLUME: atos de competencia por agente efetivo (self/ai/tool/other), atos de
      ferramenta por subgrupo, docs que mencionam IA / ferramenta, arestas de <AI> e <TOOL>
      (grafo bruto e podado)
  (2) CONSENSO Louvain K=20 com TRES ancoras (SELF, AI, TOOL), PRE e POS
  (3) o mesmo com as ferramentas SEPARADAS por subgrupo (evita hub artificial)
  (4) MODELO NULO (config ponderado, N replicas, K=10) para os vinculos verbo<->AI e
      verbo<->TOOL
  (5) ABLACOES: sem <AI>, sem <TOOL>, sem ambos — onde caem os verbos?
  (6) TABELA DE VERBOS: fracoes por ancora, pesos das arestas, rotulo de estabilidade

Uso:  python3 -u analyze_control_tool.py hn|reddit [N_NULL=200] [--fullpre] [--wideprep]
      [--pos-start=AAAA-MM-DD] [--pos-end=AAAA-MM-DD] [--tag=nome] [--drop-only="indie hacker"]
Saida: stdout + data/control_tool_<label>.json
"""

import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import networkx as nx
import spacy

from analyze_network import (
    SHOCK, SEED, COMPETENCE, SELF_NODE, AI_NODE, CONTENT_POS, STOP_EXTRA,
    clean, build_graph, prune,
)
from analyze_network_deleg import DELEG_VERBS
from analyze_clean import passes_term_filter, matched_terms, is_ai_clean, is_self_clean, is_competence

HERE = Path(__file__).parent
TOOL_NODE = "<TOOL>"
K_OBS = 20
K_NULL = 10
DELEG_PREPS = {"with", "by", "via"}          # regra original (analyze_clean)
WIDE_PREPS = {"with", "by", "via", "on", "in", "through", "using", "inside", "within"}
PREPS = DELEG_PREPS                          # --wideprep troca para WIDE_PREPS (nos DOIS polos)

# ----------------------------------------------------------------------------- ferramentas
# Instrumentos nao-IA, existentes ANTES e DEPOIS do choque. Tokens unicos (bigramas sao
# normalizados no texto antes do parse). Excluidos por ambiguidade lexical: bubble, notion,
# ghost, render, railway, lambda, square, sublime, fly. Excluidos por serem IA: cursor, copilot.
TOOL_GROUPS = {
    "DEV": {  # ambiente de desenvolvimento e hospedagem de codigo
        "vscode", "visualstudio", "vim", "neovim", "emacs", "jetbrains", "intellij",
        "pycharm", "webstorm", "xcode", "github", "gitlab", "bitbucket", "git", "docker", "ide",
    },
    "PAY": {  # processadores de pagamento
        "stripe", "paypal", "paddle", "gumroad", "lemonsqueezy", "braintree", "chargebee",
    },
    "HOST": {  # hospedagem e infraestrutura
        "aws", "heroku", "vercel", "netlify", "digitalocean", "firebase", "supabase",
        "cloudflare", "azure", "gcp", "linode", "hetzner", "s3", "ec2",
    },
    "BUILD": {  # construtores de site/loja e no-code
        "shopify", "wordpress", "webflow", "squarespace", "wix", "carrd", "zapier",
        "airtable", "substack", "mailchimp", "convertkit", "figma", "canva",
        "woocommerce", "magento", "bigcommerce",
    },
}
TOK2GROUP = {t: g for g, toks in TOOL_GROUPS.items() for t in toks}
GROUP_NODES = {g: f"<TOOL:{g}>" for g in TOOL_GROUPS}

BIGRAMS = [
    (r"\bvisual studio code\b", "vscode"), (r"\bvs code\b", "vscode"),
    (r"\bvisual studio\b", "visualstudio"), (r"\bdigital ocean\b", "digitalocean"),
    (r"\bgoogle cloud\b", "gcp"), (r"\blemon squeezy\b", "lemonsqueezy"),
    (r"\bvs\.code\b", "vscode"), (r"\bgithub copilot\b", "copilot"),
]
BIGRAM_RE = [(re.compile(p, re.I), rep) for p, rep in BIGRAMS]


def normalize_bigrams(text):
    for rx, rep in BIGRAM_RE:
        text = rx.sub(rep, text)
    return text


def tool_group(tok):
    if is_ai_clean(tok):
        return None
    return TOK2GROUP.get(tok.text.lower()) or TOK2GROUP.get(tok.lemma_.lower())


def is_tool(tok):
    return tool_group(tok) is not None


def node_id_ctrl(tok):
    """Como node_id_clean, mas com o terceiro polo (emitido POR SUBGRUPO; agrega-se depois)."""
    lem = tok.lemma_.lower()
    if is_self_clean(tok):
        return SELF_NODE
    if is_ai_clean(tok):
        return AI_NODE
    g = tool_group(tok)
    if g:
        return GROUP_NODES[g]
    if tok.pos_ in CONTENT_POS and lem not in STOP_EXTRA and len(lem) > 1 and lem.isalpha():
        return lem
    return None


def _deleg_tok(V, pred):
    """Replica a regra de delegacao de analyze_clean.effective_agent_clean, parametrizada
    pelo predicado do delegatario. Devolve o token delegatario ou None."""
    head = V.head
    if head is not V and V.dep_ in ("xcomp", "ccomp", "advcl", "acl", "conj", "pcomp"):
        if head.lemma_.lower() in DELEG_VERBS:
            parts = [c for c in head.children
                     if c.dep_ in ("dobj", "obj", "dative", "nsubj", "nsubjpass", "pobj", "attr")]
            for c in head.children:
                if c.dep_ == "prep":
                    parts += list(c.children)
            for p in parts:
                if pred(p):
                    return p
        for c in head.children:
            if c.dep_ in ("nsubj", "nsubjpass") and pred(c):
                return c
    for c in V.children:
        if c.dep_ == "prep" and c.text.lower() in PREPS:
            for g in c.children:
                if pred(g):
                    return g
        if c.dep_ == "advcl" and c.lemma_.lower() in ("use", "leverage", "employ"):
            for g in c.children:
                if pred(g):
                    return g
    return None


CONFLICTS = Counter()


def effective_agent_ctrl(V):
    """('ai'|'tool'|'self'|'other', delegou?, subgrupo_da_ferramenta|None).
    Mesma ordem de precedencia da regra original: sujeito IA > sujeito ferramenta >
    delegacao a IA > delegacao a ferramenta > sujeito eu > outro."""
    subj = [c for c in V.children if c.dep_ in ("nsubj", "nsubjpass")]
    if any(is_ai_clean(s) for s in subj):
        return "ai", False, None
    for s in subj:
        g = tool_group(s)
        if g:
            return "tool", False, g
    self_subj = any(is_self_clean(s) for s in subj)
    d_ai = _deleg_tok(V, is_ai_clean)
    d_tool = _deleg_tok(V, is_tool)
    if d_ai is not None:
        if d_tool is not None:
            CONFLICTS["ai_e_tool_na_mesma_delegacao"] += 1
        return "ai", True, None
    if d_tool is not None:
        return "tool", True, tool_group(d_tool)
    if self_subj:
        return "self", False, None
    return "other", False, None


def doc_edges_ctrl(doc):
    """Arestas (src,dst,kind) com o terceiro polo + lista de atos de competencia
    (lemma, agente, delegou, grupo, sentenca) + flags de mencao no doc."""
    edges, acts = [], []
    mentions_ai = mentions_tool = False
    for tok in doc:
        if is_ai_clean(tok):
            mentions_ai = True
        elif is_tool(tok):
            mentions_tool = True
        if tok.pos_ != "VERB":
            continue
        vid = node_id_ctrl(tok)
        subs = [c for c in tok.children if c.dep_ in ("nsubj", "nsubjpass")]
        objs = [c for c in tok.children if c.dep_ in ("dobj", "obj", "dative", "attr")]
        for s in subs:
            sid = node_id_ctrl(s)
            if sid and vid and sid != vid:
                edges.append((sid, vid, "agent"))
        for o in objs:
            oid = node_id_ctrl(o)
            if oid and vid and oid != vid:
                edges.append((vid, oid, "patient"))
        if is_competence(tok) and vid:
            ag, deleg, g = effective_agent_ctrl(tok)
            acts.append((tok.lemma_.lower(), ag, deleg, g, tok.sent.text.strip()[:160]))
            if ag == "ai":
                edges.append((AI_NODE, vid, "agent_eff"))
                if deleg:
                    edges.append((SELF_NODE, AI_NODE, "delegate"))
            elif ag == "tool":
                tn = GROUP_NODES[g]
                edges.append((tn, vid, "agent_eff"))
                if deleg:
                    edges.append((SELF_NODE, tn, "delegate"))
    return edges, acts, mentions_ai, mentions_tool


def aggregate_edges(edges):
    def agg(n):
        return TOOL_NODE if n.startswith("<TOOL:") else n
    return [(agg(s), agg(t), k) for s, t, k in edges]


# ----------------------------------------------------------------------------- rede / nulo
def undirected_weighted(G):
    U = G.to_undirected()
    for u, v, d in U.edges(data=True):
        d.setdefault("weight", 1)
    return U


def consensus_on(U, anchors, targets, seeds):
    co = {t: {a: 0 for a in anchors} for t in targets}
    present = {t: 0 for t in targets}
    for s in seeds:
        comms = nx.community.louvain_communities(U, weight="weight", seed=s)
        n2c = {n: i for i, com in enumerate(comms) for n in com}
        for t in targets:
            if t not in n2c:
                continue
            present[t] += 1
            for a in anchors:
                if a in n2c and n2c[a] == n2c[t]:
                    co[t][a] += 1
    return co, present


def fractions(co, present, anchors, targets):
    out = {}
    for t in targets:
        if present[t]:
            out[t] = {a: co[t][a] / present[t] for a in anchors}
    return out


def weighted_config_null(U, rng):
    stubs = []
    for n in U.nodes:
        strength = 0
        for m in U[n]:
            strength += int(round(U[n][m].get("weight", 1)))
        stubs.extend([n] * strength)
    rng.shuffle(stubs)
    H = nx.Graph()
    H.add_nodes_from(U.nodes)
    for i in range(0, len(stubs) - 1, 2):
        a, b = stubs[i], stubs[i + 1]
        if a == b:
            continue
        if H.has_edge(a, b):
            H[a][b]["weight"] += 1
        else:
            H.add_edge(a, b, weight=1)
    return H


def node_edge_stats(G, node):
    """(grau_in, grau_out, forca) de um no num DiGraph ponderado; zeros se ausente."""
    if node not in G:
        return 0, 0, 0
    strength = sum(d["weight"] for _, _, d in G.in_edges(node, data=True)) + \
        sum(d["weight"] for _, _, d in G.out_edges(node, data=True))
    return G.in_degree(node), G.out_degree(node), strength


def w(G, src, dst):
    return G[src][dst]["weight"] if G.has_edge(src, dst) else 0


# ----------------------------------------------------------------------------- dados
def d(s):
    return date(int(s[:4]), int(s[5:7]), int(s[8:10]))


def features_path(label, wide=False):
    return HERE / "data" / f"features_ctrl_{label}{'_wideprep' if wide else ''}.jsonl"


def corpus_rows(label):
    """Documentos que passam o filtro de nove marcadores, na ordem do arquivo de coleta. Cada um e um dict com
    id, date (AAAA-MM-DD), author, terms (marcadores que dispararam) e, conforme a fonte:
      text     -> os posts estao em data/<label>_clean.jsonl e serao analisados pelo spaCy;
      features -> os posts nao estao (pacote publico, Reddit): vale o que este mesmo script extraiu deles e gravou,
                  sem o texto, em data/features_ctrl_<label>[_wideprep].jsonl (ver --write-features)."""
    path = HERE / "data" / ("hn_clean.jsonl" if label == "hn" else "reddit_clean.jsonl")
    if not path.exists():
        fp = features_path(label, PREPS is WIDE_PREPS)
        if not fp.exists():
            sys.exit(f"faltam os posts ({path.name}) e a extracao sem texto ({fp.name})")
        print(f"sem {path.name}: usando a extracao por documento de {fp.name}", flush=True)
        out = []
        for l in fp.open(encoding="utf-8"):
            r = json.loads(l)
            feats = ([tuple(e) for e in r["edges"]], [tuple(x) + ("[text removed]",) for x in r["acts"]],
                     r["m_ai"], r["m_tool"])
            out.append({"id": r["id"], "date": r["date"], "author": r["author"], "terms": set(r["terms"]),
                        "features": feats})
        return out
    out = []
    for l in path.open():
        r = json.loads(l)
        title = clean(r.get("title"))
        text = clean(r.get("story_text") or r.get("comment_text"))
        if not passes_term_filter(title, text):
            continue
        txt = normalize_bigrams((title + ". " + text).strip(". ").strip())
        if len(txt) < 5:
            continue
        out.append({"id": r["objectID"], "date": r["created_at"][:10], "author": r.get("author") or "?",
                    "terms": matched_terms(title, text), "text": txt[:4000]})
    return out


def extract(items, nlp):
    """(edges, acts, mentions_ai, mentions_tool) de cada documento, na ordem: do parse, se o item traz o texto; da
    extracao gravada, se nao traz."""
    if items and "features" in items[0]:
        for r in items:
            yield r["features"]
    else:
        for doc in nlp.pipe([r["text"] for r in items], batch_size=64):
            yield doc_edges_ctrl(doc)


def write_features(label, nlp):
    """Grava, para cada documento do corpus, o que doc_edges_ctrl devolve (sem a frase de exemplo), a data, o autor e
    os marcadores. E o que permite refazer as contas do Reddit sem redistribuir os posts."""
    rows = corpus_rows(label)
    if rows and "features" in rows[0]:
        sys.exit("--write-features precisa dos posts")
    fp = features_path(label, PREPS is WIDE_PREPS)
    with fp.open("w", encoding="utf-8") as fh:
        for r, (edges, acts, m_ai, m_tool) in zip(rows, extract(rows, nlp)):
            fh.write(json.dumps({"id": r["id"], "date": r["date"], "author": r["author"], "terms": sorted(r["terms"]),
                                 "edges": edges, "acts": [a[:4] for a in acts], "m_ai": bool(m_ai),
                                 "m_tool": bool(m_tool)}, ensure_ascii=False) + "\n")
    print(f"extracao gravada: {fp}  ({len(rows)} docs)")


def load_docs(label, fullpre, pos_start=None, pos_end=None, drop_only=None):
    """pos_start/pos_end (YYYY-MM-DD) restringem a janela POS (sub-periodos); a janela PRE
    equalizada continua calculada a partir do fim real da coleta, logo e a mesma de sempre.
    drop_only (conjunto de termos) exclui os docs cujos termos disparados estao TODOS nele
    (robustez A10: sem os docs que so dispararam "indie hacker"); as janelas sao calculadas
    antes da exclusao, logo sao as mesmas da rodada sem ela."""
    cutoff = d(SHOCK)
    pool, post_end = [], cutoff
    for r in corpus_rows(label):
        dt = d(r["date"])
        if dt >= cutoff and dt > post_end:
            post_end = dt
        if drop_only and r["terms"] <= drop_only:
            continue
        pool.append((dt, r))
    L = (post_end - cutoff).days
    pre_start = date(1970, 1, 1) if fullpre else date.fromordinal(cutoff.toordinal() - L)
    ps = d(pos_start) if pos_start else cutoff
    pe = d(pos_end) if pos_end else post_end
    docs = {"PRE": [], "POS": []}
    for dt, r in pool:
        if ps <= dt <= pe:
            docs["POS"].append(r)
        elif pre_start <= dt < cutoff:
            docs["PRE"].append(r)
    return docs, {"pre_start": str(pre_start), "shock": str(cutoff), "pos_start": str(ps), "pos_end": str(pe),
                  "post_end": str(post_end), "window_days": L, "fullpre": fullpre}


def pct(x):
    return "—" if x is None else f"{x*100:.0f}%"


# ----------------------------------------------------------------------------- main
def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "hn"
    n_null = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 200
    fullpre = "--fullpre" in sys.argv
    global PREPS
    wide = "--wideprep" in sys.argv
    if wide:
        PREPS = WIDE_PREPS
    rng = random.Random(SEED)
    targets = sorted(COMPETENCE)
    A3 = [SELF_NODE, AI_NODE, TOOL_NODE]
    ASPLIT = [SELF_NODE, AI_NODE] + [GROUP_NODES[g] for g in TOOL_GROUPS]

    def arg(name):
        for a in sys.argv:
            if a.startswith(f"--{name}="):
                return a.split("=", 1)[1]
        return None
    pos_start, pos_end, tag = arg("pos-start"), arg("pos-end"), arg("tag")
    drop_only = set(arg("drop-only").split(";")) if arg("drop-only") else None
    if "--write-features" in sys.argv:
        write_features(label, spacy.load("en_core_web_sm", disable=["ner"]))
        return
    docs, win = load_docs(label, fullpre, pos_start, pos_end, drop_only)
    win["drop_only"] = sorted(drop_only) if drop_only else None
    print(f"corpus={label}  filtro 9-termos  janelas: PRE=[{win['pre_start']},{win['shock']})  "
          f"POS=[{win['pos_start']},{win['pos_end']}]  L={win['window_days']}d  fullpre={fullpre}  preps={sorted(PREPS)}  tag={tag}"
          f"  drop_only={win['drop_only']}")
    print(f"docs: PRE={len(docs['PRE'])}  POS={len(docs['POS'])}", flush=True)
    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    print(f"spaCy {spacy.__version__}  modelo en_core_web_sm {nlp.meta.get('version')}  "
          f"networkx {nx.__version__}", flush=True)

    R = {"label": label, "window": win, "n_docs": {p: len(docs[p]) for p in docs},
         "tool_groups": {g: sorted(t) for g, t in TOOL_GROUPS.items()},
         "periods": {}}

    for period in ("PRE", "POS"):
        print(f"\n[{period}] parseando {len(docs[period])} docs...", flush=True)
        edge_lists_split, acts_all = [], []
        n_ai_docs = n_tool_docs = 0
        for i, (edges, acts, m_ai, m_tool) in enumerate(extract(docs[period], nlp), 1):
            edge_lists_split.append(edges)
            acts_all.extend(acts)
            n_ai_docs += m_ai
            n_tool_docs += m_tool
            if i % 500 == 0:
                print(f"  {i}/{len(docs[period])}", flush=True)

        # ---- (1) volume
        agent_ct = Counter(a[1] for a in acts_all)
        tool_by_group = Counter(a[3] for a in acts_all if a[1] == "tool")
        tool_by_verb = Counter(a[0] for a in acts_all if a[1] == "tool")
        ai_by_verb = Counter(a[0] for a in acts_all if a[1] == "ai")
        deleg_ct = Counter(a[1] for a in acts_all if a[2])
        tot = sum(agent_ct.values())
        ex_tool = [a[4] for a in acts_all if a[1] == "tool"][:10]
        ex_ai = [a[4] for a in acts_all if a[1] == "ai"][:6]

        print(f"\n[{period}] (1) VOLUME — atos de competencia por agente efetivo (tot={tot})")
        for k in ("self", "ai", "tool", "other"):
            print(f"    {k:<6} {agent_ct[k]:>6}  ({agent_ct[k]/max(tot,1)*100:4.1f}%)"
                  + (f"   dos quais por delegacao: {deleg_ct[k]}" if k in ("ai", "tool") else ""))
        print(f"    atos TOOL por subgrupo: {dict(tool_by_group)}")
        print(f"    atos TOOL por verbo   : {dict(tool_by_verb.most_common())}")
        print(f"    atos AI   por verbo   : {dict(ai_by_verb.most_common())}")
        print(f"    docs que mencionam IA: {n_ai_docs}  ferramenta: {n_tool_docs}  "
              f"(de {len(docs[period])})")
        print("    exemplos TOOL:")
        for s in ex_tool:
            print("      •", s)
        if ex_ai:
            print("    exemplos AI:")
            for s in ex_ai:
                print("      •", s)

        # ---- grafos
        edge_lists_agg = [aggregate_edges(e) for e in edge_lists_split]
        G_agg_raw = build_graph(edge_lists_agg)
        G_agg = prune(G_agg_raw, min_w=2)
        G_split = prune(build_graph(edge_lists_split), min_w=2)
        U_agg, U_split = undirected_weighted(G_agg), undirected_weighted(G_split)
        print(f"\n[{period}] grafo agregado podado: |V|={G_agg.number_of_nodes()}  "
              f"|E|={G_agg.number_of_edges()}   (bruto |V|={G_agg_raw.number_of_nodes()} "
              f"|E|={G_agg_raw.number_of_edges()})")
        for node in (SELF_NODE, AI_NODE, TOOL_NODE):
            ri, ro, rs = node_edge_stats(G_agg_raw, node)
            pi, po, ps = node_edge_stats(G_agg, node)
            print(f"    {node:<8} bruto: in={ri} out={ro} forca={rs}   podado: in={pi} out={po} forca={ps}")

        # ---- (2) consenso 3 ancoras (agregado)
        co, pr = consensus_on(U_agg, A3, targets, range(K_OBS))
        f3 = fractions(co, pr, A3, targets)
        anchors_in = {a: (a in U_agg) for a in A3}
        print(f"\n[{period}] (2) CONSENSO K={K_OBS}, 3 ancoras (agregado). Ancoras presentes: {anchors_in}")
        print(f"    {'verbo':<11} {'%SELF':>6} {'%AI':>6} {'%TOOL':>6}   w(SELF->v) w(AI->v) w(TOOL->v)")
        for t in sorted(targets, key=lambda t: -(f3.get(t, {}).get(TOOL_NODE, 0) + f3.get(t, {}).get(AI_NODE, 0))):
            if t not in f3:
                continue
            ws = (w(G_agg_raw, SELF_NODE, t), w(G_agg_raw, AI_NODE, t), w(G_agg_raw, TOOL_NODE, t))
            flag = ""
            if f3[t][AI_NODE] >= 0.6:
                flag = "  <-- com IA"
            elif f3[t][TOOL_NODE] >= 0.6:
                flag = "  <-- com FERRAMENTA"
            elif f3[t][SELF_NODE] >= 0.6:
                flag = "  (eu)"
            print(f"    {t:<11} {pct(f3[t][SELF_NODE]):>6} {pct(f3[t][AI_NODE]):>6} "
                  f"{pct(f3[t][TOOL_NODE]):>6}   {ws[0]:>10} {ws[1]:>8} {ws[2]:>10}{flag}")

        # ---- (3) consenso com ferramentas separadas
        co_s, pr_s = consensus_on(U_split, ASPLIT, targets, range(K_OBS))
        fs = fractions(co_s, pr_s, ASPLIT, targets)
        print(f"\n[{period}] (3) CONSENSO com ferramentas SEPARADAS por subgrupo. Presentes: "
              f"{ {a: (a in U_split) for a in ASPLIT} }")
        print(f"    {'verbo':<11} {'%SELF':>6} {'%AI':>6}   melhor subgrupo de ferramenta")
        for t in targets:
            if t not in fs:
                continue
            best = max(TOOL_GROUPS, key=lambda g: fs[t][GROUP_NODES[g]])
            bv = fs[t][GROUP_NODES[best]]
            print(f"    {t:<11} {pct(fs[t][SELF_NODE]):>6} {pct(fs[t][AI_NODE]):>6}   "
                  f"{best if bv > 0 else '—'} {pct(bv) if bv > 0 else ''}")

        # ---- (5) ablacoes (agregado)
        abl = {}
        for name, drop, anchors in (("sem_AI", [AI_NODE], [SELF_NODE, TOOL_NODE]),
                                    ("sem_TOOL", [TOOL_NODE], [SELF_NODE, AI_NODE]),
                                    ("sem_ambos", [AI_NODE, TOOL_NODE], [SELF_NODE])):
            H = U_agg.copy()
            H.remove_nodes_from([n for n in drop if n in H])
            co_a, pr_a = consensus_on(H, anchors, targets, range(K_OBS))
            abl[name] = fractions(co_a, pr_a, anchors, targets)
        print(f"\n[{period}] (5) ABLACOES — fracao de seeds com cada ancora restante")
        print(f"    {'verbo':<11} | sem AI: %SELF %TOOL | sem TOOL: %SELF %AI | sem ambos: %SELF")
        for t in targets:
            if t not in f3:
                continue
            a1, a2, a3 = abl["sem_AI"].get(t, {}), abl["sem_TOOL"].get(t, {}), abl["sem_ambos"].get(t, {})
            print(f"    {t:<11} | {pct(a1.get(SELF_NODE)):>13} {pct(a1.get(TOOL_NODE)):>5} | "
                  f"{pct(a2.get(SELF_NODE)):>14} {pct(a2.get(AI_NODE)):>4} | {pct(a3.get(SELF_NODE)):>15}")

        # ---- (4) modelo nulo (agregado), para AI e TOOL
        print(f"\n[{period}] (4) MODELO NULO: {n_null} replicas, config ponderado, K={K_NULL}...", flush=True)
        null = {t: {AI_NODE: [], TOOL_NODE: []} for t in targets}
        for r_i in range(n_null):
            Hn = weighted_config_null(U_agg, rng)
            seeds = [rng.randrange(10 ** 9) for _ in range(K_NULL)]
            co_n, pr_n = consensus_on(Hn, A3, targets, seeds)
            for t in targets:
                if pr_n[t]:
                    for a in (AI_NODE, TOOL_NODE):
                        null[t][a].append(co_n[t][a] / pr_n[t])
            if (r_i + 1) % 50 == 0:
                print(f"    {r_i + 1}/{n_null}", flush=True)
        pvals = {}
        print(f"    {'verbo':<11} {'obs%AI':>7} {'nulo%AI':>8} {'p_AI':>6} | {'obs%TOOL':>9} {'nulo%TOOL':>10} {'p_TOOL':>7}")
        for t in targets:
            if t not in f3 or not null[t][AI_NODE]:
                continue
            row = {}
            for a in (AI_NODE, TOOL_NODE):
                obs = f3[t][a]
                nv = null[t][a]
                row[a] = {"obs": obs, "null_mean": sum(nv) / len(nv),
                          "p": sum(1 for x in nv if x >= obs) / len(nv)}
            pvals[t] = row
            ra, rt = row[AI_NODE], row[TOOL_NODE]
            print(f"    {t:<11} {pct(ra['obs']):>7} {pct(ra['null_mean']):>8} {ra['p']:>6.3f} | "
                  f"{pct(rt['obs']):>9} {pct(rt['null_mean']):>10} {rt['p']:>7.3f}")

        # ---- (6) tabela de verbos
        table = {}
        for t in targets:
            if t not in f3:
                continue
            top_a = max(A3, key=lambda a: f3[t][a])
            top = f3[t][top_a]
            stab = "estavel" if top >= 0.8 else ("marginal" if top >= 0.5 else "sem_polo")
            table[t] = {
                "frac": {a: f3[t][a] for a in A3},
                "present": pr[t], "top": top_a if top >= 0.5 else None, "stability": stab,
                "w_self": w(G_agg_raw, SELF_NODE, t), "w_ai": w(G_agg_raw, AI_NODE, t),
                "w_tool": w(G_agg_raw, TOOL_NODE, t),
                "w_tool_by_group": {g: w(G_split if GROUP_NODES[g] in G_split else G_agg_raw, GROUP_NODES[g], t)
                                    for g in TOOL_GROUPS},
                "acts_ai": ai_by_verb.get(t, 0), "acts_tool": tool_by_verb.get(t, 0),
                "split_best_tool": (max(TOOL_GROUPS, key=lambda g: fs[t][GROUP_NODES[g]]) if t in fs else None),
                "split_frac": (fs[t] if t in fs else None),
                "ablation": {k: v.get(t) for k, v in abl.items()},
                "null": pvals.get(t),
            }

        R["periods"][period] = {
            "agent_counts": dict(agent_ct), "deleg_counts": dict(deleg_ct),
            "tool_by_group": dict(tool_by_group), "tool_by_verb": dict(tool_by_verb),
            "ai_by_verb": dict(ai_by_verb),
            "docs_mentioning": {"ai": n_ai_docs, "tool": n_tool_docs, "total": len(docs[period])},
            "graph": {"V": G_agg.number_of_nodes(), "E": G_agg.number_of_edges(),
                      "V_raw": G_agg_raw.number_of_nodes(), "E_raw": G_agg_raw.number_of_edges()},
            "node_stats_raw": {n: node_edge_stats(G_agg_raw, n) for n in A3},
            "node_stats_pruned": {n: node_edge_stats(G_agg, n) for n in A3},
            "anchors_present": anchors_in,
            "examples_tool": ex_tool, "examples_ai": ex_ai,
            "table": table,
        }

    R["conflicts"] = dict(CONFLICTS)
    out = HERE / "data" / f"control_tool_{label}{'_fullpre' if fullpre else ''}{'_wideprep' if wide else ''}{'_' + tag if tag else ''}.json"
    out.write_text(json.dumps(R, indent=1, ensure_ascii=False))
    print(f"\nconflitos de delegacao (IA e ferramenta na mesma construcao): {dict(CONFLICTS)}")
    print(f"json salvo: {out}")


if __name__ == "__main__":
    main()
