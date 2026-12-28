#!/usr/bin/env python3
"""
analyze_clean.py — LIMPEZA make/model e re-medicao da magnitude + comunidades.

Dois vazamentos conhecidos :
  (1) `make/made` causativo/idiomatico — "make money", "makes sense", "made my life
      easier" — NAO eh oficio. Era o maior vazamento (20 de 49 atos diretos no HN).
  (2) `model/agent/bot` como substantivo comum — "business model", "PWYW model",
      produto chamado "Agent" — contado como no <AI> indevidamente.

Correcoes (metodo acordado, 06-11 secao 3):
  (1) `make` so conta como verbo de competencia se tiver OBJETO-ARTEFATO concreto
      (app, product, tool, site, ...) e nao for idioma.
  (2) `model/agent/bot` so vira <AI> se a SENTENCA contiver um token de IA INEQUIVOCO
      (ai, gpt, chatgpt, claude, copilot, llm, cursor, ...). Senao eh substantivo comum.

Re-roda a agencia efetiva (magnitude) e o consenso de comunidades com a medida limpa,
lado a lado com a suja. Esperado: magnitude cai um pouco; o achado estrutural
(code/write/craft -> IA; build/architect/learn -> humano) PERMANECE; o `make->IA`
espurio (visto 100% no Reddit) DESAPARECE.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import networkx as nx
import spacy

from analyze_network import (
    DATA, SHOCK, COMPETENCE, SELF, AI_TOKENS, SELF_NODE, AI_NODE,
    CONTENT_POS, STOP_EXTRA, clean, build_graph, prune,
)
from analyze_network_deleg import DELEG_VERBS, consensus_communities

AMBIGUOUS = {"model", "agent", "bot"}
UNAMBIG_AI = AI_TOKENS - AMBIGUOUS  # ai, gpt, chatgpt, claude, copilot, llm, cursor, codex, ...

# Filtro unificado de 9 termos (mesmo protocolo do analyze_crosssection.py)
TERMS = [
    "solopreneur", "solo founder", "solo entrepreneur", "one person business",
    "one man startup", "indie hacker", "bootstrapped solo", "solo saas",
    "building in public",
]


def passes_term_filter(title, text):
    blob = (title + " " + text).lower()
    return any(term in blob for term in TERMS)


def matched_terms(title, text):
    blob = (title + " " + text).lower()
    return {term for term in TERMS if term in blob}

ARTIFACT_OBJ = {
    "app", "application", "product", "tool", "software", "site", "website", "web",
    "game", "feature", "mvp", "prototype", "platform", "service", "saas", "api",
    "bot", "plugin", "extension", "library", "framework", "system", "page",
    "landing", "demo", "dashboard", "widget", "script", "model", "agent", "thing",
}
MAKE_IDIOM_OBJ = {
    "money", "sense", "living", "sure", "friend", "progress", "decision", "choice",
    "difference", "time", "profit", "revenue", "income", "cash", "fortune", "mistake",
    "name", "point", "use", "fun", "sale", "deal", "buck", "dollar", "impact", "effort",
}
K = 20
FOCUS = ["code", "write", "craft", "build", "architect", "prototype", "learn", "make"]


def sent_has_unambig_ai(tok):
    for t in tok.sent:
        if t.text.lower() in UNAMBIG_AI or t.lemma_.lower() in UNAMBIG_AI:
            return True
    return False


def is_ai_clean(tok):
    low, lem = tok.text.lower(), tok.lemma_.lower()
    if low in UNAMBIG_AI or lem in UNAMBIG_AI:
        return True
    if low in AMBIGUOUS or lem in AMBIGUOUS:
        return sent_has_unambig_ai(tok)  # so conta se IA inequivoca na sentenca
    return False


def is_self_clean(tok):
    return tok.text.lower() in SELF or tok.lemma_.lower() in SELF


def node_id_clean(tok):
    lem = tok.lemma_.lower()
    if is_self_clean(tok):
        return SELF_NODE
    if is_ai_clean(tok):
        return AI_NODE
    if tok.pos_ in CONTENT_POS and lem not in STOP_EXTRA and len(lem) > 1 and lem.isalpha():
        return lem
    return None


def make_is_craft(tok):
    """`make` so eh oficio se tiver objeto-artefato concreto e nao for idioma."""
    objs = [c for c in tok.children if c.dep_ in ("dobj", "obj")]
    if not objs:
        return False
    for o in objs:
        ol = o.lemma_.lower()
        if ol in MAKE_IDIOM_OBJ:
            return False
        if ol in ARTIFACT_OBJ:
            return True
    return False


def is_competence(tok):
    lem = tok.lemma_.lower()
    if lem not in COMPETENCE:
        return False
    if lem == "make":
        return make_is_craft(tok)
    return True


def effective_agent_clean(V):
    subj = [c for c in V.children if c.dep_ in ("nsubj", "nsubjpass")]
    if any(is_ai_clean(s) for s in subj):
        return "ai", False
    self_subj = any(is_self_clean(s) for s in subj)
    deleg = False
    head = V.head
    if head is not V and V.dep_ in ("xcomp", "ccomp", "advcl", "acl", "conj", "pcomp"):
        if head.lemma_.lower() in DELEG_VERBS:
            parts = [c for c in head.children
                     if c.dep_ in ("dobj", "obj", "dative", "nsubj", "nsubjpass", "pobj", "attr")]
            for c in head.children:
                if c.dep_ == "prep":
                    parts += list(c.children)
            if any(is_ai_clean(p) for p in parts):
                deleg = True
        if any(is_ai_clean(c) for c in head.children if c.dep_ in ("nsubj", "nsubjpass")):
            deleg = True
    for c in V.children:
        if c.dep_ == "prep" and c.text.lower() in ("with", "by", "via"):
            if any(is_ai_clean(g) for g in c.children):
                deleg = True
        if c.dep_ == "advcl" and c.lemma_.lower() in ("use", "leverage", "employ"):
            if any(is_ai_clean(g) for g in c.children):
                deleg = True
    if deleg:
        return "ai", True
    if self_subj:
        return "self", False
    return "other", False


def doc_edges_clean(doc):
    edges = []
    for tok in doc:
        if tok.pos_ != "VERB":
            continue
        vid = node_id_clean(tok)
        subs = [c for c in tok.children if c.dep_ in ("nsubj", "nsubjpass")]
        objs = [c for c in tok.children if c.dep_ in ("dobj", "obj", "dative", "attr")]
        for s in subs:
            sid = node_id_clean(s)
            if sid and vid and sid != vid:
                edges.append((sid, vid, "agent"))
        for o in objs:
            oid = node_id_clean(o)
            if oid and vid and oid != vid:
                edges.append((vid, oid, "patient"))
        if is_competence(tok) and vid:
            ag, deleg = effective_agent_clean(tok)
            if ag == "ai":
                edges.append((AI_NODE, vid, "agent_eff"))
                if deleg:
                    edges.append((SELF_NODE, AI_NODE, "delegate"))
    return edges


def run(corpus, nlp, label):
    rows = [json.loads(l) for l in corpus.open()]
    docs = []
    for r in rows:
        title = clean(r.get("title"))
        text = clean(r.get("story_text") or r.get("comment_text"))
        if not passes_term_filter(title, text):  # filtro unificado de 9 termos
            continue
        txt = (title + ". " + text).strip(". ").strip()
        if len(txt) < 5:
            continue
        period = "POS" if r["created_at"][:10] >= SHOCK else "PRE"
        if period == "POS":
            docs.append(txt[:4000])
    print(f"  {label}: parseando {len(docs)} docs POS (filtro 9-termos)...", flush=True)

    edge_lists = []
    agency = Counter()
    done = 0
    for doc in nlp.pipe(docs, batch_size=64):
        edge_lists.append(doc_edges_clean(doc))
        for tok in doc:
            if tok.pos_ == "VERB" and is_competence(tok):
                ag, deleg = effective_agent_clean(tok)
                if ag == "ai":
                    agency["AI_efetivo"] += 1
                elif ag == "self":
                    agency["SELF_genuino"] += 1
                else:
                    agency["OUTRO"] += 1
        done += 1
        if done % 1000 == 0:
            print(f"    {done}/{len(docs)}", flush=True)

    G = prune(build_graph(edge_lists), min_w=2)
    co, present, _ = consensus_communities(G, [SELF_NODE, AI_NODE], sorted(COMPETENCE), K=K)
    return agency, (co, present)


def main():
    here = Path(__file__).parent / "data"
    corpora = [("HN-POS", here / "hn_clean.jsonl"),
               ("Reddit-POS", here / "reddit_clean.jsonl")]
    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    print("LIMPEZA make/model — magnitude e comunidades com a medida limpa\n")

    out = {}
    for label, path in corpora:
        out[label] = run(path, nlp, label)

    print("\n" + "=" * 70)
    print("(A) MAGNITUDE LIMPA — agencia efetiva da IA nos atos de competencia")
    print("=" * 70)
    print("(sujo HN-POS de referencia: AI_efetivo ~ 5.3% contaminado)\n")
    for label in out:
        ag = out[label][0]
        tot = ag["SELF_genuino"] + ag["AI_efetivo"] + ag["OUTRO"]
        if tot:
            print(f"  {label}: SELF={ag['SELF_genuino']}  AI={ag['AI_efetivo']}  "
                  f"OUTRO={ag['OUTRO']}  ->  AI_efetivo = {ag['AI_efetivo']/tot*100:.1f}%")
    print()

    print("=" * 70)
    print("(B) COMUNIDADES LIMPAS — co-clusterizacao verbo<->IA (%seeds)")
    print("=" * 70)
    print("Esperado: code/write/craft seguem com IA; `make->IA` espurio some.\n")
    print(f"  {'verbo':<12} {'HN %IA':>8} {'Reddit %IA':>12}")
    print("  " + "-" * 40)

    def get(label, t):
        co, present = out[label][1]
        if present[t]:
            return co[t][AI_NODE] / present[t]
        return None

    def show(t):
        a, b = get("HN-POS", t), get("Reddit-POS", t)
        sa = f"{a*100:.0f}%" if a is not None else "—"
        sb = f"{b*100:.0f}%" if b is not None else "—"
        print(f"  {t:<12} {sa:>8} {sb:>12}")

    for t in FOCUS:
        show(t)
    print("  " + "-" * 40)
    for t in sorted(COMPETENCE):
        if t not in FOCUS:
            show(t)
    print()


if __name__ == "__main__":
    main()
