#!/usr/bin/env python3
"""
analyze_r2_parse.py — segunda rodada SSHO: UM parse por corpus e variante de texto, de onde saem
os atos (um registro por ato), os documentos e as listas de arestas de cada especificacao.
Plano e registro previo: protocolo datado de 10/11/2026 (S7.1).

Familias de especificacao (mesmas regras da r1; so mudam os polos e os verbos roteados):
  familia r (texto da r1):    r1   = polos AI, TOOL (r1), preposicoes originais
                              r1w  = idem, preposicoes amplas
                              c1   = r1 + reroteamento aplicado tambem aos verbos de concepcao
  familia g (texto com as normalizacoes do polo GEN):
                              g    = polos AI, GEN, TOOL' (TOOL menos os tokens que passam a GEN)
                              gw   = idem, preposicoes amplas
                              gc   = g + verbos de concepcao
                              h    = gc + polo HIRED (delegado humano), verbos de delegacao da r1
                              hv   = h com hire, pay, commission, contract entre os verbos de delegacao

Variantes de texto: base (como na r1) e sens (sem texto citado; PR-5).

Uso:   python3 -u analyze_r2_parse.py hn|reddit [--variant=base|sens] [--nproc=8]
Saida: data/r2_docs_<label>[_sens].jsonl, data/r2_acts_<label>[_sens].jsonl,
       data/r2_edges_<label>[_sens].pkl
"""
import html
import json
import pickle
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import spacy

from analyze_network import SELF_NODE, AI_NODE, CONTENT_POS, STOP_EXTRA, clean
from analyze_network_deleg import DELEG_VERBS
from analyze_clean import passes_term_filter, is_ai_clean, is_self_clean, is_competence
import analyze_control_tool as ct

HERE = Path(__file__).parent
DATA = HERE / "data"
TOOL_NODE, GEN_NODE, TOOLP_NODE, HIRED_NODE = "<TOOL>", "<GEN>", "<TOOLP>", "<HIRED>"

# ----------------------------------------------------------------------------- PR-1: polo GEN
GEN_GROUPS = {
    "NOCODE": {"webflow", "wix", "squarespace", "carrd", "wordpress", "shopify", "woocommerce",
               "bigcommerce", "magento", "zapier", "airtable", "adalo", "softr", "framer", "retool",
               "appsheet", "integromat", "ifttt", "wysiwyg", "dreamweaver", "frontpage",
               "nocode", "lowcode", "bubbleio"},
    "CODEGEN": {"template", "boilerplate", "scaffolding", "codegen", "yeoman", "cookiecutter",
                "swagger", "openapi", "starterkit", "createreactapp"},
    "TPLENGINE": {"jinja", "handlebars"},
    "WRITING": {"grammarly", "prowritingaid", "spellchecker", "spellcheck", "autocomplete",
                "intellisense"},
}
GEN_TOK2GROUP = {t: g for g, toks in GEN_GROUPS.items() for t in toks}
GEN_TOKENS = set(GEN_TOK2GROUP)
R1_TOOL_TOKENS = set(ct.TOK2GROUP)
MOVED = R1_TOOL_TOKENS & GEN_TOKENS            # os onze tokens que saem de TOOL e vao para GEN
TOOLP_TOKENS = R1_TOOL_TOKENS - GEN_TOKENS
HIRED_TOKENS = {"freelancer", "contractor", "agency", "upwork", "fiverr", "toptal"}
_NOUNS = r"(?:tools?|platforms?|builders?|solutions?|apps?|stack|movement|site|website)"
GEN_NORMALIZE = [(re.compile(p, re.I), rep) for p, rep in [
    (r"\bno-code\b", "nocode"), (r"\blow-code\b", "lowcode"),
    (r"\bno code(?=\s+" + _NOUNS + r"\b)", "nocode"), (r"\blow code(?=\s+" + _NOUNS + r"\b)", "lowcode"),
    (r"\bbubble\.io\b", "bubbleio"), (r"\bstarter (?:kit|template)s?\b", "starterkit"),
    (r"\bcreate[- ]react[- ]app\b", "createreactapp"),
]]

# ----------------------------------------------------------------------------- PR-3: concepcao
CONC_SIMPLE = {"decide", "choose", "pick", "plan", "envision", "imagine", "conceive", "ideate",
               "brainstorm", "validate", "prioritize", "define", "research", "strategize", "pivot"}
CONC_IDS = CONC_SIMPLE | {"figure_out", "come_up"}

# ----------------------------------------------------------------------------- PR-4: classes
VERB_CLASS = {}
for _c, _vs in {"symbolic": ["code", "program", "write", "draw", "design", "debug"],
                "operation": ["deploy", "ship", "configure", "fix"],
                "making": ["build", "make", "create", "develop", "craft", "engineer", "architect",
                           "implement", "prototype"],
                "learning": ["learn"],
                "conception": sorted(CONC_IDS)}.items():
    for _v in _vs:
        VERB_CLASS[_v] = _c


def _tokpred(tokset):
    def pred(tok):
        if is_ai_clean(tok):
            return False
        return tok.text.lower() in tokset or tok.lemma_.lower() in tokset
    return pred


is_gen, is_toolp, is_hired = _tokpred(GEN_TOKENS), _tokpred(TOOLP_TOKENS), _tokpred(HIRED_TOKENS)


def gen_group(tok):
    return GEN_TOK2GROUP.get(tok.text.lower()) or GEN_TOK2GROUP.get(tok.lemma_.lower())


@dataclass(frozen=True)
class Spec:
    name: str
    poles: tuple            # ((no, predicado), ...) na ordem de precedencia
    preps: frozenset
    deleg_verbs: frozenset
    conc: bool = False      # roteia tambem os verbos de concepcao e usa ids frasais
    strict: bool = False    # PR-11: sem sujeito passivo, padrao (ii) restrito, sem aresta duplicada


ORIG, WIDE = frozenset(ct.DELEG_PREPS), frozenset(ct.WIDE_PREPS)
DV, DV_HIRE = frozenset(DELEG_VERBS), frozenset(DELEG_VERBS | {"hire", "pay", "commission", "contract"})
P_R = ((AI_NODE, is_ai_clean), (TOOL_NODE, ct.is_tool))
P_G = ((AI_NODE, is_ai_clean), (GEN_NODE, is_gen), (TOOLP_NODE, is_toolp))
P_H = P_G + ((HIRED_NODE, is_hired),)
GEN_NC_NODE, GEN_AR_NODE = "<GEN:NOCODE>", "<GEN:ARTEF>"
is_gen_nc = _tokpred(GEN_GROUPS["NOCODE"])
is_gen_ar = _tokpred(GEN_TOKENS - GEN_GROUPS["NOCODE"])
P_GS = ((AI_NODE, is_ai_clean), (GEN_NC_NODE, is_gen_nc), (GEN_AR_NODE, is_gen_ar), (TOOLP_NODE, is_toolp))
FAMILIES = {
    "r": [Spec("r1", P_R, ORIG, DV), Spec("r1w", P_R, WIDE, DV), Spec("c1", P_R, ORIG, DV, True),
          Spec("s1", P_R, ORIG, DV, False, True)],
    "g": [Spec("g", P_G, ORIG, DV), Spec("gw", P_G, WIDE, DV), Spec("gc", P_G, ORIG, DV, True),
          Spec("h", P_H, ORIG, DV, True), Spec("hv", P_H, ORIG, DV_HIRE, True),
          Spec("gs", P_GS, ORIG, DV)],
}
MASTER = {"r": "c1", "g": "gc"}          # a especificacao que define as linhas do arquivo de atos


def phrasal(tok):
    lem = tok.lemma_.lower()
    if lem == "figure" and any(c.dep_ == "prt" and c.text.lower() == "out" for c in tok.children):
        return "figure_out"
    if lem == "come" and any(c.dep_ == "prt" and c.text.lower() == "up" for c in tok.children):
        return "come_up"
    return None


def conc_id(tok):
    """Id do verbo de concepcao (ou None). So para tokens VERB."""
    ph = phrasal(tok)
    if ph:
        return ph
    lem = tok.lemma_.lower()
    return lem if lem in CONC_SIMPLE else None


def node_id(tok, spec):
    lem = tok.lemma_.lower()
    if is_self_clean(tok):
        return SELF_NODE
    for node, pred in spec.poles:
        if pred(tok):
            return node
    if spec.conc and tok.pos_ == "VERB":
        ph = phrasal(tok)
        if ph:
            return ph
    if tok.pos_ in CONTENT_POS and lem not in STOP_EXTRA and len(lem) > 1 and lem.isalpha():
        return lem
    return None


def _ii_ok(V, subj_tok):
    """PR-11 (b): o instrumento e sujeito ATIVO do verbo que governa V, e V e seu complemento
    (xcomp, ccomp) ou um coordenado sem sujeito proprio."""
    if subj_tok.dep_ != "nsubj":
        return False
    if V.dep_ in ("xcomp", "ccomp"):
        return True
    return V.dep_ == "conj" and not any(c.dep_ in ("nsubj", "nsubjpass") for c in V.children)


def deleg_tok(V, pred, spec):
    """Mesma logica de analyze_control_tool._deleg_tok, devolvendo tambem o padrao (S1.3)."""
    head = V.head
    if head is not V and V.dep_ in ("xcomp", "ccomp", "advcl", "acl", "conj", "pcomp"):
        if head.lemma_.lower() in spec.deleg_verbs:
            parts = [c for c in head.children
                     if c.dep_ in ("dobj", "obj", "dative", "nsubj", "nsubjpass", "pobj", "attr")]
            for c in head.children:
                if c.dep_ == "prep":
                    parts += list(c.children)
            for p in parts:
                if pred(p):
                    if p.dep_ in ("nsubj", "nsubjpass"):
                        if spec.strict and not _ii_ok(V, p):
                            continue
                        return p, "ii"
                    return p, "i"
        for c in head.children:
            if c.dep_ in ("nsubj", "nsubjpass") and pred(c):
                if spec.strict and not _ii_ok(V, c):
                    continue
                return c, "ii"
    for c in V.children:
        if c.dep_ == "prep" and c.text.lower() in spec.preps:
            for g in c.children:
                if pred(g):
                    return g, "iii"
        if c.dep_ == "advcl" and c.lemma_.lower() in ("use", "leverage", "employ"):
            for g in c.children:
                if pred(g):
                    return g, "iv"
    return None, None


def effective_agent(V, spec):
    """(agente, delegou, padrao, token do instrumento). Precedencia da r1: sujeito-instrumento
    (na ordem dos polos) > delegacao (na ordem dos polos) > sujeito eu > outro."""
    subj = [c for c in V.children if c.dep_ in ("nsubj", "nsubjpass")]
    for node, pred in spec.poles:
        for s in subj:
            if pred(s) and not (spec.strict and s.dep_ != "nsubj"):
                return node, False, "subj", s
    for node, pred in spec.poles:
        t, pat = deleg_tok(V, pred, spec)
        if t is not None:
            return node, True, pat, t
    if any(is_self_clean(s) for s in subj):
        return SELF_NODE, False, "self", None
    return "other", False, None, None


def routed(tok, spec):
    if is_competence(tok):
        return True
    return spec.conc and conc_id(tok) is not None


def doc_edges(doc, spec):
    """Arestas (src, dst, tipo) e atos {i_token: (id_verbo, agente, delegou, padrao, instrumento)}."""
    edges, acts = [], {}
    pole_nodes = {n for n, _ in spec.poles}
    for tok in doc:
        if tok.pos_ != "VERB":
            continue
        vid = node_id(tok, spec)
        subs = [c for c in tok.children if c.dep_ in ("nsubj", "nsubjpass")]
        objs = [c for c in tok.children if c.dep_ in ("dobj", "obj", "dative", "attr")]
        for s in subs:
            sid = node_id(s, spec)
            if sid and vid and sid != vid:
                edges.append((sid, vid, "agent"))
        for o in objs:
            oid = node_id(o, spec)
            if oid and vid and oid != vid:
                edges.append((vid, oid, "patient"))
        if routed(tok, spec) and vid:
            ag, deleg, pat, itok = effective_agent(tok, spec)
            acts[tok.i] = (vid, ag, deleg, pat, itok.text.lower() if itok is not None else None)
            if ag in pole_nodes:
                if not (spec.strict and pat == "subj"):
                    edges.append((ag, vid, "agent_eff"))
                if deleg:
                    edges.append((SELF_NODE, ag, "delegate"))
    return edges, acts


# ----------------------------------------------------------------------------- corpus
def strip_quotes(raw, label):
    """PR-5: tira o texto citado antes da limpeza. HN: paragrafos que comecam com '>' e
    paragrafos inteiros em italico com 5+ palavras. Reddit: linhas que comecam com '>'."""
    if not raw or raw == "None":
        return raw
    if label == "hn":
        keep = []
        for p in re.split(r"<p>", raw):
            u = html.unescape(p).strip()
            if u.startswith(">"):
                continue
            if re.fullmatch(r"\s*<i>.*</i>\s*", p, flags=re.S) and len(re.sub(r"<[^>]+>", " ", u).split()) >= 5:
                continue
            keep.append(p)
        return "<p>".join(keep)
    return "\n".join(l for l in raw.split("\n") if not html.unescape(l).lstrip().startswith(">"))


def gen_normalize(text):
    for rx, rep in GEN_NORMALIZE:
        text = rx.sub(rep, text)
    return text


def load_corpus(label, variant="base"):
    """Mesmo universo e mesmo texto da r1 (analyze_timing_users.load). Na variante sens o filtro de
    nove marcadores e aplicado ao texto integral (mesmo universo) e so depois sai o texto citado."""
    path = DATA / ("hn_clean.jsonl" if label == "hn" else "reddit_clean.jsonl")
    if not path.exists():
        # Pacote publico, Reddit: os posts nao sao redistribuidos. Valem os documentos ja extraidos por este script
        # (data/r2_docs_<label>[_sens].jsonl), sem text_r e text_g; n_chars guarda o tamanho do texto.
        docs = DATA / f"r2_docs_{label}{'_sens' if variant == 'sens' else ''}.jsonl"
        print(f"sem {path.name}: usando {docs.name} (sem o texto)", flush=True)
        return [json.loads(l) for l in docs.open(encoding="utf-8")]
    out = []
    for l in path.open():
        r = json.loads(l)
        title = clean(r.get("title"))
        body_raw = r.get("story_text") or r.get("comment_text")
        text = clean(body_raw)
        if not passes_term_filter(title, text):
            continue
        full = (title + ". " + text).strip(". ").strip()
        if len(full) < 5:
            continue
        if variant == "sens":
            text = clean(strip_quotes(body_raw, label))
        txt = ct.normalize_bigrams((title + ". " + text).strip(". ").strip())[:4000]
        if len(txt) < 5:
            continue
        out.append({"id": r["objectID"], "date": r["created_at"][:10], "author": r.get("author") or "?",
                    "type": r.get("type"), "title": title[:200], "story_id": str(r.get("story_id")),
                    "community": r.get("subreddit") or "hn", "text_r": txt,
                    "text_g": gen_normalize(txt), "n_full": len(full)})
    return out


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "hn"
    variant = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--variant=")), "base")
    nproc = int(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--nproc=")), "8"))
    suffix = "" if variant == "base" else f"_{variant}"
    rows = load_corpus(label, variant)
    if rows and "text_r" not in rows[0]:
        sys.exit("analyze_r2_parse.py precisa dos posts (data/reddit_clean.jsonl, coletado por fetch_reddit.py)")
    changed = [i for i, r in enumerate(rows) if r["text_g"] != r["text_r"]]
    print(f"corpus={label} variante={variant} docs={len(rows)}  textos alterados pela normalizacao GEN: {len(changed)}", flush=True)
    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    print(f"spaCy {spacy.__version__} / en_core_web_sm {nlp.meta.get('version')}; tokens movidos de TOOL para GEN: {sorted(MOVED)}", flush=True)

    edges = {s.name: [None] * len(rows) for fam in FAMILIES.values() for s in fam}
    docs_out, acts_out = [], []

    def handle(doc, i, fam):
        r = rows[i]
        per_spec = {}
        for spec in FAMILIES[fam]:
            e, a = doc_edges(doc, spec)
            edges[spec.name][i] = e
            per_spec[spec.name] = a
        master = per_spec[MASTER[fam]]
        for ti, (vid, ag, deleg, pat, itok) in master.items():
            tok = doc[ti]
            sent = tok.sent
            rec = {"fam": fam, "doc": r["id"], "i": ti, "verb": vid, "lemma": tok.lemma_.lower(),
                   "cls": VERB_CLASS.get(vid), "comp": bool(is_competence(tok)),
                   "conc": conc_id(tok) is not None and not is_competence(tok),
                   "agent": ag, "deleg": deleg, "pat": pat, "itok": itok,
                   "subj": " ".join(c.text for c in tok.children if c.dep_ in ("nsubj", "nsubjpass")),
                   "obj": " ".join(c.text for c in tok.children if c.dep_ in ("dobj", "obj")),
                   "dep": tok.dep_, "head": tok.head.lemma_.lower(), "tok": tok.text,
                   "sent": sent.text.strip()[:400], "tok_idx": tok.idx, "sent_start": sent.start_char,
                   "sent_end": sent.end_char,
                   "sent_ai": any(is_ai_clean(t) for t in sent)}
            if fam == "r":
                rec["sent_tool"] = any(ct.is_tool(t) for t in sent)
                w = per_spec["r1w"].get(ti)
                rec["agent_w"], rec["deleg_w"], rec["pat_w"] = (w[1], w[2], w[3]) if w else (None, None, None)
                x = per_spec["s1"].get(ti)
                rec["agent_s"], rec["pat_s"] = (x[1], x[3]) if x else (None, None)
            else:
                rec["sent_gen"] = any(is_gen(t) for t in sent)
                rec["sent_toolp"] = any(is_toolp(t) for t in sent)
                rec["sent_hired"] = any(is_hired(t) for t in sent)
                w = per_spec["gw"].get(ti)
                rec["agent_w"], rec["deleg_w"], rec["pat_w"] = (w[1], w[2], w[3]) if w else (None, None, None)
                for nm in ("h", "hv"):
                    x = per_spec[nm].get(ti)
                    rec[f"agent_{nm}"] = x[1] if x else None
                if itok and ag == GEN_NODE:
                    rec["gen_group"] = GEN_TOK2GROUP.get(itok)
            acts_out.append(rec)
        if fam == "r":
            drec = {k: r[k] for k in ("id", "date", "author", "type", "title", "story_id", "community", "n_full")}
            drec["n_chars"] = len(r["text_r"])
            drec["m_ai"] = int(any(is_ai_clean(t) for t in doc))
            drec["m_tool"] = int(any(ct.is_tool(t) for t in doc))
            docs_out.append(drec)
            return drec
        return None

    drecs = {}
    for i, doc in enumerate(nlp.pipe([r["text_r"] for r in rows], batch_size=64, n_process=nproc)):
        drecs[i] = handle(doc, i, "r")
        if i not in changed_set(changed):
            mark_g(doc, i, rows, drecs, handle)
        if (i + 1) % 1000 == 0:
            print(f"  familia r: {i + 1}/{len(rows)}", flush=True)
    for k, doc in enumerate(nlp.pipe([rows[i]["text_g"] for i in changed], batch_size=64, n_process=1)):
        mark_g(doc, changed[k], rows, drecs, handle)
    print(f"  familia g: reparse de {len(changed)} docs com texto normalizado", flush=True)

    with (DATA / f"r2_docs_{label}{suffix}.jsonl").open("w") as fh:
        for d in docs_out:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    with (DATA / f"r2_acts_{label}{suffix}.jsonl").open("w") as fh:
        for a in acts_out:
            fh.write(json.dumps(a, ensure_ascii=False) + "\n")
    with (DATA / f"r2_edges_{label}{suffix}.pkl").open("wb") as fh:
        pickle.dump({"ids": [r["id"] for r in rows], "edges": edges}, fh)
    na = sum(1 for a in acts_out if a["fam"] == "r")
    print(f"salvo: {len(docs_out)} docs, {na} atos (familia r), {len(acts_out) - na} atos (familia g)")


_CH = {}


def changed_set(changed):
    k = id(changed)
    if k not in _CH:
        _CH[k] = set(changed)
    return _CH[k]


def mark_g(doc, i, rows, drecs, handle):
    """Processa a familia g para o doc i e grava as mencoes dos polos novos no registro do doc."""
    handle(doc, i, "g")
    d = drecs[i]
    d["m_gen"] = int(any(is_gen(t) for t in doc))
    d["m_toolp"] = int(any(is_toolp(t) for t in doc))
    d["m_hired"] = int(any(is_hired(t) for t in doc))
    d["gen_groups"] = sorted({gen_group(t) for t in doc if is_gen(t)})


if __name__ == "__main__":
    main()
