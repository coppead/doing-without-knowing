#!/usr/bin/env python3
"""
analyze_launch_nocraft.py — (A9) resposta ao R3 3.7: contagem sistematica, com denominador, dos
posts que anunciam um produto lancado/construido junto com a ausencia explicita do oficio
("without any coding experience", "I can't code", "non-technical"), por ano e plataforma.

Universo: HN = docs que passam o filtro de 9 marcadores (o mesmo da rede); Reddit = todos os docs de
r/indiehackers e r/solopreneur (a comunidade identifica o falante, como na Figura 3 e na Tabela 1).
  launch  = narra ter lancado/construido/entregue algo (verbo no passado ou "Show HN")
  nocraft = declara ausencia do oficio tecnico (padroes abaixo)
Reporta por ano: N docs, N launch, N launch&nocraft, taxa por 1.000 docs e por 100 launch; e
quantos dos launch&nocraft mencionam IA. Imprime exemplos para conferencia de precisao.

Saida: stdout + data/launch_nocraft.json
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from analyze_network import clean
from analyze_clean import passes_term_filter

HERE = Path(__file__).parent
DATA = HERE / "data"

LAUNCH = re.compile(
    r"(?:^|\b(?:i|we)(?:'ve| have| had)? (?:just |finally |recently |now |already |actually )?)"
    r"(?:launched|shipped|built|released|made|created|published|developed|coded)\b"
    r"|\b(?:launched|shipped|built|released|made|created|published) (?:my|our)\b|^show hn\b", re.I | re.M)
SKILL = r"(coding|programming|code|coder|dev|development|developer|technical|tech|software|engineering|\w+)"
# ausencia do oficio DITA PELO PROPRIO AUTOR (auto-descricao), nao publico-alvo ("for non-technical founders")
NOCRAFT = re.compile("|".join([
    r"\bi(?:'m| am) (?:a |an )?(?:solo |total |complete )?(?:non[- ]?(?:technical|tech|coder|developer|programmer)"
    r"|not (?:a |an )?(?:developer|programmer|coder|dev|software engineer|technical|tech person))\b",
    r"\bas (?:a |an )?(?:solo )?non[- ]?(?:technical|tech|coder|developer|programmer)\b",
    r"\bi (?:can'?t|cannot|couldn'?t|could not|don'?t know how to|didn'?t know how to|never learned (?:how )?to) (?:code|program)\b",
    r"\bi (?:have|had|'ve)(?: got)? (?:no|zero|0|little|limited|very little) (?:prior |previous |real |formal )?"
    r"(?:coding|programming|code|dev|development|technical|tech|software|engineering) (?:experience|knowledge|skills?|background)\b",
    r"\bi(?:'ve| have)? never (?:written|wrote|coded) (?:a line of |a single line of |any )?code\b",
    r"\bi (?:don'?t|didn'?t|do not|did not) (?:know|write) (?:how to code|any code|a (?:single )?line of code|\w+script|python|swift|react|kotlin)\b",
]), re.I)
# formas que so contam em frase em 1a pessoa que tambem narra o proprio lancamento
NOCRAFT_CTX = re.compile("|".join([
    r"\bwithout (?:any |much |prior |previous |a line of |an? )?\w+ ?(?:experience|knowledge|skills?|background)\b",
    r"\bwith (?:no|zero|0|little) (?:prior |previous )?(?:coding|programming|code|dev|development|technical|tech|software) (?:experience|knowledge|skills?|background)\b",
    r"\bwithout (?:knowing|learning) (?:how to )?(?:code|program|\w+script|python|swift|react)\b",
    r"\bwithout writing (?:a single line of |any |a line of )?code\b",
]), re.I)
SENT = re.compile(r"(?<=[.!?])\s+|\n+")


def nocraft_match(blob):
    for sent in SENT.split(blob):
        m = NOCRAFT.search(sent)
        if m:
            return m, sent
        m = NOCRAFT_CTX.search(sent)
        if m and LAUNCH.search(sent):
            return m, sent
    return None, None


AI = re.compile(
    r"\b(ai|a\.i\.|chatgpt|gpt-?\d?\w*|gpt|claude|cursor|copilot|llms?|lovable|bolt|v0|replit agent|"
    r"windsurf|gemini|midjourney|openai|anthropic|vibe[- ]?cod\w*|prompt\w*)\b", re.I)


FEATS = DATA / "features_launch_reddit.jsonl"


def docs():
    for label, fname in (("hn", "hn_clean.jsonl"), ("reddit", "reddit_clean.jsonl")):
        if not (DATA / fname).exists():
            continue                      # Reddit sem os posts (pacote publico): entra por FEATS, em main()
        for l in (DATA / fname).open():
            r = json.loads(l)
            title = clean(r.get("title"))
            text = clean(r.get("story_text") or r.get("comment_text"))
            # HN: filtro de 9 marcadores; Reddit: a comunidade identifica o falante (como na Figura 3)
            if label == "hn" and not passes_term_filter(title, text):
                continue
            blob = (title + ".\n" + text).strip(".\n").strip()
            if len(blob) < 5:
                continue
            yield label, r["created_at"][:4], r["objectID"], blob


def marks():
    """(plataforma, ano, id, launch, nocraft, menciona IA ou None, frase) de cada documento. Com os posts, as marcas
    saem do texto; as do Reddit ficam gravadas, sem texto, em FEATS. Sem os posts do Reddit, valem as gravadas."""
    out = []
    for label, y, oid, blob in docs():
        is_l = any(LAUNCH.search(x) for x in SENT.split(blob))
        m, sent = nocraft_match(blob)
        has_ai = bool(AI.search(blob)) if (is_l and m) else None
        out.append((label, y, oid, is_l, bool(m), has_ai, sent[:300] if (is_l and m) else None))
    if (DATA / "reddit_clean.jsonl").exists():
        with FEATS.open("w", encoding="utf-8") as fh:
            for label, y, oid, is_l, nc_, has_ai, _ in out:
                if label == "reddit":
                    fh.write(json.dumps({"id": oid, "year": y, "launch": is_l, "nocraft": nc_, "ai": has_ai}) + "\n")
    else:
        print(f"sem reddit_clean.jsonl: usando as marcas por documento de {FEATS.name}")
        for l in FEATS.open(encoding="utf-8"):
            r = json.loads(l)
            out.append(("reddit", r["year"], r["id"], r["launch"], r["nocraft"], r["ai"],
                        "[text removed]" if (r["launch"] and r["nocraft"]) else None))
    return out


def main():
    n = Counter(); nl = Counter(); nlc = Counter(); nlc_ai = Counter(); nc = Counter()
    ex = defaultdict(list)
    for label, y, oid, is_l, m, has_ai, sent in marks():
        k = (label, y)
        n[k] += 1
        if m:
            nc[k] += 1
        if is_l:
            nl[k] += 1
            if m:
                nlc[k] += 1
                nlc_ai[k] += has_ai
                ex[k].append((oid, has_ai, sent))

    res = {}
    for label in ("hn", "reddit"):
        print(f"\n== {label.upper()}")
        print(f"  {'ano':<5} {'docs':>6} {'launch':>7} {'l&nocraft':>9} {'c/IA':>5} {'/1000 docs':>10} {'/100 launch':>11}")
        for y in sorted({yy for (lb, yy) in n if lb == label}):
            k = (label, y)
            r1000 = nlc[k] / n[k] * 1000 if n[k] else 0
            r100 = nlc[k] / nl[k] * 100 if nl[k] else 0
            res[f"{label}_{y}"] = {"docs": n[k], "launch": nl[k], "nocraft_any": nc[k], "launch_nocraft": nlc[k],
                                   "launch_nocraft_ai": nlc_ai[k], "per_1000_docs": r1000, "per_100_launch": r100}
            print(f"  {y:<5} {n[k]:>6} {nl[k]:>7} {nlc[k]:>9} {nlc_ai[k]:>5} {r1000:>10.1f} {r100:>11.1f}")
    json.dump({"by_platform_year": res,
               "examples": {f"{a}_{b}": v for (a, b), v in ex.items()}},
              (DATA / "launch_nocraft.json").open("w"), ensure_ascii=False, indent=1)

    print("\nEXEMPLOS (conferencia de precisao; ate 4 por ano)")
    for k in sorted(ex):
        for oid, has_ai, snip in ex[k][:40]:
            print(f"  [{k[0]} {k[1]} {oid} IA={int(has_ai)}] ...{snip}...")


if __name__ == "__main__":
    main()
