#!/usr/bin/env python3
"""
analyze_credit_llm.py — (A7/A8) resposta ao R3 5.2/5.3/3.8/4.2: credito a IA vs credito a
ferramentas nao-IA, e TOM da disclosure (plain vs hedged), por plataforma, comunidade e ano.
Anotacao por modelo local (IBM Granite 4.1 via Ollama), temperatura 0, saida JSON, incremental.

Amostras (pos-choque, filtro 9 marcadores, HN + Reddit):
  S1 = CENSO dos docs que mencionam IA (token de IA presente)          -> tom, credito, comunidade
  S2 = amostra aleatoria dos docs que NAO mencionam IA (HN 500, Reddit 300, estratificada por ano)
       -> baseline de credito a ferramentas e captura de creditos a IA sem token (Lovable, v0...)

Uso: python3 -u analyze_credit_llm.py [--dry]     Saida: data/credit_llm.jsonl (resumivel)
"""
import json
import random
import sys
import time
import urllib.request
from collections import defaultdict
from datetime import date
from pathlib import Path

from analyze_network import SHOCK, SEED, clean
from analyze_clean import passes_term_filter

HERE = Path(__file__).parent
OUT = HERE / "data" / "credit_llm.jsonl"
MODEL = "granite4.1:30b"
MAXCHARS = 1500
N_S2 = {"hn": 500, "reddit": 300}

PROMPT = """You label a public forum post written by a solo entrepreneur / indie founder. Read it and answer with JSON only.

Definitions:
- builds_own: TRUE if the author narrates building, making, launching or shipping THEIR OWN product, app, site, business or content (not just discussing others' products, asking a question, or giving generic advice).
- ai_used_own_work: TRUE if the author says they used an AI tool (ChatGPT, Claude, GPT, Cursor, Copilot, Lovable, v0, Bolt, Midjourney, "AI", "LLM", etc.) in ANY way for their own work (writing, coding, design, research, planning, brainstorming, assets).
- exec_ai: TRUE only if the author says an AI tool PRODUCED their own artifact: wrote their code, copy, designs, or generated their assets/content. A product that merely "uses AI" or "is AI-powered" does NOT count.
- concep_ai: TRUE only if the author says they used an AI tool to DECIDE or PLAN the business (what to build, strategy, pricing, validation, market research).
- tool_named: TRUE if the author names a specific NON-AI tool, service, framework or platform they used to build or run their own product (e.g. Stripe, Shopify, Webflow, WordPress, Next.js, React, Django, Rails, Supabase, Firebase, AWS, Vercel, Heroku, GitHub, Figma, Notion, Zapier, Bubble, Airtable, Substack, Gumroad).
- tool_names: list of those non-AI tools named (empty list if none).
- ai_tone: how the author frames their own AI use. "none" if ai_used_own_work is false. "plain" if AI use is narrated matter-of-factly or proudly, as an ordinary part of building. "hedged" if the author is apologetic, defensive, justifying, anticipating criticism, or adds disclaimers about having used AI or about the quality of AI-made work (e.g. "I know vibe coding gets hate, but", "before you judge", "I did review everything", "not just an AI wrapper").

Examples:
POST: "Built the whole MVP with Cursor and Claude in a weekend. Stripe for payments, deployed on Vercel. 12 paying users." -> {"builds_own": true, "ai_used_own_work": true, "exec_ai": true, "concep_ai": false, "tool_named": true, "tool_names": ["Stripe", "Vercel"], "ai_tone": "plain"}
POST: "I know AI-generated code is controversial here, and yes I used Copilot, but I reviewed every line. Launching my invoicing app today." -> {"builds_own": true, "ai_used_own_work": true, "exec_ai": true, "concep_ai": false, "tool_named": false, "tool_names": [], "ai_tone": "hedged"}
POST: "Launched my AI-powered resume checker. Built it by hand in Django over 3 months." -> {"builds_own": true, "ai_used_own_work": false, "exec_ai": false, "concep_ai": false, "tool_named": true, "tool_names": ["Django"], "ai_tone": "none"}
POST: "Asked ChatGPT which niche to go after and it suggested dentists. Still coding it myself." -> {"builds_own": true, "ai_used_own_work": true, "exec_ai": false, "concep_ai": true, "tool_named": false, "tool_names": [], "ai_tone": "plain"}
POST: "What's the best way to find a technical cofounder?" -> {"builds_own": false, "ai_used_own_work": false, "exec_ai": false, "concep_ai": false, "tool_named": false, "tool_names": [], "ai_tone": "none"}

POST: %s

Answer ONLY with JSON with keys builds_own, ai_used_own_work, exec_ai, concep_ai, tool_named, tool_names, ai_tone."""


def d(s):
    return date(int(s[:4]), int(s[5:7]), int(s[8:10]))


def load_pool():
    flags = {}
    for label in ("hn", "reddit"):
        for l in (HERE / "data" / f"timing_docs_{label}.jsonl").open():
            r = json.loads(l)
            flags[r["id"]] = r
    pool = []
    for label in ("hn", "reddit"):
        path = HERE / "data" / ("hn_clean.jsonl" if label == "hn" else "reddit_clean.jsonl")
        for l in path.open():
            r = json.loads(l)
            title = clean(r.get("title"))
            text = clean(r.get("story_text") or r.get("comment_text"))
            if not passes_term_filter(title, text):
                continue
            ds = r["created_at"][:10]
            if ds < SHOCK:
                continue
            f = flags.get(r["objectID"])
            if f is None:
                continue
            txt = (title + ". " + text).strip(". ").strip()
            if len(txt) < 5:
                continue
            pool.append({"id": r["objectID"], "platform": label,
                         "community": "hn" if label == "hn" else r.get("subreddit", "?"),
                         "date": ds, "year": ds[:4], "author": r.get("author") or "?",
                         "mentions_ai": f["mentions_ai"], "mentions_tool": f["mentions_tool"],
                         "ai_acts": f["ai_acts"], "self_acts": f["self_acts"],
                         "text": txt[:MAXCHARS]})
    return pool


def sample(pool):
    rng = random.Random(SEED)
    s1 = [p for p in pool if p["mentions_ai"]]
    s2 = []
    for label, n in N_S2.items():
        rest = [p for p in pool if p["platform"] == label and not p["mentions_ai"]]
        by_year = defaultdict(list)
        for p in rest:
            by_year[p["year"]].append(p)
        for y, grp in by_year.items():
            k = round(n * len(grp) / len(rest))
            rng.shuffle(grp)
            s2.extend(grp[:k])
    for p in s1:
        p["sample"] = "S1"
    for p in s2:
        p["sample"] = "S2"
    return s1 + s2


def ask(text):
    body = json.dumps({"model": MODEL, "prompt": PROMPT % text, "stream": False,
                       "format": "json", "options": {"temperature": 0}}).encode()
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate", body,
                                 {"Content-Type": "application/json"})
    resp = json.loads(urllib.request.urlopen(req, timeout=600).read())
    raw = resp["response"]
    dd = json.loads(raw)
    tone = str(dd.get("ai_tone", "none")).lower()
    if tone not in ("none", "plain", "hedged"):
        tone = "none"
    return {"builds_own": bool(dd.get("builds_own")), "ai_used_own_work": bool(dd.get("ai_used_own_work")),
            "exec_ai": bool(dd.get("exec_ai")), "concep_ai": bool(dd.get("concep_ai")),
            "tool_named": bool(dd.get("tool_named")),
            "tool_names": [str(x) for x in (dd.get("tool_names") or [])][:10], "ai_tone": tone}, raw


def main():
    dry = "--dry" in sys.argv
    pool = load_pool()
    todo = sample(pool)
    n1 = sum(1 for p in todo if p["sample"] == "S1")
    print(f"pool pos-choque={len(pool)}  S1 (menciona IA)={n1}  S2 (amostra sem IA)={len(todo)-n1}  total={len(todo)}", flush=True)
    if dry:
        return
    done = set()
    if OUT.exists():
        for l in OUT.open():
            done.add(json.loads(l)["id"])
    print(f"ja rotulados: {len(done)}", flush=True)
    t0 = time.time()
    k = 0
    with OUT.open("a") as fh:
        for p in todo:
            if p["id"] in done:
                continue
            try:
                lab, raw = ask(p["text"])
            except Exception as e:
                print(f"  erro em {p['id']}: {str(e)[:80]}", flush=True)
                time.sleep(2)
                continue
            rec = {k2: v for k2, v in p.items() if k2 != "text"}
            rec.update(lab)
            rec["model"] = MODEL
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            k += 1
            if k % 25 == 0:
                el = time.time() - t0
                print(f"  {k} rotulados ({len(done)+k}/{len(todo)})  {el/k:.1f}s/post  restante ~{(len(todo)-len(done)-k)*el/k/60:.0f} min", flush=True)
    print("fim", flush=True)


if __name__ == "__main__":
    main()
