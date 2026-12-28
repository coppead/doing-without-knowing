#!/usr/bin/env python3
"""
analyze_credit_summary.py — resume data/credit_llm.jsonl (rotulos Granite) para o §4.4 revisado:
  (1) entre posts que narram construir o proprio produto (builds_own): taxa de exec_ai, de
      ai_used_own_work e de tool_named, por plataforma/comunidade e por ano; razao IA/ferramenta
      (baseline pedida pelo R3 3.8)
  (2) tom da disclosure entre quem usou IA no proprio trabalho: plain vs hedged, por comunidade
      e por ano (teste de desejabilidade social vs ilusao de autoria, R3 5.3)
  (3) creditos a IA em posts SEM token de IA (S2): quanto o filtro lexical perdeu
Limpeza: o Granite listou algumas IAs (openai, cursor, lovable, claude...) em tool_names; elas saem da
lista de ferramentas nao-IA e tool_named e recalculado (fica True so se sobrar ferramenta nao-IA).
Pesos: S1 e censo dos docs que mencionam IA; S2 e amostra dos demais (peso = N_resto / n_S2 por plataforma).
Funciona com o jsonl parcial (reporta n).
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
rows = [json.loads(l) for l in (HERE / "data" / "credit_llm.jsonl").open()]
AI_NAME = re.compile(r"openai|cursor|lovable|claude|anthropic|groq|gemini|elevenlabs|langchain|llama|openrouter|"
                     r"midjourney|chatgpt|gpt|copilot|^v0$|^bolt|windsurf|perplexity|hugging ?face|whisper|mistral|"
                     r"ollama|replicate|deepseek|\bai\b|\.ai$|llm|^mcp$", re.I)
n_fix = 0
for r in rows:
    keep = [t for t in r["tool_names"] if not AI_NAME.search(t.strip())]
    if len(keep) != len(r["tool_names"]):
        n_fix += 1
    r["tool_names"] = keep
    r["tool_named"] = bool(r["tool_named"] and keep)
print(f"limpeza de tool_names: {n_fix} docs tinham IA listada como ferramenta")
print(f"rotulados: {len(rows)}  (S1={sum(r['sample']=='S1' for r in rows)}, S2={sum(r['sample']=='S2' for r in rows)})\n")

# populacao por plataforma (para pesos)
pop = Counter()
for label in ("hn", "reddit"):
    for l in (HERE / "data" / f"timing_docs_{label}.jsonl").open():
        r = json.loads(l)
        if r["date"] >= "2022-11-30":
            pop[(label, r["mentions_ai"])] += 1
n_s2 = Counter((r["platform"]) for r in rows if r["sample"] == "S2")
def weight(r):
    if r["sample"] == "S1":
        return 1.0
    return pop[(r["platform"], 0)] / max(n_s2[r["platform"]], 1)

def rate(sub, key, w=True):
    num = sum((weight(r) if w else 1) for r in sub if r[key])
    den = sum((weight(r) if w else 1) for r in sub)
    return num / den * 100 if den else float("nan"), den

def block(title, groups):
    print(title)
    print(f"  {'grupo':<22} {'n rot.':>6} {'n pond.':>8} | {'%builds_own':>11} | entre builds_own: {'%ai_used':>8} {'%exec_ai':>8} {'%concep':>7} {'%tool_named':>11} {'IA/ferr':>7}")
    for g, sub in groups:
        g = g if isinstance(g, str) else " ".join(g)
        if not sub:
            continue
        b = [r for r in sub if r["builds_own"]]
        pb, den = rate(sub, "builds_own")
        pa, _ = rate(b, "ai_used_own_work"); pe, _ = rate(b, "exec_ai"); pc, _ = rate(b, "concep_ai"); pt, _ = rate(b, "tool_named")
        ratio = pe / pt if pt else float("nan")
        print(f"  {g:<22} {len(sub):>6} {den:>8.0f} | {pb:>10.1f}% | {pa:>7.1f}% {pe:>7.1f}% {pc:>6.1f}% {pt:>10.1f}% {ratio:>7.2f}")
    print()

by_comm = defaultdict(list); by_year = defaultdict(list); by_cy = defaultdict(list)
for r in rows:
    by_comm[r["community"]].append(r); by_year[(r["platform"], r["year"])].append(r)
block("(1) POR COMUNIDADE (ponderado para a populacao pos-choque)", sorted(by_comm.items()))
block("(1) POR PLATAFORMA E ANO", sorted(by_year.items(), key=lambda kv: kv[0]))

print("(2) TOM DA DISCLOSURE entre posts em que o autor usou IA no proprio trabalho (nao ponderado; S1 e censo)")
print(f"  {'grupo':<22} {'n':>5} {'plain':>6} {'hedged':>7} {'%hedged':>8}")
def tone_block(groups):
    for g, sub in groups:
        g = g if isinstance(g, str) else " ".join(g)
        u = [r for r in sub if r["ai_used_own_work"] and r["sample"] == "S1"]      # so o censo, como diz o titulo
        if not u:
            continue
        c = Counter(r["ai_tone"] for r in u)
        h = c["hedged"]; p = c["plain"]
        print(f"  {g:<22} {len(u):>5} {p:>6} {h:>7} {h/max(h+p,1)*100:>7.1f}%")
tone_block(sorted(by_comm.items()))
print("  ---")
tone_block(sorted(by_year.items(), key=lambda kv: kv[0]))
print("  --- so exec_ai=True")
for g, sub in sorted(by_comm.items()):
    u = [r for r in sub if r["exec_ai"] and r["sample"] == "S1"]
    if u:
        c = Counter(r["ai_tone"] for r in u)
        print(f"  {g:<22} {len(u):>5} {c['plain']:>6} {c['hedged']:>7} {c['hedged']/max(c['hedged']+c['plain'],1)*100:>7.1f}%")

print("\n(3) CREDITO A IA SEM TOKEN LEXICAL DE IA (amostra S2)")
s2 = [r for r in rows if r["sample"] == "S2"]
if s2:
    e = [r for r in s2 if r["exec_ai"]]; u = [r for r in s2 if r["ai_used_own_work"]]
    print(f"  S2 rotulados={len(s2)}  ai_used_own_work={len(u)} ({len(u)/len(s2)*100:.1f}%)  exec_ai={len(e)} ({len(e)/len(s2)*100:.1f}%)")
    for r in e[:5]:
        print(f"    • {r['platform']} {r['date']} {r['id']}")

print("\n(4) FERRAMENTAS MAIS NOMEADAS (entre builds_own)")
tc = Counter(t.strip().lower() for r in rows if r["builds_own"] for t in r["tool_names"])
print("  ", tc.most_common(25))
