#!/usr/bin/env python3
"""
analyze_r2_acts.py — segunda rodada SSHO: analises no nivel do ato e do documento, a partir de
data/r2_acts_*.jsonl e data/r2_docs_*.jsonl. Registro previo: protocolo datado de 10/11/2026 (S7.1).

  PR-2  delegado humano (contagens)
  PR-3  verbos de concepcao: atos por agente e taxa de roteamento a maquina por classe de verbo
  PR-4  modelo no nivel do ato (logit com penalizacao de Firth, IC por bootstrap de autores)
  PR-5  contagens de atos sem citacoes, reposts e autores automaticos ou nao identificaveis
  PR-6  marcas de LLM: fracao por ano, delegacao em marcados e nao marcados
  PR-7  nomeacao de IA por contexto (lancamentos, comentarios em topicos de IA, resto)
  PR-8  escada sem selecao e razao "agente por nomeacao" (coluna nova da Tabela 1)

Uso:   python3 -u analyze_r2_acts.py [--boot=1000]
Saida: stdout + data/r2_acts_results.json
"""
import json
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
from scipy import stats

from analyze_network import SHOCK
from analyze_clean import UNAMBIG_AI
from analyze_r2_parse import VERB_CLASS

HERE = Path(__file__).parent
DATA = HERE / "data"
AI, TOOL, GEN, TOOLP, HIRED, SELF = "<AI>", "<TOOL>", "<GEN>", "<TOOLP>", "<HIRED>", "<SELF>"
CLASSES = ["making", "symbolic", "operation", "learning", "conception"]
RNG = np.random.default_rng(42)


def load(label, suffix=""):
    docs = {}
    for l in (DATA / f"r2_docs_{label}{suffix}.jsonl").open():
        r = json.loads(l)
        docs[r["id"]] = r
    acts = [json.loads(l) for l in (DATA / f"r2_acts_{label}{suffix}.jsonl").open()]
    return docs, acts


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def rate(k, n):
    lo, hi = wilson(k, n)
    return {"k": int(k), "n": int(n), "pct": (100 * k / n if n else None),
            "lo": (100 * lo if n else None), "hi": (100 * hi if n else None)}


def fmt(r):
    return "n/a" if not r["n"] else f"{r['pct']:.1f}% ({r['k']}/{r['n']}; {r['lo']:.1f} a {r['hi']:.1f})"


# ----------------------------------------------------------------------------- Firth
def firth_logit(X, y, iters=60, tol=1e-8):
    """Logit com penalizacao de Firth (Jeffreys). Devolve beta."""
    n, k = X.shape
    b = np.zeros(k)
    for _ in range(iters):
        eta = X @ b
        p = 1 / (1 + np.exp(-eta))
        W = p * (1 - p)
        XtW = X.T * W
        I = XtW @ X
        try:
            Iinv = np.linalg.inv(I)
        except np.linalg.LinAlgError:
            Iinv = np.linalg.pinv(I)
        h = np.einsum("ij,jk,ik->i", X, Iinv, X) * W
        U = X.T @ (y - p + h * (0.5 - p))
        step = Iinv @ U
        step = np.clip(step, -5, 5)
        b = b + step
        if np.max(np.abs(step)) < tol:
            break
    return b


def design(rows, insts, classes):
    """Colunas: intercepto, instrumento (ref = ultimo de insts), classe (ref = making),
    instrumento x classe, late."""
    names = ["const"] + [f"inst[{i}]" for i in insts[:-1]] + [f"cls[{c}]" for c in classes[1:]] + \
            [f"inst[{i}]:cls[{c}]" for i in insts[:-1] for c in classes[1:]] + ["late"]
    X = np.zeros((len(rows), len(names)))
    for r_i, r in enumerate(rows):
        X[r_i, 0] = 1
        for j, i in enumerate(insts[:-1]):
            if r["inst"] == i:
                X[r_i, 1 + j] = 1
        for j, c in enumerate(classes[1:]):
            if r["cls"] == c:
                X[r_i, len(insts) + j] = 1
        for a, i in enumerate(insts[:-1]):
            for j, c in enumerate(classes[1:]):
                if r["inst"] == i and r["cls"] == c:
                    X[r_i, len(insts) + len(classes) - 1 + a * (len(classes) - 1) + j] = 1
        X[r_i, -1] = r["late"]
    return X, names


def pair_rows(docs, acts, fam, insts, m_key, post_only=True):
    """Pares (ato, instrumento) para cada instrumento nomeado no documento."""
    rows = []
    for a in acts:
        if a["fam"] != fam or not a["cls"]:
            continue
        dd = docs[a["doc"]]
        if post_only and dd["date"] < SHOCK:
            continue
        for inst in insts:
            if dd.get(m_key[inst]):
                rows.append({"inst": inst, "cls": a["cls"], "y": int(a["agent"] == inst),
                             "late": int(dd["date"] >= "2025-01-01"), "author": dd["author"],
                             "verb": a["verb"], "doc": a["doc"]})
    return rows


def cell_table(rows, insts, classes):
    out = {}
    for i in insts:
        for c in classes:
            sub = [r for r in rows if r["inst"] == i and r["cls"] == c]
            out[f"{i}|{c}"] = rate(sum(r["y"] for r in sub), len(sub))
    return out


def fit_boot(rows, insts, classes, B):
    X, names = design(rows, insts, classes)
    y = np.array([r["y"] for r in rows], float)
    b = firth_logit(X, y)
    authors = sorted({r["author"] for r in rows})
    idx_by_author = defaultdict(list)
    for k, r in enumerate(rows):
        idx_by_author[r["author"]].append(k)
    idx_lists = [np.array(idx_by_author[a]) for a in authors]

    def derived(beta):
        """log-odds de cada celula (late = 0) e contrastes de interesse."""
        d = {}
        nI, nC = len(insts), len(classes)
        def lo(i, c):
            v = beta[0]
            if i < nI - 1:
                v += beta[1 + i]
            if c > 0:
                v += beta[nI + c - 1]
            if i < nI - 1 and c > 0:
                v += beta[nI + nC - 1 + i * (nC - 1) + c - 1]
            return v
        for i, inst in enumerate(insts):
            for c, cls in enumerate(classes):
                d[f"logodds[{inst}|{cls}]"] = lo(i, c)
        ref = nI - 1
        for i, inst in enumerate(insts[:-1]):
            for c, cls in enumerate(classes):
                d[f"logOR[{inst} vs {insts[ref]}|{cls}]"] = lo(i, c) - lo(ref, c)
        for c, cls in enumerate(classes[1:], 1):
            d[f"logOR[{cls} vs {classes[0]}|{insts[0]}]"] = lo(0, c) - lo(0, 0)
        d["late"] = beta[-1]
        return d
    point = derived(b)
    boots = defaultdict(list)
    for _ in range(B):
        pick = RNG.integers(0, len(authors), len(authors))
        ii = np.concatenate([idx_lists[k] for k in pick])
        try:
            bb = firth_logit(X[ii], y[ii])
        except Exception:
            continue
        for k, v in derived(bb).items():
            boots[k].append(v)
    res = {}
    for k, v in point.items():
        arr = np.array(boots[k])
        res[k] = {"est": float(v), "lo": float(np.percentile(arr, 2.5)), "hi": float(np.percentile(arr, 97.5))}
    return {"n_rows": len(rows), "n_authors": len(authors), "n_pos": int(y.sum()),
            "coef": dict(zip(names, map(float, b))), "derived": res}


def main():
    B = int(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--boot=")), "1000"))
    R = {}
    D, A = {}, {}
    for label in ("hn", "reddit"):
        D[label], A[label] = load(label)

    # ------------------------------------------------------------------ PR-3: atos por agente e classe
    print("=" * 100, "\nPR-3  ATOS POR AGENTE EFETIVO E CLASSE DE VERBO (familia r: polos da r1, regra original)")
    R["pr3"] = {}
    for label in ("hn", "reddit"):
        docs, acts = D[label], A[label]
        for per, cond in (("PRE", lambda dt: dt < SHOCK), ("POS", lambda dt: dt >= SHOCK),
                          ("EARLY", lambda dt: SHOCK <= dt <= "2024-12-31"), ("LATE", lambda dt: dt >= "2025-01-01")):
            if label == "reddit" and per in ("EARLY", "LATE"):
                continue
            sub = [a for a in acts if a["fam"] == "r" and cond(docs[a["doc"]]["date"])]
            if per == "PRE":      # janela equalizada do HN e do Reddit vem das redes; aqui, todo o pre desde 2019
                sub = [a for a in sub if docs[a["doc"]]["date"] >= "2019-01-01"]
            tab = {}
            for c in CLASSES:
                s = [a for a in sub if a["cls"] == c]
                ag = Counter(a["agent"] for a in s)
                s_ai = [a for a in s if docs[a["doc"]]["m_ai"]]
                tab[c] = {"n": len(s), "agents": dict(ag), "to_ai_all": rate(ag[AI], len(s)),
                          "to_ai_in_ai_docs": rate(sum(a["agent"] == AI for a in s_ai), len(s_ai)),
                          "self_share_of_attributed": rate(ag[SELF], ag[SELF] + ag[AI] + ag[TOOL])}
            byverb = {}
            for v in sorted({a["verb"] for a in sub}):
                s = [a for a in sub if a["verb"] == v]
                s_ai = [a for a in s if docs[a["doc"]]["m_ai"]]
                byverb[v] = {"cls": VERB_CLASS.get(v), "n": len(s), "self": sum(a["agent"] == SELF for a in s),
                             "ai": sum(a["agent"] == AI for a in s), "tool": sum(a["agent"] == TOOL for a in s),
                             "n_ai_docs": len(s_ai), "ai_in_ai_docs": sum(a["agent"] == AI for a in s_ai)}
            R["pr3"][f"{label}_{per}"] = {"by_class": tab, "by_verb": byverb}
            print(f"\n  {label} {per}: {len(sub)} atos")
            print(f"    {'classe':<11} {'n':>5} {'self':>5} {'IA':>4} {'ferr':>4} {'outro':>6} | a maquina, todos os docs | a maquina, docs que nomeiam IA")
            for c in CLASSES:
                t = tab[c]
                g = t["agents"]
                print(f"    {c:<11} {t['n']:>5} {g.get(SELF, 0):>5} {g.get(AI, 0):>4} {g.get(TOOL, 0):>4} {g.get('other', 0):>6} | "
                      f"{fmt(t['to_ai_all'])} | {fmt(t['to_ai_in_ai_docs'])}")
        # teste: concepcao vs producao simbolica, docs que nomeiam IA, pos
        t = R["pr3"][f"{label}_POS"]["by_class"]
        a_, b_ = t["conception"]["to_ai_in_ai_docs"], t["symbolic"]["to_ai_in_ai_docs"]
        if a_["n"] and b_["n"]:
            odds, p = stats.fisher_exact([[a_["k"], a_["n"] - a_["k"]], [b_["k"], b_["n"] - b_["k"]]])
            R["pr3"][f"{label}_POS"]["fisher_conception_vs_symbolic"] = {"odds": float(odds), "p": float(p)}
            print(f"    Fisher concepcao x producao simbolica (docs que nomeiam IA): OR={odds:.2f} p={p:.4f}")
        # verbos: tabela curta
        bv = R["pr3"][f"{label}_POS"]["by_verb"]
        print(f"    por verbo (POS; n, self, IA, IA em docs que nomeiam IA / n nesses docs):")
        for v, x in sorted(bv.items(), key=lambda kv: -kv[1]["n"]):
            if x["n"] >= 20:
                print(f"      {v:<11} {x['cls'] or '':<10} n={x['n']:<5} self={x['self']:<5} IA={x['ai']:<3} {x['ai_in_ai_docs']}/{x['n_ai_docs']}")

    # ------------------------------------------------------------------ PR-4: modelo no nivel do ato
    print("\n" + "=" * 100, "\nPR-4  MODELO NO NIVEL DO ATO: par (ato, instrumento nomeado no documento), y = ato roteado ao instrumento")
    R["pr4"] = {}
    insts = [AI, GEN, TOOLP]
    mk = {AI: "m_ai", GEN: "m_gen", TOOLP: "m_toolp"}
    for label in ("hn", "reddit"):
        rows = pair_rows(D[label], A[label], "g", insts, mk)
        cells = cell_table(rows, insts, CLASSES)
        res = fit_boot(rows, insts, CLASSES, B)
        res["cells"] = cells
        # versao compacta: producao simbolica x o resto dos verbos de tarefa x concepcao
        R["pr4"][label] = res
        print(f"\n  {label}: {res['n_rows']} pares, {res['n_pos']} positivos, {res['n_authors']} autores (bootstrap de autores, B={B})")
        print(f"    taxas observadas (roteado ao instrumento / atos em docs que o nomeiam):")
        print(f"    {'classe':<11} | {'IA':<34} | {'GEN':<30} | {'TOOL-linha':<30}")
        for c in CLASSES:
            print(f"    {c:<11} | {fmt(cells[f'{AI}|{c}']):<34} | {fmt(cells[f'{GEN}|{c}']):<30} | {fmt(cells[f'{TOOLP}|{c}']):<30}")
        print("    razoes de chances (Firth; IC 95% bootstrap). Contrastes entre duas celulas sem nenhum positivo nao sao estimaveis e ficam de fora:")
        import re as _re
        for k, v in res["derived"].items():
            if k.startswith("logOR") or k == "late":
                m = _re.match(r"logOR\[(<\w+>) vs (<\w+>)\|(\w+)\]", k)
                if m and cells[f"{m.group(1)}|{m.group(3)}"]["k"] == 0 and cells[f"{m.group(2)}|{m.group(3)}"]["k"] == 0:
                    v["not_estimable"] = True
                    continue
                print(f"      {k:<44} OR={np.exp(v['est']):8.2f}  [{np.exp(v['lo']):.2f}, {np.exp(v['hi']):.2f}]")
        # testes exatos dos contrastes centrais
        ex = {}
        def fe(a, b, nm):
            x, y = cells[a], cells[b]
            odds, pv = stats.fisher_exact([[x["k"], x["n"] - x["k"]], [y["k"], y["n"] - y["k"]]])
            ex[nm] = {"a": f"{x['k']}/{x['n']}", "b": f"{y['k']}/{y['n']}", "odds": float(odds), "p": float(pv)}
            print(f"      Fisher {nm:<40} {x['k']}/{x['n']} x {y['k']}/{y['n']}  OR={odds:.2f} p={pv:.4f}")
        for c in ("symbolic", "making", "conception"):
            fe(f"{AI}|{c}", f"{GEN}|{c}", f"IA x GEN, {c}")
            fe(f"{AI}|{c}", f"{TOOLP}|{c}", f"IA x TOOL-linha, {c}")
        fe(f"{AI}|symbolic", f"{AI}|making", "IA: simbolica x fazer generico")
        fe(f"{AI}|symbolic", f"{AI}|conception", "IA: simbolica x concepcao")
        fe(f"{AI}|conception", f"{AI}|making", "IA: concepcao x fazer generico")
        fe(f"{GEN}|symbolic", f"{GEN}|making", "GEN: simbolica x fazer generico")
        # exploratorio (nao registrado): a taxa por subperiodo, que o efeito principal 'late' esconde
        sub = {}
        for per, lt in (("EARLY", 0), ("LATE", 1)):
            for c in CLASSES:
                rr = [r for r in rows if r["inst"] == AI and r["cls"] == c and r["late"] == lt]
                sub[f"{per}|{c}"] = rate(sum(r["y"] for r in rr), len(rr))
        print("      exploratorio, IA por subperiodo: " + "; ".join(f"{k} {v['k']}/{v['n']}" for k, v in sub.items()))
        x, y = sub["EARLY|symbolic"], sub["LATE|symbolic"]
        if x["n"] and y["n"]:
            odds, pv = stats.fisher_exact([[y["k"], y["n"] - y["k"]], [x["k"], x["n"] - x["k"]]])
            ex["IA simbolica, LATE x EARLY"] = {"a": f"{y['k']}/{y['n']}", "b": f"{x['k']}/{x['n']}", "odds": float(odds), "p": float(pv)}
            print(f"      Fisher IA simbolica LATE x EARLY: {y['k']}/{y['n']} x {x['k']}/{x['n']} OR={odds:.2f} p={pv:.4f}")
        res["exact"], res["ai_by_subperiod"] = ex, sub
        # mesma tabela sob a regra estrita (PR-11), so para a IA (familia r)
        strict = {}
        for c in CLASSES:
            rr = [a for a in A[label] if a["fam"] == "r" and a["cls"] == c and D[label][a["doc"]]["date"] >= SHOCK and D[label][a["doc"]]["m_ai"]]
            k_s = sum(1 for a in rr if (a.get("agent_s") if a["comp"] else a["agent"]) == AI)
            strict[c] = rate(k_s, len(rr))
        res["ai_strict_rule"] = strict
        print("      IA sob a regra estrita (PR-11): " + "; ".join(f"{c} {v['k']}/{v['n']}" for c, v in strict.items()))

    # ------------------------------------------------------------------ PR-8: escada e razao por nomeacao
    print("\n" + "=" * 100, "\nPR-8  ESCADA COM TRES DENOMINADORES E RAZAO 'AGENTE POR NOMEACAO' (familia r, regra original; pos-choque)")
    R["pr8"] = {}
    for label in ("hn", "reddit"):
        docs, acts = D[label], A[label]
        per_doc = defaultdict(Counter)
        for a in acts:
            if a["fam"] == "r" and a["comp"]:
                per_doc[a["doc"]][a["agent"]] += 1
                per_doc[a["doc"]]["n"] += 1
        years = sorted({dd["date"][:4] for dd in docs.values() if dd["date"] >= SHOCK}) + ["all"]
        for y in years:
            sel = [dd for dd in docs.values() if dd["date"] >= SHOCK and (y == "all" or dd["date"][:4] == y)]
            out = {}
            for name, cond in (("building_self", lambda dd: per_doc[dd["id"]][SELF] >= 1),
                               ("any_act", lambda dd: per_doc[dd["id"]]["n"] >= 1),
                               ("all_docs", lambda dd: True)):
                s = [dd for dd in sel if cond(dd)]
                out[name] = {"n": len(s),
                             "ai_named": rate(sum(dd["m_ai"] for dd in s), len(s)),
                             "tool_named": rate(sum(dd["m_tool"] for dd in s), len(s)),
                             "ai_agent": rate(sum(per_doc[dd["id"]][AI] > 0 for dd in s), len(s)),
                             "tool_agent": rate(sum(per_doc[dd["id"]][TOOL] > 0 for dd in s), len(s)),
                             "ai_agent_per_named": rate(sum(per_doc[dd["id"]][AI] > 0 for dd in s if dd["m_ai"]),
                                                        sum(dd["m_ai"] for dd in s)),
                             "tool_agent_per_named": rate(sum(per_doc[dd["id"]][TOOL] > 0 for dd in s if dd["m_tool"]),
                                                          sum(dd["m_tool"] for dd in s))}
                a_, t_ = out[name]["ai_agent_per_named"], out[name]["tool_agent_per_named"]
                if a_["n"] and t_["n"]:
                    odds, p = stats.fisher_exact([[a_["k"], a_["n"] - a_["k"]], [t_["k"], t_["n"] - t_["k"]]])
                    out[name]["fisher_ai_vs_tool"] = {"odds": float(odds), "p": float(p)}
            R["pr8"][f"{label}_{y}"] = out
        for name in ("building_self", "any_act", "all_docs"):
            o = R["pr8"][f"{label}_all"][name]
            f = o.get("fisher_ai_vs_tool", {})
            print(f"  {label} {name:<14} n={o['n']:<5} IA nomeada {fmt(o['ai_named'])} | IA agente {fmt(o['ai_agent'])} | ferr. nomeada {fmt(o['tool_named'])} | ferr. agente {fmt(o['tool_agent'])}")
            print(f"       agente por nomeacao: IA {fmt(o['ai_agent_per_named'])} | ferramenta {fmt(o['tool_agent_per_named'])} | Fisher OR={f.get('odds', float('nan')):.2f} p={f.get('p', float('nan')):.4f}")
        print(f"  {label} por ano (posts de construcao, agente por nomeacao): " + "; ".join(
            f"{y}: IA {R['pr8'][f'{label}_{y}']['building_self']['ai_agent_per_named']['k']}/{R['pr8'][f'{label}_{y}']['building_self']['ai_agent_per_named']['n']}"
            f" ferr {R['pr8'][f'{label}_{y}']['building_self']['tool_agent_per_named']['k']}/{R['pr8'][f'{label}_{y}']['building_self']['tool_agent_per_named']['n']}"
            for y in years))

    # ------------------------------------------------------------------ PR-2: delegado humano
    print("\n" + "=" * 100, "\nPR-2  DELEGADO HUMANO (exploratorio; familia g, polos AI, GEN, TOOL', HIRED)")
    R["pr2"] = {}
    for label in ("hn", "reddit"):
        docs, acts = D[label], A[label]
        for per, cond in (("PRE", lambda dt: "2019-01-01" <= dt < SHOCK), ("POS", lambda dt: dt >= SHOCK)):
            sub = [a for a in acts if a["fam"] == "g" and a["comp"] and cond(docs[a["doc"]]["date"])]
            dsel = [dd for dd in docs.values() if cond(dd["date"])]
            m = {k: sum(dd.get(k, 0) for dd in dsel) for k in ("m_ai", "m_gen", "m_toolp", "m_hired")}
            out = {"docs": len(dsel), "mentions": m}
            for spec in ("agent_h", "agent_hv"):
                c = Counter(a[spec] for a in sub)
                docs_ag = {pole: len({a["doc"] for a in sub if a[spec] == pole}) for pole in (AI, GEN, TOOLP, HIRED)}
                out[spec] = {"acts": {k: c.get(k, 0) for k in (AI, GEN, TOOLP, HIRED)},
                             "by_verb_hired": dict(Counter(a["verb"] for a in sub if a[spec] == HIRED)),
                             "agent_per_named": {pole: rate(docs_ag[pole], m[mk2]) for pole, mk2 in
                                                 ((AI, "m_ai"), (GEN, "m_gen"), (TOOLP, "m_toolp"), (HIRED, "m_hired"))}}
            R["pr2"][f"{label}_{per}"] = out
            print(f"  {label} {per}: docs={len(dsel)} nomeiam IA={m['m_ai']} GEN={m['m_gen']} TOOL'={m['m_toolp']} HIRED={m['m_hired']}")
            for spec in ("agent_h", "agent_hv"):
                o = out[spec]
                print(f"    {spec}: atos {o['acts']}  verbos HIRED {o['by_verb_hired']}")
                print("      documentos com ato do polo / documentos que o nomeiam: " + " | ".join(f"{k} {fmt(v)}" for k, v in o["agent_per_named"].items()))

    # ------------------------------------------------------------------ PR-1 (contagens de atos; as redes estao em r2_network_*.json)
    print("\n" + "=" * 100, "\nPR-1  ATOS ROTEADOS AO POLO GEN, POR VERBO E SUBGRUPO (familia g)")
    R["pr1_acts"] = {}
    for label in ("hn", "reddit"):
        docs, acts = D[label], A[label]
        for per, cond in (("PRE", lambda dt: "2019-01-01" <= dt < SHOCK), ("POS", lambda dt: dt >= SHOCK)):
            sub = [a for a in acts if a["fam"] == "g" and a["comp"] and cond(docs[a["doc"]]["date"])]
            o = {}
            for rule, key in (("original", "agent"), ("wide", "agent_w")):
                o[rule] = {pole: dict(Counter(a["verb"] for a in sub if a[key] == pole)) for pole in (AI, GEN, TOOLP)}
            o["gen_examples"] = [a["sent"][:200] for a in sub if a["agent_w"] == GEN][:12]
            o["gen_tokens"] = dict(Counter(a["itok"] for a in sub if a["agent"] == GEN))
            R["pr1_acts"][f"{label}_{per}"] = o
            print(f"  {label} {per}: original GEN={o['original'][GEN]} TOOL'={o['original'][TOOLP]} | ampla GEN={o['wide'][GEN]} TOOL'={o['wide'][TOOLP]}  tokens GEN={o['gen_tokens']}")
            for s in o["gen_examples"][:8]:
                print("      -", s)

    # ------------------------------------------------------------------ PR-5: contagens na variante sens
    print("\n" + "=" * 100, "\nPR-5  ATOS POR AGENTE SEM TEXTO CITADO, REPOSTS E AUTORES AUTOMATICOS OU NAO IDENTIFICAVEIS")
    R["pr5"] = {}
    for label in ("hn", "reddit"):
        flags = json.load((DATA / f"r2_flags_{label}.json").open())
        docs_s, acts_s = load(label, "_sens")
        docs, acts = D[label], A[label]
        for per, cond in (("PRE", lambda dt: "2019-01-01" <= dt < SHOCK), ("POS", lambda dt: dt >= SHOCK),
                          ("LATE", lambda dt: dt >= "2025-01-01")):
            base = Counter(a["agent"] for a in acts if a["fam"] == "r" and a["comp"] and cond(docs[a["doc"]]["date"]))
            keep = lambda i: not flags.get(i, {}).get("dup") and not flags.get(i, {}).get("botlike")
            sens = Counter(a["agent"] for a in acts_s if a["fam"] == "r" and a["comp"]
                           and cond(docs_s[a["doc"]]["date"]) and keep(a["doc"]))
            quote_only = Counter(a["agent"] for a in acts_s if a["fam"] == "r" and a["comp"] and cond(docs_s[a["doc"]]["date"]))
            nd = sum(1 for dd in docs.values() if cond(dd["date"]))
            R["pr5"][f"{label}_{per}"] = {"docs": nd, "base": dict(base), "quotes_removed": dict(quote_only), "all_filters": dict(sens),
                                          "dup": sum(1 for dd in docs.values() if cond(dd["date"]) and flags[dd["id"]]["dup"]),
                                          "botlike": sum(1 for dd in docs.values() if cond(dd["date"]) and flags[dd["id"]]["botlike"])}
            print(f"  {label} {per}: docs={nd} reposts={R['pr5'][f'{label}_{per}']['dup']} autores autom./n.id.={R['pr5'][f'{label}_{per}']['botlike']}")
            print(f"     base {dict(base)}\n     sem citacoes {dict(quote_only)}\n     os tres filtros {dict(sens)}")

    # ------------------------------------------------------------------ PR-6: marcas de LLM
    print("\n" + "=" * 100, "\nPR-6  MARCAS DE LLM (limiar = percentil 99 do pre-choque em cada componente)")
    R["pr6"] = {}
    for label in ("hn", "reddit"):
        flags = json.load((DATA / f"r2_flags_{label}.json").open())
        docs, acts = D[label], A[label]
        ai_docs = {a["doc"] for a in acts if a["fam"] == "r" and a["comp"] and a["agent"] == AI}
        self_docs = {a["doc"] for a in acts if a["fam"] == "r" and a["comp"] and a["agent"] == SELF}
        by_year = {}
        for y in sorted({dd["date"][:4] for dd in docs.values() if dd["date"] >= "2019-01-01"}):
            s = [dd for dd in docs.values() if dd["date"][:4] == y]
            by_year[y] = rate(sum(flags[dd["id"]]["llm"] for dd in s), len(s))
        out = {"by_year": by_year}
        for per, cond in (("POS", lambda dt: dt >= SHOCK), ("LATE", lambda dt: dt >= "2025-01-01")):
            s = [dd for dd in docs.values() if cond(dd["date"])]
            fl = [dd for dd in s if flags[dd["id"]]["llm"]]
            nf = [dd for dd in s if not flags[dd["id"]]["llm"]]
            o = {}
            for nm, grp in (("flagged", fl), ("unflagged", nf)):
                g_ai = [dd for dd in grp if dd["m_ai"]]
                o[nm] = {"docs": len(grp), "ai_named": rate(len(g_ai), len(grp)),
                         "ai_agent_per_named": rate(sum(dd["id"] in ai_docs for dd in g_ai), len(g_ai)),
                         "ai_acts": sum(1 for a in acts if a["fam"] == "r" and a["comp"] and a["agent"] == AI
                                        and a["doc"] in {dd["id"] for dd in grp}),
                         "building": sum(dd["id"] in self_docs for dd in grp)}
            a_, b_ = o["flagged"]["ai_agent_per_named"], o["unflagged"]["ai_agent_per_named"]
            if a_["n"] and b_["n"]:
                odds, p = stats.fisher_exact([[a_["k"], a_["n"] - a_["k"]], [b_["k"], b_["n"] - b_["k"]]])
                o["fisher"] = {"odds": float(odds), "p": float(p)}
            out[per] = o
        R["pr6"][label] = out
        print(f"  {label}: fracao marcada por ano: " + "; ".join(f"{y} {v['pct']:.1f}% ({v['k']}/{v['n']})" for y, v in by_year.items()))
        for per in ("POS", "LATE"):
            o = out[per]
            print(f"    {per}: marcados docs={o['flagged']['docs']} IA nomeada {fmt(o['flagged']['ai_named'])} agente/nomeacao {fmt(o['flagged']['ai_agent_per_named'])} atos IA={o['flagged']['ai_acts']}")
            print(f"    {per}: nao marc. docs={o['unflagged']['docs']} IA nomeada {fmt(o['unflagged']['ai_named'])} agente/nomeacao {fmt(o['unflagged']['ai_agent_per_named'])} atos IA={o['unflagged']['ai_acts']}  Fisher {o.get('fisher')}")

    # ------------------------------------------------------------------ PR-7: nomeacao por contexto (HN)
    print("\n" + "=" * 100, "\nPR-7  NOMEACAO DE IA POR CONTEXTO, posts de construcao do HN pos-choque")
    docs, acts = D["hn"], A["hn"]
    self_docs = {a["doc"] for a in acts if a["fam"] == "r" and a["comp"] and a["agent"] == SELF}
    titles = {}
    tpath = DATA / "r2_story_titles_hn.json"
    if tpath.exists():
        titles = json.load(tpath.open())
    for dd in docs.values():
        if dd["type"] == "story":
            titles.setdefault(dd["id"], dd["title"])
    import re
    ai_rx = re.compile(r"(?<![a-z0-9])(" + "|".join(re.escape(t) for t in sorted(UNAMBIG_AI, key=len, reverse=True)) + r")(?![a-z0-9])", re.I)
    ctx = defaultdict(list)
    unknown = 0
    for dd in docs.values():
        if dd["date"] < SHOCK or dd["id"] not in self_docs:
            continue
        if dd["type"] == "story":
            c = "launch" if re.match(r"\s*(show|launch) hn\b", dd["title"], re.I) else "other_story"
        else:
            t = titles.get(dd["story_id"])
            if t is None:
                unknown += 1
                c = "comment_unknown_thread"
            else:
                c = "comment_ai_thread" if ai_rx.search(t) else "comment_other_thread"
        ctx[c].append(dd)
    R["pr7"] = {"unknown_thread_titles": unknown}
    for c, s in sorted(ctx.items()):
        R["pr7"][c] = {"n": len(s), "ai_named": rate(sum(dd["m_ai"] for dd in s), len(s))}
        print(f"  {c:<24} n={len(s):<5} IA nomeada {fmt(R['pr7'][c]['ai_named'])}")
    def cmp(a, b):
        x, y = R["pr7"].get(a), R["pr7"].get(b)
        if x and y:
            odds, p = stats.fisher_exact([[x["ai_named"]["k"], x["n"] - x["ai_named"]["k"]], [y["ai_named"]["k"], y["n"] - y["ai_named"]["k"]]])
            R["pr7"][f"fisher_{a}_vs_{b}"] = {"odds": float(odds), "p": float(p)}
            print(f"  Fisher {a} x {b}: OR={odds:.2f} p={p:.4f}")
    cmp("launch", "comment_ai_thread")
    cmp("launch", "comment_other_thread")
    print(f"  comentarios sem titulo do topico: {unknown}")

    (DATA / "r2_acts_results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False))
    print("\njson salvo: data/r2_acts_results.json")


if __name__ == "__main__":
    main()
