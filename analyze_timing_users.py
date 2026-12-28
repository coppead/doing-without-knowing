#!/usr/bin/env python3
"""
analyze_timing_users.py — respostas ao R1 (Q2, Q3) e ao R3 (3.5, 7.3):

  (A4)  SERIE TRIMESTRAL + REGRESSAO SEGMENTADA (ITS) da delegacao a IA no discurso, com
        checagem de tendencia previa, datas alternativas de intervencao (Copilot preview,
        Copilot GA, ChatGPT, GPT-4, agentes 2024) e PLACEBO (delegacao a ferramenta nao-IA).
        Erros-padrao agrupados por autor (cluster).
  (A5)  UNIDADE DE ANALISE E USUARIOS: autores unicos, repeticao por autor, concentracao dos
        atos de IA por autor, autores presentes nos dois periodos.
  (A11) COMPOSICAO DA PLATAFORMA: bifurcacao (3 polos) recalculada so com autores presentes
        nos DOIS periodos (janelas equalizadas), contra o confound de coorte.

Regras identicas ao pipeline do manuscrito (analyze_clean, regra de delegacao original com
with/by/via), via analyze_control_tool (que acrescenta o polo ferramenta para o placebo).

Uso: python3 -u analyze_timing_users.py hn|reddit
Saida: stdout + data/timing_users_<label>.json + data/timing_docs_<label>.jsonl
"""
import json
import sys
import warnings
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import networkx as nx
import spacy
import statsmodels.api as sm
import statsmodels.formula.api as smf

from analyze_network import SHOCK, SEED, COMPETENCE, SELF_NODE, AI_NODE, clean, build_graph, prune
from analyze_clean import passes_term_filter
import analyze_control_tool as ct

HERE = Path(__file__).parent
START = "2019-01-01"           # inicio da janela principal do ITS
BREAKS = [("copilot_preview", "2021-06-29"), ("copilot_ga", "2022-06-21"),
          ("chatgpt", "2022-11-30"), ("gpt4", "2023-03-14"), ("agents_2024", "2024-01-01")]
FOCUS = ["build", "learn", "prototype", "architect", "code", "write", "craft", "deploy", "ship", "create"]
K = 20


def d(s):
    return date(int(s[:4]), int(s[5:7]), int(s[8:10]))


def quarter(dt):
    return f"{dt.year}Q{(dt.month - 1) // 3 + 1}"


def load(label):
    """Documentos que passam o filtro, com o texto (posts presentes) ou com a extracao sem texto gravada por
    analyze_control_tool.py --write-features (pacote publico, Reddit). Ver ct.corpus_rows."""
    return ct.corpus_rows(label)


def its(df, y, break_date, label):
    """GLM binomial y ~ t + post + tpost, t em meses desde a quebra; SE cluster por autor."""
    b = pd.Timestamp(break_date)
    dd = df.copy()
    dd["t"] = (dd["date"] - b).dt.days / 30.44
    dd["post"] = (dd["date"] >= b).astype(int)
    dd["tpost"] = dd["t"].clip(lower=0)
    pre_pos = int(dd.loc[dd.post == 0, y].sum())
    post_pos = int(dd.loc[dd.post == 1, y].sum())
    res = {"break": break_date, "n": int(len(dd)), "pre_n": int((dd.post == 0).sum()),
           "post_n": int((dd.post == 1).sum()), "pre_pos": pre_pos, "post_pos": post_pos}
    if pre_pos == 0 or post_pos == 0:
        res["separation"] = True
        return res
    try:
        m = smf.glm(f"{y} ~ t + post + tpost", data=dd, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": dd["author_code"].values})
        for k in ("t", "post", "tpost"):
            res[k] = {"coef": float(m.params[k]), "se": float(m.bse[k]), "p": float(m.pvalues[k]),
                      "OR": float(np.exp(m.params[k]))}
        res["aic"] = float(m.aic)
        res["deviance"] = float(m.deviance)
        res["separation"] = bool(abs(m.params["post"]) > 15)
    except Exception as e:
        res["error"] = str(e)[:200]
    return res


def pretrend(df, y, break_date):
    """Inclinacao no periodo PRE apenas (y ~ t), OR por ano, SE cluster por autor."""
    b = pd.Timestamp(break_date)
    dd = df[df["date"] < b].copy()
    dd["t_years"] = (dd["date"] - b).dt.days / 365.25
    pos = int(dd[y].sum())
    res = {"n": int(len(dd)), "pos": pos}
    if pos == 0:
        res["flat_zero"] = True
        return res
    try:
        m = smf.glm(f"{y} ~ t_years", data=dd, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": dd["author_code"].values})
        res.update({"coef_per_year": float(m.params["t_years"]), "p": float(m.pvalues["t_years"]),
                    "OR_per_year": float(np.exp(m.params["t_years"]))})
    except Exception as e:
        res["error"] = str(e)[:200]
    return res


def nw_ols(qdf, y, break_q):
    """Robustez agregada: OLS nas proporcoes trimestrais, HAC Newey-West (2 lags)."""
    dd = qdf.copy()
    dd["t"] = np.arange(len(dd)) - list(dd["q"]).index(break_q)
    dd["post"] = (dd["t"] >= 0).astype(int)
    dd["tpost"] = dd["t"].clip(lower=0)
    try:
        m = smf.ols(f"{y} ~ t + post + tpost", data=dd).fit(cov_type="HAC", cov_kwds={"maxlags": 2})
        return {k: {"coef": float(m.params[k]), "p": float(m.pvalues[k])} for k in ("t", "post", "tpost")}
    except Exception as e:
        return {"error": str(e)[:200]}


def consensus(U, anchors, targets):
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
    return {t: {a: (co[t][a] / present[t] if present[t] else None) for a in anchors} for t in targets}, present


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "hn"
    rows = load(label)
    print(f"corpus={label}  docs filtrados (todos os anos)={len(rows)}", flush=True)
    nlp = spacy.load("en_core_web_sm", disable=["ner"])

    # ---------------- parse unico ----------------
    recs, edges_by_id = [], {}
    first_ai = []
    for i, (r, (edges, acts, m_ai, m_tool)) in enumerate(zip(rows, ct.extract(rows, nlp)), 1):
        oid, ds, author = r["id"], r["date"], r["author"]
        agg = ct.aggregate_edges(edges)
        edges_by_id[oid] = agg
        ai = sum(1 for a in acts if a[1] == "ai")
        tool = sum(1 for a in acts if a[1] == "tool")
        rec = {"id": oid, "date": ds, "quarter": quarter(d(ds)), "author": author,
               "n_acts": len(acts), "ai_acts": ai, "ai_deleg": sum(1 for a in acts if a[1] == "ai" and a[2]),
               "tool_acts": tool, "self_acts": sum(1 for a in acts if a[1] == "self"),
               "mentions_ai": int(m_ai), "mentions_tool": int(m_tool),
               "ai_verbs": [a[0] for a in acts if a[1] == "ai"]}
        recs.append(rec)
        if ai and len(first_ai) < 8:
            first_ai.append((ds, [a[4] for a in acts if a[1] == "ai"][0][:120]))
        if i % 1000 == 0:
            print(f"  {i}/{len(rows)}", flush=True)
    with (HERE / "data" / f"timing_docs_{label}.jsonl").open("w") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    df = pd.DataFrame(recs)
    df["date"] = pd.to_datetime(df["date"])
    df["ai_doc"] = (df.ai_acts > 0).astype(int)
    df["tool_doc"] = (df.tool_acts > 0).astype(int)
    df["author_code"] = pd.factorize(df["author"])[0]
    R = {"label": label, "n_docs_all": int(len(df))}

    # ---------------- (A4) serie trimestral ----------------
    main_df = df[df["date"] >= START].copy()
    q = main_df.groupby("quarter").agg(n=("id", "size"), mentions_ai=("mentions_ai", "mean"),
                                       ai_doc=("ai_doc", "mean"), tool_doc=("tool_doc", "mean"),
                                       acts=("n_acts", "sum"), ai_acts=("ai_acts", "sum"),
                                       tool_acts=("tool_acts", "sum"), self_acts=("self_acts", "sum")).reset_index()
    q = q.rename(columns={"quarter": "q"}).sort_values("q")
    q["ai_act_share"] = q.ai_acts / q.acts.clip(lower=1)
    q["tool_act_share"] = q.tool_acts / q.acts.clip(lower=1)
    print(f"\n(A4) SERIE TRIMESTRAL desde {START} — {label}")
    print(f"  {'trim':<7} {'docs':>5} {'%menc.IA':>9} {'%docs ato IA':>12} {'atos':>6} {'atos IA':>8} {'%atos IA':>9} {'atos ferr.':>10} {'%docs ato ferr.':>15}")
    for _, r in q.iterrows():
        print(f"  {r.q:<7} {int(r.n):>5} {r.mentions_ai*100:>8.1f}% {r.ai_doc*100:>11.2f}% {int(r.acts):>6} {int(r.ai_acts):>8} "
              f"{r.ai_act_share*100:>8.2f}% {int(r.tool_acts):>10} {r.tool_doc*100:>14.2f}%")
    R["quarterly"] = q.to_dict(orient="records")
    print("\n  primeiros atos atribuidos a IA (data, sentenca):")
    for ds, s in first_ai:
        print(f"    {ds}  {s}")
    R["first_ai_acts"] = first_ai

    # ---------------- (A4) ITS doc-level, cluster por autor ----------------
    print(f"\n(A4) REGRESSAO SEGMENTADA (GLM binomial, SE cluster por autor), quebra=ChatGPT {SHOCK}")
    R["its"] = {}
    for y, desc in (("mentions_ai", "doc menciona IA (adocao do topico)"),
                    ("ai_doc", "doc atribui >=1 ato de competencia a IA (delegacao)"),
                    ("tool_doc", "PLACEBO: doc atribui ato a ferramenta nao-IA")):
        res = its(main_df, y, SHOCK, label)
        pt = pretrend(main_df, y, SHOCK)
        R["its"][y] = {"model": res, "pretrend": pt}
        print(f"\n  y = {y}: {desc}")
        print(f"    positivos PRE={res['pre_pos']}/{res['pre_n']}  POS={res['post_pos']}/{res['post_n']}")
        if res.get("separation"):
            print("    -> SEPARACAO: sem positivos num dos lados (ou coef. divergente); o teste de nivel e degenerado."
                  " A tendencia previa e um zero estrutural." if res["pre_pos"] == 0 else "    -> separacao/divergencia")
        elif "post" in res:
            for k, nm in (("t", "tendencia previa (por mes)"), ("post", "mudanca de NIVEL na quebra"), ("tpost", "mudanca de INCLINACAO")):
                r = res[k]
                print(f"    {nm:<32} coef={r['coef']:+.4f}  OR={r['OR']:.3f}  p={r['p']:.4f}")
        if "OR_per_year" in pt:
            print(f"    tendencia previa (so PRE, por ano): OR={pt['OR_per_year']:.3f}  p={pt['p']:.4f}  (pos={pt['pos']}/{pt['n']})")
        elif pt.get("flat_zero"):
            print(f"    tendencia previa (so PRE): zero estrutural ({pt['pos']}/{pt['n']})")

    # ---------------- (A4) datas alternativas ----------------
    print(f"\n(A4) DATAS ALTERNATIVAS DE INTERVENCAO (ITS em mentions_ai; AIC menor = quebra mais plausivel)")
    R["breaks"] = {}
    print(f"  {'quebra':<16} {'data':<11} {'AIC':>10} {'OR nivel':>9} {'p':>7} | atos IA 6m antes / 6m depois")
    for name, bd in BREAKS:
        res = its(main_df, "mentions_ai", bd, label)
        b = pd.Timestamp(bd)
        w0 = main_df[(main_df.date >= b - pd.Timedelta(days=183)) & (main_df.date < b)]
        w1 = main_df[(main_df.date >= b) & (main_df.date < b + pd.Timedelta(days=183))]
        acts_before, acts_after = int(w0.ai_acts.sum()), int(w1.ai_acts.sum())
        R["breaks"][name] = {"its_mentions": res, "ai_acts_6m_before": acts_before, "ai_acts_6m_after": acts_after,
                             "docs_6m_before": int(len(w0)), "docs_6m_after": int(len(w1))}
        aic = f"{res['aic']:.1f}" if "aic" in res else "—"
        orp = f"{res['post']['OR']:.3f}" if "post" in res else "—"
        pp = f"{res['post']['p']:.4f}" if "post" in res else "—"
        print(f"  {name:<16} {bd:<11} {aic:>10} {orp:>9} {pp:>7} | {acts_before} / {acts_after}   (docs {len(w0)} / {len(w1)})")

    # ---------------- (A4) robustez agregada NW ----------------
    print("\n(A4) ROBUSTEZ AGREGADA: OLS nas proporcoes trimestrais, HAC Newey-West, quebra 2022Q4")
    R["nw"] = {}
    for y in ("mentions_ai", "ai_act_share", "tool_act_share"):
        r = nw_ols(q, y, "2022Q4")
        R["nw"][y] = r
        if "post" in r:
            print(f"  {y:<15} nivel: coef={r['post']['coef']:+.4f} p={r['post']['p']:.4f} | inclinacao: coef={r['tpost']['coef']:+.5f} p={r['tpost']['p']:.4f} | tend. previa p={r['t']['p']:.4f}")

    # ---------------- (A5) usuarios ----------------
    cutoff = d(SHOCK)
    post_end = max(d(r["date"]) for r in recs if d(r["date"]) >= cutoff)
    L = (post_end - cutoff).days
    pre_start = date.fromordinal(cutoff.toordinal() - L)
    win = df[(df.date >= pd.Timestamp(pre_start)) & (df.date <= pd.Timestamp(post_end))].copy()
    win["period"] = np.where(win.date >= pd.Timestamp(cutoff), "POS", "PRE")
    print(f"\n(A5) USUARIOS — janelas equalizadas PRE=[{pre_start},{cutoff}) POS=[{cutoff},{post_end}]")
    R["users"] = {}
    authors_by_period = {}
    for p in ("PRE", "POS"):
        w = win[win.period == p]
        per_author = w.groupby("author").size().sort_values(ascending=False)
        authors_by_period[p] = set(per_author.index)
        ai_w = w[w.ai_doc == 1]
        ai_authors = ai_w.groupby("author")["ai_acts"].sum().sort_values(ascending=False)
        tool_w = w[w.tool_doc == 1]
        top10_share = float(per_author.head(10).sum() / len(w)) if len(w) else 0
        u = {"docs": int(len(w)), "authors": int(len(per_author)), "docs_per_author_mean": float(per_author.mean()),
             "docs_per_author_median": float(per_author.median()), "docs_per_author_max": int(per_author.max()),
             "authors_with_2plus": int((per_author >= 2).sum()), "top10_authors_doc_share": top10_share,
             "ai_acts": int(w.ai_acts.sum()), "ai_docs": int(len(ai_w)), "ai_authors": int(len(ai_authors)),
             "ai_top_author_acts": int(ai_authors.iloc[0]) if len(ai_authors) else 0,
             "ai_top3_authors_share": float(ai_authors.head(3).sum() / max(w.ai_acts.sum(), 1)),
             "tool_acts": int(w.tool_acts.sum()), "tool_docs": int(len(tool_w)),
             "tool_authors": int(tool_w.author.nunique())}
        R["users"][p] = u
        print(f"  {p}: docs={u['docs']}  autores={u['authors']}  docs/autor media={u['docs_per_author_mean']:.2f} "
              f"mediana={u['docs_per_author_median']:.0f} max={u['docs_per_author_max']}  autores c/ >=2 docs={u['authors_with_2plus']}  "
              f"top-10 autores = {top10_share*100:.1f}% dos docs")
        print(f"       atos IA={u['ai_acts']} em {u['ai_docs']} docs de {u['ai_authors']} autores; autor mais frequente={u['ai_top_author_acts']} atos; "
              f"top-3 autores = {u['ai_top3_authors_share']*100:.0f}% dos atos IA | atos ferramenta={u['tool_acts']} de {u['tool_authors']} autores")
    both = authors_by_period["PRE"] & authors_by_period["POS"]
    both_docs = win[win.author.isin(both)]
    R["users"]["continuing_authors"] = int(len(both))
    R["users"]["continuing_docs"] = {p: int((both_docs.period == p).sum()) for p in ("PRE", "POS")}
    R["users"]["continuing_ai_acts_POS"] = int(both_docs[both_docs.period == "POS"].ai_acts.sum())
    print(f"  autores presentes nos DOIS periodos: {len(both)}  (docs PRE={R['users']['continuing_docs']['PRE']}, "
          f"POS={R['users']['continuing_docs']['POS']}; atos IA POS entre eles={R['users']['continuing_ai_acts_POS']})")

    # ---------------- (A11) bifurcacao so com autores continuos ----------------
    print(f"\n(A11) BIFURCACAO restrita a autores presentes nos dois periodos (3 polos, K={K})")
    R["continuing"] = {}
    anchors = [SELF_NODE, AI_NODE, ct.TOOL_NODE]
    targets = sorted(COMPETENCE)
    for p in ("PRE", "POS"):
        ids = both_docs[both_docs.period == p].id.tolist()
        G_raw = build_graph([edges_by_id[i] for i in ids])
        out_p = {}
        for min_w in (2, 1):
            G = prune(G_raw, min_w=min_w)
            U = G.to_undirected()
            for _, _, dd in U.edges(data=True):
                dd.setdefault("weight", 1)
            fr, present = consensus(U, anchors, targets) if U.number_of_edges() else ({}, {})
            strength = {a: (sum(dd["weight"] for _, _, dd in U.edges(a, data=True)) if a in U else 0) for a in anchors}
            out_p[f"min_w{min_w}"] = {"V": U.number_of_nodes(), "E": U.number_of_edges(), "strength": strength,
                                      "frac": {t: fr.get(t) for t in FOCUS}, "present": {t: present.get(t) for t in FOCUS}}
            print(f"  {p} (min_w={min_w}): docs={len(ids)} |V|={U.number_of_nodes()} |E|={U.number_of_edges()}  forca self/IA/ferr.="
                  f"{strength[SELF_NODE]}/{strength[AI_NODE]}/{strength[ct.TOOL_NODE]}")
            print(f"    {'verbo':<11} {'%SELF':>6} {'%AI':>6} {'%TOOL':>6}")
            for t in FOCUS:
                f = fr.get(t)
                if not f or present.get(t, 0) == 0:
                    print(f"    {t:<11} {'ausente':>20}")
                    continue
                print(f"    {t:<11} {f[SELF_NODE]*100:>5.0f}% {f[AI_NODE]*100:>5.0f}% {f[ct.TOOL_NODE]*100:>5.0f}%")
        R["continuing"][p] = out_p

    out = HERE / "data" / f"timing_users_{label}.json"
    out.write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str))
    print(f"\njson salvo: {out}")


if __name__ == "__main__":
    main()
