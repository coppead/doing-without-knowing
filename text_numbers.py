#!/usr/bin/env python3
"""
text_numbers.py: numbers quoted in the manuscript and in the Supplementary Material that no
other script of the package writes to a result file.

Each block recomputes one group of numbers from the data files of the package and compares
every one of them with the value printed in the article, which is kept here as a constant
beside the calculation. The comment before each comparison gives the section and the
sentence. Nothing here reads the text of the Reddit posts.

Usage, from the package root (run_all.py runs it as its last step):
    python3 text_numbers.py
Output: a table on stdout (where in the article | what is counted | value in the text |
computed value | ok or DIFFERS) and data/text_numbers.json, which also carries the act columns
of Figure 2 (acts by verb, panel and effective agent). Rows marked "info" are counts behind a
statement that carries no number in the text. The exit status is 1 if any computed value
differs from the text, or if a file shipped with the package is not found.

One block needs two files that are not shipped, data/r2_acts_hn_sens.jsonl and
data/r2_docs_hn_sens.jsonl, written by `python3 analyze_r2_parse.py hn --variant=sens`.
Without them that block is reported as skipped, the others run, and the exit status is not
affected.
"""
import ast
import csv
import html
import json
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from openpyxl import load_workbook
from scipy.stats import fisher_exact

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SHOCK = "2022-11-30"                    # the release that separates the two windows
NEXT_BREAK = "2023-03-14"               # the alternative break date that S3.5 compares with it
SELF, AI, TOOL, GEN, TOOLP = "<SELF>", "<AI>", "<TOOL>", "<GEN>", "<TOOLP>"
READER_1 = "coding_R2_validacao_parser_reduzida_cod1.xlsx"      # first reader of S9.1
READER_2 = "coding_R2_segunda_pessoa_cod2.xlsx"                 # second reader, and second coder of S6.4
CODER_1 = ("coding_revisao_SSHO.xlsx", "A6_credito")            # first coder of S6.2
CODER_2 = (READER_2, "B2_credito")
SENS = "python3 analyze_r2_parse.py hn --variant=sens"
OPTIONAL = {"r2_acts_hn_sens.jsonl": SENS, "r2_docs_hn_sens.jsonl": SENS}     # not shipped: how to make them
ROWS = []
EXTRA = {}                              # tables saved in the JSON and not shown on stdout


# ----------------------------------------------------------------------------- loading
@lru_cache(maxsize=None)
def jload(name):
    with (DATA / name).open(encoding="utf-8") as fh:
        return json.load(fh)


@lru_cache(maxsize=None)
def jlines(name):
    with (DATA / name).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


@lru_cache(maxsize=None)
def parse(label, suffix=""):
    """Documents (by id) and acts of one corpus, as written by analyze_r2_parse.py."""
    docs = {r["id"]: r for r in jlines(f"r2_docs_{label}{suffix}.jsonl")}
    return docs, jlines(f"r2_acts_{label}{suffix}.jsonl")


@lru_cache(maxsize=None)
def competence(label, suffix=""):
    """Competence acts with the poles and the delegation rule of the main analysis (family r)."""
    docs, acts = parse(label, suffix)
    return docs, [a for a in acts if a["fam"] == "r" and a["comp"]]


@lru_cache(maxsize=None)
def sheet(name, tab):
    """Rows of one sheet of a coding workbook, by row number, with the labels in lower case."""
    book = load_workbook(DATA / name, read_only=True)
    rows = list(book[tab].iter_rows(values_only=True))
    book.close()
    head = [str(h) for h in rows[0]]
    return {int(r[0]): {h: "" if v is None else str(v).strip().lower() for h, v in zip(head, r)}
            for r in rows[1:] if r[0] is not None}


@lru_cache(maxsize=None)
def key(name):
    """Sampling key of a coding sheet, by row number."""
    with (DATA / name).open(encoding="utf-8", newline="") as fh:
        return {int(r["n"]): r for r in csv.DictReader(fh)}


def source_literal(script, name):
    """A constant of another script of the package, read from its source without importing it."""
    tree = ast.parse((HERE / script).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(f"{name} not found in {script}")


# ----------------------------------------------------------------------------- comparing
def show(v, nd=None):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{2 if nd is None else nd}f}"
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, tuple):                         # (k, n) reads "k of n"
        return " of ".join(show(x, nd) for x in v)
    if isinstance(v, list):
        return ", ".join(show(x, nd) for x in v)
    return str(v)


def check(where, phrase, text, value, nd=None, detail="", note=""):
    """One row of the table. text: the value printed in the article (None when the article gives
    no number). nd: decimals printed in the article; the computed value agrees when it rounds to
    the printed one. Without nd the two must be equal."""
    if text is None:
        status = "info"
    elif nd is None:
        status = "ok" if text == value else "DIFFERS"
    else:
        status = "ok" if abs(text - value) <= 0.5 * 10 ** -nd + 1e-9 else "DIFFERS"
    computed = show(value, None if nd is None else nd + 2) + (f" ({detail})" if detail else "")
    ROWS.append({"where": where, "phrase": phrase, "text": text, "computed": value, "detail": detail,
                 "status": status, "note": note, "_text": show(text, nd), "_computed": computed})


def share(where, phrase, text, pair, nd=1, note=""):
    """A percentage printed in the article, compared with k of n."""
    check(where, phrase, text, 100 * pair[0] / pair[1], nd, detail=show(tuple(pair)), note=note)


def fisher(x, y):
    """Two-sided exact test between two cells given as (k, n)."""
    return float(fisher_exact([[x[0], x[1] - x[0]], [y[0], y[1] - y[0]]])[1])


# ----------------------------------------------------------------------------- shared counts
def machine_acts():
    """Post-release competence acts on Hacker News whose effective agent is the machine."""
    docs, acts = competence("hn")
    return docs, [a for a in acts if docs[a["doc"]]["date"] >= SHOCK and a["agent"] == AI]


def pair_cell(label, verbs, pole, mention):
    """Unit of S7.3: acts of the given verbs in post-release documents that name the instrument
    (family g). Returns (acts whose effective agent is the instrument, all such acts)."""
    docs, acts = parse(label)
    sub = [a for a in acts if a["fam"] == "g" and a["cls"] and a["verb"] in verbs
           and docs[a["doc"]]["date"] >= SHOCK and docs[a["doc"]].get(mention)]
    return sum(a["agent"] == pole for a in sub), len(sub)


def ladder(platform):
    """Building posts of Table 1 (post-release documents with at least one competence act of the
    self), and those among them that name an AI tool and carry each census label."""
    building = [r for r in jlines(f"timing_docs_{platform}.jsonl") if r["date"] >= SHOCK and r["self_acts"] >= 1]
    label = {str(r["id"]): r for r in jlines("credit_llm.jsonl") if r["platform"] == platform and r["sample"] == "S1"}
    named = [r for r in building if r["mentions_ai"]]
    used = [r for r in named if label[str(r["id"])]["ai_used_own_work"]]
    produced = [r for r in named if label[str(r["id"])]["exec_ai"]]
    return building, used, produced


def random_posts_second_coder():
    """Posts read by the second coder that were drawn at random (strata R1 and R2 of the key), with
    the counts of yes of the model, the first coder and the second coder for two labels."""
    model, first, second = key("coding_A6_key.csv"), sheet(*CODER_1), sheet(*CODER_2)
    rnd = [n for n in sorted(second) if model[n]["stratum"] in ("R1", "R2")]
    yes = lambda col: [sum(src[n][col] == "yes" for n in rnd) for src in (model, first, second)]
    return len(second), rnd, yes("ai_used_own_work"), yes("exec_ai")


def rungs_under_second_coder():
    """The two middle rungs of the ladder (Hacker News) divided by the ratio between the model's
    count and the second coder's count in the random posts both labeled."""
    building, used, produced = ladder("hn")
    _, _, use, prod = random_posts_second_coder()
    return (100 * len(used) / len(building) / (use[0] / use[2]),
            100 * len(produced) / len(building) / (prod[0] / prod[2]))


def conception_verbs():
    """Fifty uses of conception verbs read by the two readers: per verb, uses sampled and uses
    coded yes by the first reader, by the second, and by both."""
    first, second = sheet(READER_1, "V_concepcao"), sheet(READER_2, "V_concepcao")
    verb = key("coding_R2_key_concepcao.csv")
    out = defaultdict(lambda: {"n": 0, "first": 0, "second": 0, "both": 0})
    for n in first:
        a, b = first[n]["concepcao"] == "yes", second[n]["concepcao"] == "yes"
        c = out[verb[n]["verb"]]
        c["n"] += 1
        c["first"] += a
        c["second"] += b
        c["both"] += a and b
    return out


def passing(verbs, who, least=2):
    """Rule of S8.3: at least two uses sampled and more than half of them coded yes."""
    return sorted(v for v, c in verbs.items() if c["n"] >= least and c[who] > c["n"] / 2)


def table1_row(suffix=""):
    """Deterministic columns of the pooled Hacker News row of Table 1, with the definitions of
    make_table1.py, counted on the acts and documents of analyze_r2_parse.py. With the suffix
    _sens the quoted text is out, and so are reposts and automated accounts (r2_flags_hn.json)."""
    docs, acts = competence("hn", suffix)
    flags = jload("r2_flags_hn.json") if suffix else {}
    per_doc = defaultdict(Counter)
    for a in acts:
        per_doc[a["doc"]][a["agent"]] += 1
    out = Counter()
    for d in docs.values():
        f = flags.get(d["id"], {})
        if d["date"] < SHOCK or f.get("dup") or f.get("botlike") or per_doc[d["id"]][SELF] < 1:
            continue
        out["build"] += 1
        out["ai_named"] += bool(d["m_ai"])
        out["tool_named"] += bool(d["m_tool"])
        out["ai_agent"] += per_doc[d["id"]][AI] > 0
        out["tool_agent"] += per_doc[d["id"]][TOOL] > 0
    return out


def clean(text):
    """The cleaning of analyze_network.clean: entities, tags and links out, spaces collapsed."""
    if not text or text == "None":
        return ""
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# ----------------------------------------------------------------------------- manuscript
def section_4_1():
    """Section 4.1: acts by verb, agent and panel of Figure 2, and the other act counts of the text"""
    W = "Section 4.1"
    docs, acts = competence("hn")
    win = [jload(f)["window"] for f in ("control_tool_hn.json", "control_tool_hn_early.json", "control_tool_hn_late.json")]
    panel = {"a": lambda day: win[0]["pre_start"] <= day < SHOCK,
             "b": lambda day: win[1]["pos_start"] <= day <= win[1]["pos_end"],
             "c": lambda day: win[2]["pos_start"] <= day <= win[2]["pos_end"]}
    n = {k: defaultdict(Counter) for k in panel}        # panel -> verb -> effective agent, original rule
    wide = {k: defaultdict(Counter) for k in panel}     # the same under the wide delegation rule
    for a in acts:
        for k, inside in panel.items():
            if inside(docs[a["doc"]]["date"]):
                n[k][a["verb"]][a["agent"]] += 1
                wide[k][a["verb"]][a["agent_w"]] += 1
    post = [a for a in acts if docs[a["doc"]]["date"] >= SHOCK]
    _, machine = machine_acts()
    by_verb = Counter(a["verb"] for a in machine)
    EXTRA["figure_2_acts"] = {k: {v: {"self": c[SELF], "machine": c[AI], "non-AI tool": c[TOOL]}
                                  for v, c in sorted(n[k].items())} for k in panel}

    # Figure 2, note: "panel a: 2,054 documents [...] panel b: [...] 1,663 documents; panel c: [...] 1,561 documents"
    check(W, "Figure 2: documents in panels (a), (b), (c)", [2054, 1663, 1561],
          [sum(inside(d["date"]) for d in docs.values()) for inside in panel.values()])
    # Section 4.1: "It does so on four direct edges, none of them an act in which the tool is the one who makes something."
    check(W, "panel (a): acts of making with the non-AI tool as agent", 0, n["a"]["make"][TOOL])
    # Section 4.1: "the panel holds no act of prototyping by any of the three"
    check(W, "panel (c): acts of prototyping by the self, the machine or the tool", 0,
          sum(n["c"]["prototype"][p] for p in (SELF, AI, TOOL)))
    # Section 4.1: "No act of coding or writing is attributed to a non-AI tool in any panel under the original delegation rule"
    check(W, "acts of coding or writing by a non-AI tool, three panels, original rule", 0,
          sum(n[k][v][TOOL] for k in panel for v in ("code", "write")))
    # Section 4.1: "and one act of writing is so attributed under the wider rule"
    check(W, "acts of writing by a non-AI tool, three panels, wide rule", 1, sum(wide[k]["write"][TOOL] for k in panel))
    # Section 4.1: "Fifty-two of the sixty post-shock machine acts fall in 2025 and 2026"
    check(W, "machine acts of 2025 and 2026, of all post-release machine acts", (52, 60),
          (sum(docs[a["doc"]]["date"] >= "2025-01-01" for a in machine), len(machine)))
    # Section 4.1: "for writing alone it rests on fewer acts and is weaker (19 of 199 against none of 36, p = .088)"
    w_ai, w_gen = pair_cell("hn", {"write"}, AI, "m_ai"), pair_cell("hn", {"write"}, GEN, "m_gen")
    check(W, "writing alone: acts given to the machine, in documents naming it", (19, 199), w_ai)
    check(W, "writing alone: acts given to the comparator, in documents naming it", (0, 36), w_gen)
    check(W, "writing alone: exact test, machine against comparator", 0.088, fisher(w_ai, w_gen), nd=3)
    # Section 4.1: "seven of thirteen uses of deciding qualify for both, none of four of imagining"
    verbs = conception_verbs()
    check(W, "decide: uses coded yes by both readers, of those sampled", (7, 13), (verbs["decide"]["both"], verbs["decide"]["n"]))
    check(W, "imagine: uses coded yes by both readers, of those sampled", (0, 4), (verbs["imagine"]["both"], verbs["imagine"]["n"]))
    # Section 4.1: "Only deciding and validating pass that reading for both readers."
    each = lambda least: ", ".join(v for v in passing(verbs, "first", least) if v in passing(verbs, "second", least))
    check(W, "conception verbs that pass with the yes of both readers (rule of S8.3)", "decide, validate",
          ", ".join(passing(verbs, "both")))
    check(W, "conception verbs that pass under each reader taken alone (same rule)", "decide, validate", each(2),
          note=f"the rule asks for at least two sampled uses; with verbs sampled once counted as well: {each(1)}")
    for v in ("decide", "validate", "envision"):
        c = verbs[v]
        check(W, f"{v}: uses coded yes by the first reader, of those sampled", None, (c["first"], c["n"]))
        check(W, f"{v}: uses coded yes by the second reader, of those sampled", None, (c["second"], c["n"]))
    # Section 4.1: "the machine is the effective agent in sixty of 5,484 post-shock competence acts, about one in a hundred"
    check(W, "post-release competence acts with the machine as effective agent", (60, 5484), (len(machine), len(post)))
    share(W, "machine acts per hundred post-release competence acts (about one)", 1, (len(machine), len(post)), nd=0)
    # Section 4.1: "and the non-AI tool in five"
    check(W, "post-release competence acts with the non-AI tool as effective agent", 5, sum(a["agent"] == TOOL for a in post))
    # Section 4.1: "in panel (c) of Figure 2 it is the agent of 34 acts of writing and the machine of 18"
    check(W, "panel (c): acts of writing by the self", 34, n["c"]["write"][SELF])
    check(W, "panel (c): acts of writing by the machine", 18, n["c"]["write"][AI])
    # Section 4.1: "for building the same counts are 819 and 17"
    check(W, "panel (c): acts of building by the self", 819, n["c"]["build"][SELF])
    check(W, "panel (c): acts of building by the machine", 17, n["c"]["build"][AI])
    # Section 4.1: "over the whole post-shock window the machine is the agent of nineteen acts of writing, of one of coding, and of none of crafting"
    check(W, "post-release machine acts of writing, coding, crafting", [19, 1, 0], [by_verb["write"], by_verb["code"], by_verb["craft"]])
    # Section 4.1: "more often when the machine is the explicit subject (.74) than when delegation has to be inferred (.49)"
    prec = jload("r2_validation_acordo.json")["precision"]["ai"]
    inferred = (sum(prec[p]["x"] for p in ("i", "ii", "iii", "iv")), sum(prec[p]["n"] for p in ("i", "ii", "iii", "iv")))
    check(W, "precision where delegation is inferred (patterns i to iv)", 0.49, inferred[0] / inferred[1], nd=2, detail=show(inferred))


def section_4_4():
    """Section 4.4: tone of disclosure, the rungs under the second coder, and the overlap of the rungs"""
    W = "Section 4.4"
    used = [r for r in jlines("credit_llm.jsonl") if r["sample"] == "S1" and r["ai_used_own_work"]]
    hedged = lambda rows: sum(r["ai_tone"] == "hedged" for r in rows)
    # Section 4.4: "among the 377 forum posts in which the author says she used AI in her own work, seven (under two percent) hedge"
    forum = [r for r in used if r["platform"] == "hn"]
    check(W, "forum posts that hedge, of those saying the author used AI", (7, 377), (hedged(forum), len(forum)))
    # Section 4.4: "In the Reddit communities two of 89 do"
    reddit = [r for r in used if r["platform"] == "reddit"]
    check(W, "Reddit posts that hedge, of those saying the author used AI", (2, 89), (hedged(reddit), len(reddit)))
    # Section 4.4: "The first coder found no defensive disclosure among 73 such posts drawn at random"
    model, first, second = key("coding_A6_key.csv"), sheet(*CODER_1), sheet(*CODER_2)
    said = [n for n in first if model[n]["stratum"] in ("R1", "R2") and first[n]["ai_used_own_work"] == "yes"]
    check(W, "first coder: hedged, of the random posts read as disclosing", (0, 73),
          (sum(first[n]["ai_tone"] == "hedged" for n in said), len(said)))
    # Section 4.4: "the second found one among the nine of 52 random posts that this coder read as disclosing"
    _, rnd, _, _ = random_posts_second_coder()
    said = [n for n in rnd if second[n]["ai_used_own_work"] == "yes"]
    check(W, "second coder: random posts read", 52, len(rnd))
    check(W, "second coder: hedged, of the random posts read as disclosing", (1, 9),
          (sum(second[n]["ai_tone"] == "hedged" for n in said), len(said)))
    # Section 4.4: "by the second coder's standard they would stand near ten and eight percent (S6)"
    use, production = rungs_under_second_coder()
    check(W, "rung of use under the second coder, percent (near ten)", 10, use, nd=0)
    check(W, "rung of production under the second coder, percent (near eight)", 8, production, nd=0)
    # Section 4.4: "of the 152 posts labeled as saying that AI produced the artifact, the parse finds the machine as the grammatical agent of any act in twelve (S9)"
    _, _, produced = ladder("hn")
    check(W, "posts labeled as AI produced the artifact with a machine act", (12, 152),
          (sum(r["ai_acts"] > 0 for r in produced), len(produced)))


def section_6_1():
    """Section 6.1: direct and delegated agency among the machine acts"""
    _, machine = machine_acts()
    # Section 6.1: "we report direct and delegated agency separately (23 and 37 of the sixty post-shock acts)"
    check("Section 6.1", "machine acts: direct, delegated, all", [23, 37, 60],
          [sum(not a["deleg"] for a in machine), sum(bool(a["deleg"]) for a in machine), len(machine)])


def table_1():
    """Table 1: pooled Hacker News row counted with the definition used for the row of S9.5"""
    t = table1_row()
    # Table 1, row "Nov 2022 to Jun 2026": 1,046 building posts; 6.2 (28/452); 1.5 (4/274)
    check("Table 1", "pooled Hacker News row: building posts, AI agent, AI named, tool agent, tool named",
          [1046, 28, 452, 4, 274], [t["build"], t["ai_agent"], t["ai_named"], t["tool_agent"], t["tool_named"]])


# ----------------------------------------------------------------------------- supplement
def s1_1():
    """S1.1: documents longer than the 4,000 characters that the parser reads"""
    terms = source_literal("analyze_clean.py", "TERMS")
    joins = [(re.compile(p, re.I), rep) for p, rep in source_literal("analyze_control_tool.py", "BIGRAMS")]
    win = jload("control_tool_hn.json")["window"]
    n = longer = 0
    with (DATA / "hn_clean.jsonl").open(encoding="utf-8") as fh:
        for line in fh:                    # the text assembly of analyze_control_tool.load_docs
            r = json.loads(line)
            title, body = clean(r.get("title")), clean(r.get("story_text") or r.get("comment_text"))
            if not any(t in (title + " " + body).lower() for t in terms):
                continue
            text = (title + ". " + body).strip(". ").strip()
            for rx, rep in joins:
                text = rx.sub(rep, text)
            if len(text) < 5 or not win["pre_start"] <= r["created_at"][:10] <= win["post_end"]:
                continue
            n += 1
            longer += len(text) > 4000
    # S1.1: "The parser reads the first 4,000 characters of a document; 18 of the 5,278 Hacker News documents of the two
    #        windows [...] are longer" (the Reddit count, 37 of 1,890, needs the posts)
    check("S1.1", "Hacker News documents of the two windows longer than 4,000 characters", (18, 5278), (longer, n))


def collection():
    """S1.1: items of the Reddit collection, by year"""
    years = Counter(r["created_at"][:4] for r in jlines("reddit_index.jsonl"))
    last = max(r["created_at"][:10] for r in jlines("reddit_index.jsonl"))
    # S1.1: "it [...] brings in 152 items dated 2025 (the last on 18 June 2025) against 31,594 dated 2024"
    check("S1.1", "Reddit items dated 2025, and dated 2024", [152, 31594], [years["2025"], years["2024"]])
    check("S1.1", "date of the last Reddit item", "2025-06-18", last)
    check("S1.1", "Reddit items in the collection", None, sum(years.values()))
    # Section 4.2, note of Figure 5: "83 posts and comments across both in 2019 [...] and reach 31,594 in 2024"
    check("Section 4.2", "Figure 5: Reddit posts and comments in 2019, and in 2024", [83, 31594], [years["2019"], years["2024"]])


def s2_7():
    """S2.7: tool acts and documents of the Reddit window before the release"""
    W = "S2.7"
    orig, wide = jload("control_tool_reddit.json"), jload("control_tool_reddit_wideprep.json")
    acts = lambda d, period: d["periods"][period]["agent_counts"].get("tool", 0)
    # S2.7: "The pre-release window has 198 documents, one tool act under the wide rule and none under the original"
    check(W, "documents of the window before the release", 198, orig["n_docs"]["PRE"])
    check(W, "tool acts before the release: wide rule, original rule", [1, 0], [acts(wide, "PRE"), acts(orig, "PRE")])
    # S2.7: "machine acts 19 to 20 depending on the rule [...], tool acts 0 to 1"
    ai = lambda d: d["periods"]["POS"]["agent_counts"].get("ai", 0)
    check(W, "after the release: machine acts (original, wide) and tool acts (original, wide)", [19, 20, 0, 1],
          [ai(orig), ai(wide), acts(orig, "POS"), acts(wide, "POS")])


def s5_5():
    """S5.5: growth of the two Reddit communities"""
    years = jload("launch_nocraft.json")["by_platform_year"]
    first, last = years["reddit_2021"]["docs"], years["reddit_2024"]["docs"]
    # S5.5: "The rate is flat on Reddit while the communities grow 27-fold from 2021 to 2024"
    check("S5.5", "Reddit documents of 2024 over those of 2021", 27, last / first, nd=0, detail=f"{last:,} over {first:,}")


def s6_1():
    """S6.1: documents of the weakest marker coded as not about solo enterprise"""
    rows = key("coding_A10_hn_filter.csv").values()
    no = [r for r in rows if "indie hacker" in r["matched_terms"] and r["is_solo"] == "no"]
    # S6.1: "(8 of its 10 "no")": the 10 are counted here; the 8 is a reading of their text (ids in the README)
    check("S6.1", 'documents with the marker "indie hacker" coded "no"', 10, len(no))


def s6_2():
    """S6.2: documents labeled as AI-assisted conception, in the corpus and in the validation sample"""
    W = "S6.2"
    labeled = {r["id"] for r in jlines("credit_llm.jsonl") if r["concep_ai"] is True}
    stratum = {r["id"]: r["stratum"] for r in key("coding_A6_key.csv").values()}
    inside = [i for i in labeled if i in stratum]
    e3 = sum(stratum[i] == "E3" for i in inside)
    # S6.2: "10 drawn at random from the 35 documents it labeled as AI-assisted conception that were not yet in
    #        the sample (E3; with the 5 already drawn, the sample holds 15 of the 40 so labeled)"
    check(W, "stratum E3, of the labeled documents not yet in the sample", (10, 35), (e3, len(labeled) - (len(inside) - e3)))
    check(W, "labeled documents in the validation sample, of all labeled", (15, 40), (len(inside), len(labeled)))


def s3_5():
    """S3.5: Reddit documents and acts that give an act to the machine, by quarter, and the break dates"""
    W = "S3.5"
    rows = jlines("timing_docs_reddit.jsonl")
    after = [r for r in rows if r["date"] >= SHOCK and r["ai_acts"] > 0]
    quarters = sorted({r["quarter"] for r in after})
    docs_q = [sum(r["quarter"] == q for r in after) for q in quarters]
    acts_q = [sum(r["ai_acts"] for r in after if r["quarter"] == q) for q in quarters]
    last = quarters.index("2024Q4")
    # S3.5: "no act is attributed to the machine before the release"
    check(W, "acts attributed to the machine before the release", 0, sum(r["ai_acts"] for r in rows if r["date"] < SHOCK))
    # S3.5: "and 16 documents attribute one after it"
    check(W, "documents that attribute an act to the machine after the release", 16, len(after))
    # S3.5: "9 of them in 2024Q4, the last full quarter of the collection"
    check(W, "of them, documents of 2024Q4", 9, docs_q[last],
          note=f"2024Q4 has {docs_q[last]} of the {len(after)} documents and {acts_q[last]} of the {sum(acts_q)} acts")
    check(W, "documents by quarter (" + ", ".join(quarters) + ")", None, docs_q)
    check(W, "acts by quarter (same quarters)", None, acts_q)
    check(W, "acts attributed to the machine after the release", None, sum(acts_q))
    # S3.5: "a break in level at the [...] release (OR 18.3, p < .001) and at the [date of March 2023] (OR 5.4, p = .009);
    #        the [date of March 2023] has the lower AIC, by 6.5 points"
    its = {b["its_mentions"]["break"]: b["its_mentions"] for b in jload("timing_users_reddit.json")["breaks"].values()}
    aic = {day: m.get("aic") for day, m in its.items()}
    check(W, f"level change at {SHOCK}: odds ratio", 18.3, its[SHOCK]["post"]["OR"], nd=1)
    check(W, f"level change at {SHOCK}: p below .001", True, its[SHOCK]["post"]["p"] < 0.001)
    check(W, f"level change at {NEXT_BREAK}: odds ratio", 5.4, its[NEXT_BREAK]["post"]["OR"], nd=1)
    check(W, f"level change at {NEXT_BREAK}: p", 0.009, its[NEXT_BREAK]["post"]["p"], nd=3)
    check(W, f"AIC at {SHOCK} minus AIC at {NEXT_BREAK}", 6.5, aic[SHOCK] - aic[NEXT_BREAK], nd=1)
    for day in sorted(aic):
        check(W, f"AIC of the segmented regression with the break at {day}", None,
              aic[day] if aic[day] is not None else "not estimated (no AI mention before it)")


def s4():
    """S4: documents and authors of the machine acts, and the authors present in both windows"""
    docs, machine = machine_acts()
    # S4.1: "the sixty machine acts are spread over 57 documents by 55 authors"
    check("S4.1", "machine acts: acts, documents, authors", [60, 57, 55],
          [len(machine), len({a["doc"] for a in machine}), len({docs[a["doc"]]["author"] for a in machine})])
    win = jload("control_tool_hn.json")["window"]
    rows = jlines("timing_docs_hn.jsonl")
    pre = [r for r in rows if win["pre_start"] <= r["date"] < SHOCK]
    pos = [r for r in rows if SHOCK <= r["date"] <= win["post_end"]]
    veterans = {r["author"] for r in pre} & {r["author"] for r in pos}
    # S4.2: "(184 authors, 441 pre-release and 452 post-release documents)"
    check("S4.2", "authors in both windows, their documents before and after the release", [184, 441, 452],
          [len(veterans), sum(r["author"] in veterans for r in pre), sum(r["author"] in veterans for r in pos)])
    stored = jload("timing_users_hn.json")["users"]
    check("S4.2", "the same, as stored in timing_users_hn.json (users.continuing_*)", [184, 441, 452],
          [stored["continuing_authors"], stored["continuing_docs"]["PRE"], stored["continuing_docs"]["POS"]])


def s5_2():
    """S5.2: tone of disclosure in the census of documents with an AI token"""
    W = "S5.2"
    census = [r for r in jlines("credit_llm.jsonl") if r["sample"] == "S1"]
    used = [r for r in census if r["ai_used_own_work"]]
    hedged = lambda rows: (sum(r["ai_tone"] == "hedged" for r in rows), len(rows))
    place = lambda c: [r for r in used if r["community"] == c]
    # S5.2: "Hacker News 7 hedged of 377 (1.9%); r/indiehackers 1 of 81 (1.2%); r/solopreneur 1 of 8"
    check(W, "Hacker News: hedged, of the documents saying the author used AI", (7, 377), hedged(place("hn")))
    share(W, "Hacker News: that share, percent", 1.9, hedged(place("hn")))
    check(W, "r/indiehackers: hedged, of the documents saying the author used AI", (1, 81), hedged(place("indiehackers")))
    share(W, "r/indiehackers: that share, percent", 1.2, hedged(place("indiehackers")))
    check(W, "r/solopreneur: hedged, of the documents saying the author used AI", (1, 8), hedged(place("solopreneur")))
    # S5.2: "By year on Hacker News: 0 of 17 (2023), 1 of 63 (2024), 2 of 200 (2025), 4 of 97 (2026)"
    for year, text in (("2023", (0, 17)), ("2024", (1, 63)), ("2025", (2, 200)), ("2026", (4, 97))):
        check(W, f"Hacker News, {year}: hedged, of the documents saying the author used AI", text,
              hedged([r for r in place("hn") if r["year"] == year]))
    # S5.2: "Among the documents in which AI is said to have produced the artifact, the Hacker News share is 6 of 228 (2.6%)"
    produced = hedged([r for r in census if r["community"] == "hn" and r["exec_ai"]])
    check(W, "Hacker News: hedged, of the documents saying AI produced the artifact", (6, 228), produced)
    share(W, "Hacker News: that share of the documents saying AI produced it, percent", 2.6, produced)


def s6_3():
    """S6.3: documents that mention a non-AI tool, among the excluded documents and in the rest"""
    W = "S6.3"
    full = jload("control_tool_hn.json")["periods"]["POS"]["docs_mentioning"]
    kept = jload("control_tool_hn_noih.json")["periods"]["POS"]["docs_mentioning"]
    out, rest, whole = (full["tool"] - kept["tool"], full["total"] - kept["total"]), (kept["tool"], kept["total"]), (full["tool"], full["total"])
    # S6.3: "the excluded documents mention tools at about the same rate as the rest (16.6 against 17.5 percent)"
    share(W, "excluded documents that mention a non-AI tool, percent", 16.6, out)
    share(W, "the rest (the corpus without them), percent", 17.5, rest)
    share(W, "the whole post-release corpus, percent", None, whole)


def s6_4():
    """S6.4: the model and the two coders in the random posts read by the second coder"""
    W = "S6.4"
    n_read, rnd, use, prod = random_posts_second_coder()
    # S6.4: "In the 52 of these 60 posts that were drawn at random"
    check(W, "posts read by the second coder that were drawn at random", (52, 60), (len(rnd), n_read))
    # S6.4: "it finds AI used in 21, the first coder in 30, and the second in 9"
    check(W, "AI used in own work: model, first coder, second coder", [21, 30, 9], use)
    # S6.4: "it finds that AI produced the artifact in 14, against 14 and 8"
    check(W, "AI produced the artifact: model, first coder, second coder", [14, 14, 8], prod)
    # S6.4: "by a factor of 2.3 for use (21 against 9) and of 1.75 for production (14 against 8)"
    check(W, "model over second coder, use", 2.3, use[0] / use[2], nd=1)
    check(W, "model over second coder, production", 1.75, prod[0] / prod[2], nd=2)
    # S6.4: "which would put the two middle rungs of the ladder of Section 4.4 near ten and eight percent"
    building, used, produced = ladder("hn")
    r_use, r_prod = rungs_under_second_coder()
    check(W, "rung of use divided by its factor, percent (near ten)", 10, r_use, nd=0,
          detail=f"{100 * len(used) / len(building):.1f} / {use[0] / use[2]:.2f}")
    check(W, "rung of production divided by its factor, percent (near eight)", 8, r_prod, nd=0,
          detail=f"{100 * len(produced) / len(building):.1f} / {prod[0] / prod[2]:.2f}")


def s7():
    """S7: documents and authors of the machine acts, and the narrower verb groups"""
    docs, machine = machine_acts()
    symbolic = [a for a in machine if a["cls"] == "symbolic"]
    # S7.3: "The sixty acts routed to the machine come from 57 documents"
    check("S7.3", "acts routed to the machine, and their documents", [60, 57], [len(machine), len({a["doc"] for a in machine})])
    # S7.3: "and its twenty acts of symbolic production from nineteen documents by eighteen authors"
    check("S7.3", "machine acts of symbolic production: acts, documents, authors", [20, 19, 18],
          [len(symbolic), len({a["doc"] for a in symbolic}), len({docs[a["doc"]]["author"] for a in symbolic})])
    # S7.4: "writing and coding together, 20 of 212 against none of 40 for the comparator (p = .051)"
    wc_ai, wc_gen = pair_cell("hn", {"write", "code"}, AI, "m_ai"), pair_cell("hn", {"write", "code"}, GEN, "m_gen")
    check("S7.4", "writing and coding: acts given to the machine", (20, 212), wc_ai)
    check("S7.4", "writing and coding: acts given to the comparator", (0, 40), wc_gen)
    check("S7.4", "writing and coding: exact test", 0.051, fisher(wc_ai, wc_gen), nd=3)
    # S7.4: "writing alone, 19 of 199 against none of 36 (p = .088)"
    w_ai, w_gen = pair_cell("hn", {"write"}, AI, "m_ai"), pair_cell("hn", {"write"}, GEN, "m_gen")
    check("S7.4", "writing alone: acts given to the machine", (19, 199), w_ai)
    check("S7.4", "writing alone: acts given to the comparator", (0, 36), w_gen)
    check("S7.4", "writing alone: exact test", 0.088, fisher(w_ai, w_gen), nd=3)


def s8_3():
    """S8.3: the conception verbs that pass, and the acts of deciding and validating by instrument"""
    W = "S8.3"
    verbs = conception_verbs()
    both = passing(verbs, "both")
    # S8.3: "Decide and validate pass"
    check(W, "verbs that pass with the yes of both readers", "decide, validate", ", ".join(both))
    # S8.3: "(the first reader alone would add choose and pivot, and the second plan and prioritize)"
    extra = lambda who: ", ".join(v for v in passing(verbs, who) if v not in both)
    check(W, "verbs that the first reader alone would add", "choose, pivot", extra("first"))
    check(W, "verbs that the second reader alone would add", "plan, prioritize", extra("second"))
    # S8.3: "Among these verbs alone the machine is the agent of one of 114 acts on Hacker News, the comparator of one of 29, and other tools of none of 60"
    dv = {"decide", "validate"}
    check(W, "Hacker News, deciding and validating: acts given to the machine", (1, 114), pair_cell("hn", dv, AI, "m_ai"))
    check(W, "Hacker News, deciding and validating: acts given to the comparator", (1, 29), pair_cell("hn", dv, GEN, "m_gen"))
    check(W, "Hacker News, deciding and validating: acts given to other tools", (0, 60), pair_cell("hn", dv, TOOLP, "m_toolp"))
    # S8.3: "on Reddit the machine is the agent of none of 58"
    check(W, "Reddit, deciding and validating: acts given to the machine", (0, 58), pair_cell("reddit", dv, AI, "m_ai"))


def s9_1():
    """S9.1: the sampled acts routed to another agent, as the two readers coded them"""
    W = "S9.1"
    strata, first, second = key("coding_R2_key.csv"), sheet(READER_1, "V_atos"), sheet(READER_2, "V_atos")
    other = [n for n in first if strata[n]["strata"] == "O"]
    pairs = Counter((first[n]["agente"], second[n]["agente"]) for n in other)
    # S9.1: "Of the ten sampled acts routed to another agent, both give two to the author and one to an AI"
    check(W, "sampled acts routed to another agent", 10, len(other))
    check(W, "of them, given to the author by both readers", 2, pairs[("self", "self")])
    check(W, "of them, given to an AI by both readers", 1, pairs[("ai", "ai")])


def s9_4():
    """S9.4: the machine acts that the stricter rule removes"""
    W = "S9.4"
    _, machine = machine_acts()
    strata, first, second = key("coding_R2_key.csv"), sheet(READER_1, "V_atos"), sheet(READER_2, "V_atos")
    both_ai = {(strata[n]["doc"], int(strata[n]["tok_idx"]), strata[n]["verb"]) for n in first
               if first[n]["agente"] == "ai" and second[n]["agente"] == "ai"}
    removed = [a for a in machine if a["agent_s"] != AI]
    # S9.4: "Machine acts fall from 60 to 53"
    check(W, "machine acts under the original rule and under the stricter rule", [60, 53], [len(machine), len(machine) - len(removed)])
    # S9.4: "of the seven acts it removes, both readers had confirmed one"
    check(W, "acts that the stricter rule removes", 7, len(removed))
    check(W, "of them, given to an AI by both readers", 1, sum((a["doc"], a["tok_idx"], a["verb"]) in both_ai for a in removed))


def s9_5_accounts():
    """S9.5: reposts and automated accounts among the post-release documents"""
    W = "S9.5"
    docs, _ = parse("hn")
    flags = jload("r2_flags_hn.json")
    post = [d for d in docs.values() if d["date"] >= SHOCK]
    accounts = Counter(d["author"] for d in post if flags[d["id"]]["botlike"])
    # S9.5: "(119 reposts and 50 documents from four automated accounts, 44 of them from one, with overlap)"
    check(W, "reposts", 119, sum(bool(flags[d["id"]]["dup"]) for d in post))
    check(W, "documents from automated accounts", 50, sum(accounts.values()))
    check(W, "automated accounts", 4, len(accounts))
    check(W, "documents of the account with most of them", 44, max(accounts.values()))
    check(W, "documents with both marks (the overlap)", None, sum(bool(flags[d["id"]]["dup"] and flags[d["id"]]["botlike"]) for d in post))


def s9_5_table1():
    """S9.5: pooled Hacker News row of Table 1 on the reduced corpus"""
    W = "S9.5"
    t = table1_row("_sens")
    # S9.5: "The pooled Hacker News row of Table 1 becomes 1,013 building posts, of which 43.6 percent name an AI tool"
    check(W, "reduced corpus: building posts", 1013, t["build"])
    share(W, "reduced corpus: building posts that name an AI tool, percent", 43.6, (t["ai_named"], t["build"]))
    # S9.5: "and 2.7 percent make it the agent (6.1 percent of those that name it, 27 of 442)"
    share(W, "reduced corpus: building posts that make the AI tool the agent, percent", 2.7, (t["ai_agent"], t["build"]))
    share(W, "reduced corpus: AI tool as agent, per post that names one, percent", 6.1, (t["ai_agent"], t["ai_named"]))
    check(W, "reduced corpus: AI tool as agent, of the posts that name one", (27, 442), (t["ai_agent"], t["ai_named"]))
    # S9.5: "against 26.2 and 0.4 percent for non-AI tools (1.5 percent, 4 of 265)"
    share(W, "reduced corpus: building posts that name a non-AI tool, percent", 26.2, (t["tool_named"], t["build"]))
    share(W, "reduced corpus: building posts that make the non-AI tool the agent, percent", 0.4, (t["tool_agent"], t["build"]))
    share(W, "reduced corpus: non-AI tool as agent, per post that names one, percent", 1.5, (t["tool_agent"], t["tool_named"]))
    check(W, "reduced corpus: non-AI tool as agent, of the posts that name one", (4, 265), (t["tool_agent"], t["tool_named"]))


def s9_6():
    """S9.6: which of the two marks the marked documents of 2025 and 2026 carry"""
    W = "S9.6"
    docs, _ = parse("hn")
    flags, cut = jload("r2_flags_hn.json"), jload("r2_network_hn.json")["llm_thresholds"]
    count = {}
    for year in ("2025", "2026"):
        marked = [flags[d["id"]] for d in docs.values() if d["date"][:4] == year and flags[d["id"]]["llm"]]
        dash, words = [f["emdash"] > cut["emdash"] for f in marked], [f["lex"] > cut["lex"] for f in marked]
        count[year] = [sum(dash), sum(words), sum(a and b for a, b in zip(dash, words)), len(marked)]
    # S9.6: "in 2025, 233 of the 252 marked documents pass the threshold for em dashes and 31 the threshold for the word list (12 pass both)"
    check(W, "2025: over the em dash threshold, over the word list threshold, both, marked", [233, 31, 12, 252], count["2025"])
    # S9.6: "in 2026, 106 and 3 of 109"
    check(W, "2026: over the em dash threshold, over the word list threshold, marked", [106, 3, 109], count["2026"][:2] + count["2026"][3:])


def s9_7():
    """S9.7: launches against all other building posts outside threads about AI"""
    W = "S9.7"
    pr7 = jload("r2_acts_results.json")["pr7"]
    pool = lambda names: (sum(pr7[k]["ai_named"]["k"] for k in names), sum(pr7[k]["n"] for k in names))
    known = pool(["other_story", "comment_other_thread"])
    # S9.7: "the comparison written in the protocol, with all other building posts outside threads about AI, gives 50.2 against 30.4 percent"
    share(W, "launches that name an AI tool, percent", 50.2, pool(["launch"]))
    share(W, "other building posts outside threads about AI that name one, percent", 30.4,
          pool(["other_story", "comment_other_thread", "comment_unknown_thread"]),
          note="counts the comments in threads whose title could not be retrieved; "
               f"without them {100 * known[0] / known[1]:.1f} ({show(known)})")


def s9_8():
    """S9.8: overlap between the rungs of the ladder"""
    W = "S9.8"
    with_act = lambda rows: (sum(r["ai_acts"] > 0 for r in rows), len(rows))
    _, used, produced = ladder("hn")
    # S9.8: "Of the 152 building posts on Hacker News that the model labels as saying that AI produced the artifact, the machine is the grammatical agent of at least one act in 12 (7.9 percent)"
    check(W, "Hacker News: posts labeled as AI produced the artifact with a machine act", (12, 152), with_act(produced))
    share(W, "Hacker News: that share, percent", 7.9, with_act(produced))
    # S9.8: "and of the 255 labeled as saying that the author used AI in her own work, in 17"
    check(W, "Hacker News: posts labeled as the author used AI with a machine act", (17, 255), with_act(used))
    # S9.8: "on Reddit the counts are 5 of 26 and 7 of 51"
    _, used, produced = ladder("reddit")
    check(W, "Reddit: posts labeled as AI produced the artifact with a machine act", (5, 26), with_act(produced))
    check(W, "Reddit: posts labeled as the author used AI with a machine act", (7, 51), with_act(used))


BLOCKS = [section_4_1, section_4_4, section_6_1, table_1, collection, s1_1, s2_7, s3_5, s4, s5_2, s5_5, s6_1, s6_2, s6_3,
          s6_4, s7, s8_3,
          s9_1, s9_4, s9_5_accounts, s9_5_table1, s9_6, s9_7, s9_8]


# ----------------------------------------------------------------------------- running
def run(block):
    """Run one block and go on. Without an optional input the block is reported as skipped; without
    a file that is shipped with the package it is reported as MISSING, which fails the run."""
    start = len(ROWS)
    try:
        block()
    except FileNotFoundError as err:
        del ROWS[start:]
        path = Path(err.filename)
        name = str(path.relative_to(HERE)) if HERE in path.parents else path.name
        optional = path.name in OPTIONAL
        need = "needs " + OPTIONAL[path.name] if optional else f"{name} not found"
        where, phrase = block.__doc__.split(": ", 1)
        ROWS.append({"where": where, "phrase": phrase, "text": None, "computed": None, "detail": "",
                     "status": "skipped" if optional else "MISSING",
                     "note": f"{name} not found; {need}" if optional else f"{name} is shipped with the package and was not found",
                     "_text": "-", "_computed": need})
        print(f"{block.__name__}: {name} not found" + (f"; {need}" if optional else ""), file=sys.stderr)


def main():
    for block in BLOCKS:
        run(block)
    head = ("where", "what is counted", "text", "computed", "status")
    cols = ("where", "phrase", "_text", "_computed", "status")
    width = [max(len(h), *(len(r[c]) for r in ROWS)) for h, c in zip(head, cols)]
    line = lambda cells: " | ".join(c.ljust(w) for c, w in zip(cells, width)).rstrip()
    print(line(head))
    print("-|-".join("-" * w for w in width))
    for r in ROWS:
        print(line([r[c] for c in cols]))
    notes = [r for r in ROWS if r["note"]]
    if notes:
        print("\nNotes")
        for r in notes:
            print(f"  {r['where']}, {r['phrase']} [{r['status']}]: {r['note']}")
    n = Counter(r["status"] for r in ROWS)
    print(f"\n{len(ROWS)} rows: {n['ok']} ok, {n['DIFFERS']} DIFFERS, {n['info']} info (no number in the text), "
          f"{n['skipped']} skipped" + (f", {n['MISSING']} MISSING" if n["MISSING"] else ""))
    out = [{k: v for k, v in r.items() if not k.startswith("_")} for r in ROWS]
    (DATA / "text_numbers.json").write_text(json.dumps({"summary": dict(n), "rows": out, **EXTRA}, indent=1) + "\n",
                                            encoding="utf-8")
    print("saved: data/text_numbers.json" + (" (with the act columns of Figure 2)" if "figure_2_acts" in EXTRA else ""))
    sys.exit(1 if n["DIFFERS"] or n["MISSING"] else 0)


if __name__ == "__main__":
    main()
