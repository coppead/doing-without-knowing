# Replication package

**Doing Without Knowing: Generative AI and the Reorganization of Competence in Solopreneurship**
André Luís A. da Fonseca and Paula Chimenti
COPPEAD Graduate School of Business, Federal University of Rio de Janeiro (UFRJ)

The paper is under review; this page will carry the full reference when it is published.

This package contains the scripts, the data, and the hand-coded validation files behind the numbers reported in the
manuscript and in the Supplementary Material (S1 to S9). Everything can be re-run from the package alone, without
collecting anything:

- **Hacker News.** The corpus is included with its text (`data/hn_clean.jsonl`), so every step runs from the documents.
- **Reddit.** Raw Reddit text is not redistributed, in keeping with the platform's terms. The package carries instead what
  the scripts extracted from each post, without the text (dates, the acts and the subject-verb-object edges found by the
  parser, the marks used by the counts). With these files the scripts recompute every Reddit number. Parsing the posts
  again needs the posts, which `fetch_reddit.py` collects from the public Arctic Shift archive (Section 7).
- **Language-model labels.** The labels of Section 4.4 are included; producing them again needs the model (Section 7).

## 1. Checking the results

```
python3 -m venv venv && . venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python3 run_all.py
```

`run_all.py` copies `data/` to `data_reference/`, re-runs every analysis in order (22 steps, about 25 minutes on a
machine with 32 processor threads, longer with fewer), and
then calls `check_outputs.py`, which compares each regenerated file with the copy that came with the package and prints,
for each file, `identical` (same bytes), `same values` (same content, numbers equal to nine decimal places), or
`DIFFERENT`. The exact commands are the list at the top of `run_all.py`; the logs go to `logs/`.
`python3 run_all.py --jobs=4` limits the number of processes.

Our own runs of these four commands, on 28 December 2026, each in a new environment (one from a copy of this package,
one from a clone of this repository), ended with 77 files compared and none different, also with
`python3 check_outputs.py --tol=0`: 67 identical and 10 with the same values in the first run, 66 and 11 in the second.
The files reported as `same values` are the four label spreadsheets, which store the time at which they were written,
and network files (`r2_network_*.json`, `r2_validation_*.json`), which list their runs in the order in which the
parallel processes finish; that order, and so the number of such files, changes from one run to the next.

The last step, `text_numbers.py`, recomputes the numbers that the text quotes and that no result file stores as such
(counts read off the act and document files, exact tests, the rows of S5.2 and S9.5). It prints, for each one, the place
in the paper, the value in the text, and the value computed, and it fails if any of them differs. It can be run alone:
`python3 text_numbers.py`.

## 2. Environment

Python 3.11; package versions in `requirements.txt` (spaCy 3.8.14 with `en_core_web_sm` 3.8.0; networkx 3.1;
statsmodels 0.14.6; scipy 1.17.1; numpy 1.26.4). The language-model labels of Section 4.4 were produced
locally with Ollama and the model `granite4.1:30b` (IBM Granite 4.1, 30 billion parameters), temperature 0,
JSON output; the labels are included (`data/credit_llm.jsonl`), so the model is only needed to re-label.

Seeds are fixed: 42 for sampling, for the bootstrap, and for the null model of `analyze_control_tool.py` (S2.2 to S2.7);
a seed derived from the name of each run (its CRC-32) for the null models of `analyze_r2_networks.py` (S2.8, S7 to S9);
0 to 19 for the community detection.

Comments inside the scripts are in Portuguese, and so are some names inside the result files. Section 5 lists them.

## 3. Pipeline (in order)

Steps marked (R) are the ones `run_all.py` runs. The others collect data, need the language model, or draw the samples
that were then coded by hand; they are here so that the whole path is visible.

| Step | Command | Output |
|---|---|---|
| Collect Hacker News (nine queries, Algolia search API) | `python3 fetch_hn.py` | `data/hn_raw.jsonl` (not included) |
| Keep the items in which a marker appears literally | `python3 clean_hn.py` | `data/hn_clean.jsonl` (included) |
| Collect Reddit (r/indiehackers, r/solopreneur, Arctic Shift archive; the script stops at 1 January 2025) | `python3 fetch_reddit.py` | `data/reddit_raw/`, `data/reddit_clean.jsonl` (not included) |
| (R) Network with the control node, null model, ablations (S1.2 to S1.6, S2, S6.3) | `python3 analyze_control_tool.py hn` (original rule) and nine variants: `--wideprep` (wide rule); `--pos-end=2024-12-31 --tag=early` and `--pos-start=2025-01-01 --tag=late` (sub-periods); `--drop-only="indie hacker" --tag=noih` (without the weakest marker); and their combinations, listed in `run_all.py` | `data/control_tool_hn*.json` (10 files) |
| (R) The same on Reddit (S2.7) | `python3 analyze_control_tool.py reddit`, `... reddit --wideprep`, `... reddit --fullpre` | `data/control_tool_reddit*.json` (3 files) |
| (R) Verb tables S2 (summary and per run) | `python3 make_table_A3.py` | `data/table_A3_verbs.md`, `.csv` |
| (R) Robustness to the weakest marker (S6.3) | `python3 analyze_A10_robustness.py` | `data/table_A10_noih.md` |
| (R) Quarterly series, segmented regression, break dates, authors (Figure 3, S3, S4.1) | `python3 analyze_timing_users.py hn`; `... reddit` | `data/timing_users_{hn,reddit}.json`, `data/timing_docs_{hn,reddit}.jsonl` |
| (R) Veterans versus newcomers (Section 4.2, S4.2) | `python3 analyze_veterans.py` | `data/veterans_hn.json` |
| Language-model labels (Section 4.4, S1.7, S5) | `python3 analyze_credit_llm.py` (needs Ollama and the Reddit posts) | `data/credit_llm.jsonl` |
| (R) Credit summary by community and year (S5.1 to S5.4) | `python3 analyze_credit_summary.py` | printed (kept in `logs/` by `run_all.py`) |
| (R) Table 1 of the manuscript | `python3 make_table1.py` | `data/table1_credit.md`, `.json` |
| (R) Launch without the craft, with a denominator (Section 4.3, S5.5) | `python3 analyze_launch_nocraft.py` | `data/launch_nocraft.json` |
| (R) Draw of the 100 documents coded for the filter (S6.1); checks that it gives the coded sheet | `python3 sample_A10_filter.py` | `data/coding_A10_hn_filter_blank.csv` |
| (R) Precision of the nine-marker filter (S6.1) | `python3 analyze_A10_filter.py` | `data/validation_A10.json` |
| Validation sample for the labels (S6.2) | `python3 sample_A6_kappa.py` (needs the Reddit posts) | `data/coding_A6_key.csv`, coding workbook |
| (R) Agreement model versus coder, kappa with bootstrap intervals (S6.2) | `python3 analyze_A6_kappa.py` | `data/validation_A6.json` |
| (R) Parse for S7 to S9: acts, documents, edges | `python3 analyze_r2_parse.py hn`, and again with `--variant=sens` (Reddit: `... reddit`, needs the posts) | `data/r2_acts_*.jsonl`, `data/r2_docs_*.jsonl`, `data/r2_edges_*.pkl` (the edges and the `sens` files of Hacker News are not included; this step rebuilds them) |
| Titles of the threads (S9.7) | `python3 fetch_r2_story_titles.py` | `data/r2_story_titles_hn.json` |
| (R) Networks with the comparator, the conception verbs, and the reduced corpora (S7.5, S8.2, S9.4 to S9.6); also writes the document marks of S9.5 and S9.6 | `python3 analyze_r2_networks.py hn`, `... reddit` | `data/r2_network_*.json`, `data/r2_flags_*.json` |
| (R) Act-level comparison, Firth models, quoted text, marks of language models, ladder (S7.4, S8.2, S9.5 to S9.8); runs after the parse and the networks, whose files it reads | `python3 analyze_r2_acts.py` | `data/r2_acts_results.json` |
| Samples for the two readers (S9.1, S9.3, S6.4) | `sample_r2_coding.py` (needs the Reddit posts), `sample_r2_coding_reduzida.py`, `sample_r2_segunda_pessoa.py` (they read the blank workbooks, which are not included) | coding workbooks and `data/coding_R2_key*.csv` |
| (R) Agreement between the readers (S6.4, S8.3, S9.1) | `python3 analyze_r2_agreement.py kappa` | `data/r2_agreement.json` |
| (R) Label sets from the two readings (S9.9) | `python3 analyze_r2_readers.py rotulos` | `data/coding_R2_{acordo,leitor2,adverso,favoravel}.xlsx` |
| (R) Precision, recall, and networks with confirmed acts (S9.1, S9.2) | `python3 analyze_r2_validation.py --labels=acordo` (and `cod1`, `leitor2`, `adverso`, `favoravel`) | `data/r2_validation_*.json` |
| (R) Confirmed acts by instrument, sentences read by hand, null model for the self (S2.8, S9.2, S9.3, S9.8) | `python3 analyze_r2_extras.py --labels=acordo` (and the other four) | `data/r2_extras_*.json` |
| (R) Results under each reader (Table S9.8) | `python3 analyze_r2_readers.py tabela` | `data/r2_readers.json` |
| (R) Figures 2 and 4 | `python3 make_figures_r2.py` | `figuras/fig_dots_acts.*`, `figuras/fig_act_level.*`, `data/r2_fig_act_level.json` |
| (R) Figure 3 | `python3 make_figures_revision.py` | `figuras/fig_series_its.*` |
| (R) Figure 5 | `python3 make_figure4.py` (the script keeps the figure's earlier number) | `figuras/fig_4_growth.*`, `data/fig5_counts.json` |
| (R) Numbers quoted in the text and stored nowhere else | `python3 text_numbers.py` | `data/text_numbers.json` |
| Figure 1 | compile `figures/figure_1_diagram.tex` (XeLaTeX or Tectonic) | PDF/PNG |

The scripts expect a `data/` folder next to them (as in this package) and write figures to `figuras/`
(`run_all.py` creates it). `analyze_control_tool.py` imports `analyze_network.py`, `analyze_network_deleg.py`,
and `analyze_clean.py`, which hold the collapsing rules (S1.2), the delegation verbs and patterns (S1.3),
the competence verbs, the cleaning (S1.1), and the nine-marker filter. The sampling scripts that write the coding
workbooks (`sample_A6_kappa.py`, `sample_r2_*.py`) would overwrite the codes entered by hand, so `run_all.py` leaves them
out; `sample_A10_filter.py` writes to a separate file and only checks the draw. The reconciliation step of
`analyze_r2_agreement.py` (`consenso`) was not run: the two readers did not reconcile their readings (S9.1), so the
workbooks it mentions do not exist.

## 4. Where each reported number comes from

File names are relative to `data/`. A path such as `periods.POS.table.code.frac` is a key inside the JSON file.

### Manuscript

| Where | File and key |
|---|---|
| Corpus sizes and authors (Abstract, Sections 1 and 4.1) | `control_tool_hn.json` (`n_docs`, `window`); `timing_users_hn.json` (`users`); Reddit: `control_tool_reddit.json`, `timing_users_reddit.json` |
| Section 4.1, Figure 2: share of initializations with each pole, null-model p for the machine and the tool | `control_tool_hn.json` (panel a in `periods.PRE`, the pooled window in `periods.POS`), `control_tool_hn_early.json` (panel b), `control_tool_hn_late.json` (panel c), and the `_wideprep` files (wide rule): `periods.<P>.table.<verb>.frac` and `.null` |
| Section 4.1, Figure 2: null-model p on the side of the self (building, prototyping, learning, shipping) | `r2_extras_acordo.json` (`self_null.PRE`, `.EARLY`, `.LATE`, `.POS`) |
| Section 4.1, Figure 2: number of acts of each verb by the self ("34 acts of writing", "819") | `text_numbers.json`, from `r2_acts_hn.jsonl` and `r2_docs_hn.jsonl`. In the `control_tool` files `w_self` is the weight of the edge, not the number of acts, and is slightly larger |
| Section 4.1: acts attributed to the machine (60; 23 direct, 37 by delegation; 52 in 2025 and 2026) and all acts (5,484) | `control_tool_hn.json` (`periods.POS.agent_counts`, `deleg_counts`); the split by year in `text_numbers.json` |
| Section 4.1, timing paragraph, Figure 3 | `timing_users_hn.json` (`quarterly`, `its`, `breaks`, `nw`); the last sentence (1 of 61, 19 of 269, p = .14) in `r2_acts_results.json` (`pr4.hn.ai_by_subperiod`, `pr4.hn.exact`) |
| Section 4.1, Figure 4: cells | `r2_acts_results.json` (`pr4.<platform>.cells`) |
| Section 4.1, Figure 4: odds ratios and intervals quoted in the text | `r2_fig_act_level.json` (Firth's penalty, profile-likelihood intervals, Table S7.2). `r2_acts_results.json` (`pr4.<platform>.derived`) holds the model as first specified, with bootstrap intervals, which S7.4 reports beside it |
| Section 4.1: "19 of 199 against none of 36, p = .088" | `text_numbers.json` |
| Section 4.1: the comparator (code and write with it in 90 percent of the initializations from 2025 on) | `r2_network_hn.json` (`runs.pr1_LATE_g.table.<verb>.frac["<GEN>"]`) |
| Section 4.1: conception verbs in the network | `r2_network_hn.json` (`runs.pr3_PRE_c1`, `pr3_LATE_c1`, `pr3_POS_c1`); the acts (5 of 344) in `r2_acts_results.json` (`pr3`) |
| Section 4.1: without documents that carry marks of language models; without quotations, reposts, and automated accounts | `r2_network_hn.json` (`runs.llm_*_r1`; `runs.sens_*_r1`) |
| Section 4.1: the reading by hand (precision, 37 and 49 confirmed acts, kappa, the uses of the conception verbs) | `r2_validation_acordo.json`, `r2_validation_cod1.json`, `r2_validation_leitor2.json` (`precision`, `conception.by_verb`); `r2_extras_acordo.json`, `_cod1`, `_leitor2`, `_adverso`; `r2_readers.json`; `r2_agreement.json` (the kappas quoted in the text). ".49 when the delegation is inferred" in `text_numbers.json` |
| Section 4.1: replication on Reddit | `control_tool_reddit.json`, `control_tool_reddit_wideprep.json` |
| Section 4.2: veterans and newcomers | `veterans_hn.json`; the 441 earlier documents of the 184 continuing authors in `timing_users_hn.json` (`users.continuing_docs.PRE`); the veterans-only network in `timing_users_hn.json` (`continuing`) |
| Section 4.2, Figure 5 (posts and comments per year; 83 in 2019; 31,594 in 2024) | `fig5_counts.json`, from `reddit_index.jsonl` |
| Section 4.3: the count with a denominator | `launch_nocraft.json` (`by_platform_year`) |
| Section 4.3: the four quotations | Reddit posts of r/indiehackers of 2024 (items `1f3d91k`, `1937gh9`, `1fg3z8f`, `1ffjf3a`); their text is not redistributed |
| Section 4.4, Table 1 | `table1_credit.md`, `table1_credit.json`, from `timing_docs_*.jsonl` (deterministic columns) and `credit_llm.jsonl` (model columns) |
| Section 4.4: the ladder, launches and threads, marks of language models by year | `r2_extras_acordo.json` (`ladder`); `r2_acts_results.json` (`pr7`; `pr6.hn.by_year`; `pr8`) |
| Section 4.4: "twelve" of the 152; "one among the nine of 52 random posts"; "near ten and eight percent" | `text_numbers.json` |
| Section 6.1: filter precision, the second coder | `validation_A10.json`, `r2_agreement.json` |

### Supplementary Material

| Where | File and key |
|---|---|
| S1.1 counts of the collection (41,173 items; 31,594 dated 2024; 152 dated 2025) | `fig5_counts.json`, `reddit_index.jsonl` |
| S1.1 documents longer than 4,000 characters | `text_numbers.json` (Hacker News); the Reddit count needs the posts |
| S1.2 to S1.6 rules, lists, thresholds | constants of `analyze_network.py`, `analyze_network_deleg.py`, `analyze_clean.py`, `analyze_control_tool.py` |
| S1.4 graph sizes, pole strengths, tool subgroups as separate nodes | `control_tool_hn.json` (`periods.<P>.graph`, `node_stats_raw`, `node_stats_pruned`; `table.<verb>.split_frac`, `split_best_tool`) |
| S1.7 prompt and samples | `analyze_credit_llm.py` (`PROMPT`); `credit_llm.jsonl` (field `sample`: `S1` is sample A, the census; `S2` is sample B) |
| S2.1 summary table | `table_A3_verbs.md`, `.csv` (seven of the eight columns; the column "before, original rule" is S2.2) |
| S2.2 to S2.6 (Hacker News: before; after; sub-periods; wide rule), tables (a) and ablations (b) | the `control_tool_hn*.json` file of the run: `periods.PRE` or `periods.POS` (in the sub-period files the sub-period is under `POS`), then `table.<verb>.frac`, `.null`, `.w_self`, `.w_ai`, `.w_tool`, `.acts_ai`, `.acts_tool`, `.ablation.sem_AI`, `.ablation.sem_TOOL` |
| S2.7 (Reddit) | `control_tool_reddit.json`, `control_tool_reddit_wideprep.json`, `control_tool_reddit_fullpre.json` |
| S2.8 null model for the self | `r2_extras_acordo.json` (`self_null`; the same in the five label sets) |
| S3.1 to S3.4 | `timing_users_hn.json` (`quarterly`, `its`, `breaks.<date>.its_mentions`, `nw`) |
| S3.5 (Reddit series) | `timing_users_reddit.json`; documents and acts by quarter in `text_numbers.json`, from `timing_docs_reddit.jsonl` |
| S4.1, S4.2 | `timing_users_hn.json` (`users`, `continuing`); `veterans_hn.json` |
| S5.1 to S5.4 | printed by `analyze_credit_summary.py` (log of `run_all.py`); the counts of S5.2 also in `text_numbers.json` |
| S5.5 | `launch_nocraft.json` |
| S6.1 | `validation_A10.json`; coding in `coding_A10_hn_filter.csv`; draw in `sample_A10_filter.py`. "8 of its 10" is a reading of the ten documents of the marker coded "no" (ids 20278612, 21759168, 24846223, 27923581, 29509998, 30535458, 35552816, 36180173 name the website, the podcast, or the meetup) |
| S6.2 | `validation_A6.json`; coding in `coding_revisao_SSHO.xlsx` (sheet `A6_credito`); key in `coding_A6_key.csv` |
| S6.3 | `table_A10_noih.md`; `control_tool_hn*_noih.json`; the two mention rates in `text_numbers.json` |
| S6.4 | `r2_agreement.json`; coding in `coding_R2_segunda_pessoa_cod2.xlsx` (sheets `B1_filtro_HN`, `B2_credito`); "52 of these 60" in `text_numbers.json` |
| S7.3 ("57 documents", "nineteen documents by eighteen authors") | `text_numbers.json` |
| S7.4, Tables S7.1 and S7.2 | `r2_acts_results.json` (`pr4`); `r2_fig_act_level.json`; the narrow groups in `text_numbers.json` |
| S7.5, S8.2, S9.4 to S9.6 (networks) | `r2_network_hn.json`, `r2_network_reddit.json` (`runs.<name>.table.<verb>.frac`, `.w`, `.ablation`; run names in Section 5) |
| S8.3, S9.1 to S9.3 | `r2_validation_<set>.json` (`precision`, `recall`, `conception`, `networks`), `r2_extras_<set>.json`, `r2_agreement.json` (the kappas and intervals quoted in the text; the `kappa` block of `r2_validation_acordo.json` uses another resample and differs in the second decimal). Counts of acts in S8.3 and S9.1 in `text_numbers.json` |
| S9.4 to S9.8 (reduced corpora, marks, settings, ladder) | `r2_acts_results.json` (`pr5`, `pr6`, `pr7`, `pr8`); `r2_flags_hn.json`; `r2_extras_acordo.json` (`ladder`); the pooled row of S9.5, the split of S9.6, the overlaps of S9.8, and the share of S9.7 in `text_numbers.json` |
| S9.9, Table S9.8 | `r2_readers.json`; the row of the harder comparison in `r2_extras_<set>.json` (`hand_symbolic.ai_confirmed_routed`, `hand_symbolic.p_confirmed_only_vs_all_found`, `hand_symbolic.pooled_within_reader`); the last row in `r2_validation_<set>.json` (`networks.pr12_ai_own_LATE.table.write`) |

Three statements of procedure have no file here: the first pass of the coder mentioned in S6.2, the three points on which
the instructions to the second reader were clarified (Section 6.1), and the thresholds of the dated protocol of S7.1 and
S8.1 (two or more direct edges, half of the initializations, 80 percent), which the scripts do not use.

## 5. Names inside the files

- `r2`: the analyses of S7 to S9. `cod1`: the first reader. `leitor2`: the second. `acordo`: the labels on which both agree.
  `adverso` and `favoravel`: the least and the most favorable combinations of the two (S9.9).
- Nodes: `<SELF>`, `<AI>` (the machine), `<TOOL>` (the non-AI tools of S1 to S6; `<TOOL:DEV>`, `<TOOL:PAY>`,
  `<TOOL:HOST>`, `<TOOL:BUILD>` are its subgroups), `<TOOLP>` (the other tools in S7 to S9), `<GEN>` (the comparator of
  S7: templates and generators).
- `frac`: share of the initializations in which the verb falls in the community of the pole. `null`: observed share,
  mean under the null model, and p. `ablation`: the same shares with a node removed (`sem_AI`, `sem_TOOL`,
  `sem_ambos`: without the machine, without the tool, without both). `stability`: `estavel` (stable), `marginal`,
  `sem_polo` (with no pole).
- Windows: `PRE` (before the release), `POS` (after), `EARLY` (30 November 2022 to 2024), `LATE` (2025 and 2026).
- Runs of `r2_network_*.json`: `repro_*_r1` (the three-pole networks of S2 rebuilt by the parser of S7 to S9, to compare
  with `control_tool_*.json`; `r1w` is the wide rule); `pr1_*_g` (four poles, with the comparator; `gw` under the wide
  rule); `pr3_*_c1` (with the conception verbs); `pr11_*_s1` (strict rule: no passive subject, the second delegation
  pattern restricted, no duplicated edge); `pr1s_*_gs` (the comparator split into two nodes, no-code builders and
  templates or generators; exploratory); `sens_*_r1` (without quotations, reposts, and automated or unidentifiable
  accounts); `llm_*_r1` (without documents that carry marks of language models).
- Blocks of `r2_acts_results.json`: `pr1_acts` (acts routed to the comparator, by verb and subgroup), `pr2` (a human
  delegate; exploratory), `pr3` (acts by agent and class of verb, conception included), `pr4` (the act-level model:
  cells, exact tests, and the logistic model with Firth's penalty and a bootstrap of authors), `pr5` (counts without
  quotations, reposts, and automated accounts), `pr6` (marks of language models, by year), `pr7` (naming of AI by
  setting: launches, comments in threads), `pr8` (the ladder and the deterministic columns of Table 1). In test labels,
  `IA` is the machine and `x` reads "against".
- Blocks of `r2_validation_*.json`: `networks.pr12_ai_*` (networks with only the confirmed acts of the machine),
  `pr12_ai_own_*` (only those on the author's own work).

## 6. Data notes

- `data/hn_clean.jsonl`: the Hacker News items in which one of the nine markers appears literally (7,345 stories and
  comments, collected on 10 June 2026), as `clean_hn.py` writes them; `_terms` lists the markers found. The scripts
  apply the filter of S1.1 again after cleaning the text (`analyze_clean.passes_term_filter`).
- Reddit authors are replaced everywhere by a serial code (`u00001`, `u00002`, ...), the same code in every file. The codes
  follow the alphabetical order of the names, because the resampling by author in `analyze_r2_acts.py` sorts the authors
  first. Hacker News authors are the public usernames.
- `data/reddit_index.jsonl`: one row per item of the Reddit collection (41,173 posts and comments): id, date, community,
  type, and author code. No text. It defines the collection, feeds Figure 5, and lets `fetch_reddit.py` report how much of
  the collection the archive still returns.
- `data/features_ctrl_reddit.jsonl` and `data/features_ctrl_reddit_wideprep.jsonl`: for each Reddit document that passes
  the nine-marker filter (1,929), what `analyze_control_tool.py` takes from the parse under the original and the wide
  delegation rule: the edges (subject, verb, object, as lemmas), the competence acts (verb, agent, delegation, tool
  group), whether an AI tool or another tool is mentioned, the markers that fired, the date, and the author code. Written
  by `analyze_control_tool.py reddit --write-features` from the posts. `analyze_control_tool.py` and
  `analyze_timing_users.py` read them when the posts are absent.
- `data/features_launch_reddit.jsonl`: for each Reddit item, the three marks counted in S5.5 (reports a launch, declares
  the absence of the craft, mentions AI). Written by `analyze_launch_nocraft.py` from the posts and read by it when they
  are absent.
- `data/r2_edges_reddit.json.gz`, `data/r2_edges_reddit_sens.json.gz`: the edges of each Reddit document under the ten
  rule sets of S7 to S9, as written by `analyze_r2_parse.py reddit` (the Hacker News equivalents, `r2_edges_hn*.pkl`, are
  rebuilt by the parse step).
- `data/timing_docs_{hn,reddit}.jsonl`: one row per document with the flags used by the series, Table 1, and
  the author-level statistics (mentions of AI and of tools, competence acts by effective agent).
- `data/credit_llm.jsonl`: the language-model labels for the 1,955 documents of samples A and B (S1.7; `S1` and `S2` in
  the field `sample`), without the document text.
- `data/coding_A10_hn_filter.csv`: the coding of S6.1, without the text (the id finds it in `hn_clean.jsonl`).
  `data/coding_revisao_SSHO.xlsx`: the coding of S6.2, in the sheet `A6_credito`, without the text; its sheet
  `A10_filtro_HN` is the blank form of S6.1. `data/coding_A6_credit.csv` is the blank form of S6.2 (ids and URLs).
- `data/control_tool_reddit*.json`, `data/timing_users_reddit.json`, `data/launch_nocraft.json`: as the Hacker News
  files, with each Reddit example sentence replaced by `[text removed]`.
- `data/r2_acts_hn.jsonl`, `data/r2_acts_reddit.jsonl`: one row per act (verb, group, effective agent under each rule, pattern
  that fired, sentence). The Reddit rows come without the sentence. The files ending in `_sens` leave out quoted text (S9.5).
- `data/r2_docs_hn.jsonl`, `data/r2_docs_reddit.jsonl`: one row per document, with the instruments it names. The Reddit rows
  come without the title.
- `data/r2_flags_{hn,reddit}.json` and `..._sens.json`: for each document, the marks of S9.5 and S9.6 (repost, automated or
  unidentifiable author, the two indices of language-model style). `analyze_r2_networks.py` computes them from the text
  and, for Reddit without the posts, reads them.
- `data/coding_R2_validacao_parser_reduzida_cod1.xlsx` and `data/coding_R2_escrita_cod1_preenchida.xlsx` (first reader) and
  `data/coding_R2_segunda_pessoa_cod2.xlsx` (second reader): the readings by hand of S6.4, S8.3, S9.1, and S9.3, with the text
  removed. `data/coding_R2_key*.csv` gives, for each row, the document and the position of the verb, which locate the sentence
  in `data/r2_acts_hn.jsonl`.
- `make_figures_r2.py` carries the cells of Table S7.1 in its own code; they are the cells of `r2_acts_results.json`
  (`pr4.<platform>.cells`).

## 7. What needs data that is not in this package

- **Collecting Hacker News again.** `python3 fetch_hn.py` and then `python3 clean_hn.py` rebuild `data/hn_clean.jsonl`
  from what the search index holds on the day. On 28 December 2026 this returned 7,302 of the 7,345 items of the corpus
  (99.4 percent; 7,299 with the same text) and 19 items of the same period that the collection of 10 June 2026 did not
  have. Applied to the raw download of 10 June 2026, `clean_hn.py` gives the 7,345 items of the package, in the same order.
- **Parsing the Reddit posts again** (`analyze_r2_parse.py reddit`, `analyze_control_tool.py reddit --write-features`, and
  the text-based marks of `analyze_launch_nocraft.py` and `analyze_r2_networks.py reddit`). `python3 fetch_reddit.py`
  collects the two communities from the Arctic Shift archive, up to 1 January 2025, and writes `data/reddit_clean.jsonl`;
  with that file present, every script works from the posts instead of the extracted files. The script then reports how
  many of the 41,173 items of the original collection came back; items deleted from the archive since June 2026 will be
  missing, so numbers can move slightly. If the archive does not answer, the script stops and writes nothing (on
  28 December 2026 its search service was not answering). The archive also publishes its data as downloadable dumps
  (see its repository, `ArthurHeitmann/arctic_shift`).
- **Producing the labels of Section 4.4 again** (`analyze_credit_llm.py`) needs Ollama with `granite4.1:30b` and, for the
  Reddit documents, the posts.

## 8. License

Code: MIT (`LICENSE`). Derived data: CC BY 4.0 (`LICENSE-DATA.md`, which also states what the license does not cover).
