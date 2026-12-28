"""Planilha única da segunda pessoa (quarto adendo do plano, 2026-12-16).

Junta num arquivo só, em branco: V_concepcao (50) e V_atos (168), as mesmas linhas da versão reduzida do
primeiro codificador; e sorteios (semente 42) de 50 das 100 linhas de B1 e 60 das 156 de B2. O `n` original
é mantido. A aba LEIA_PRIMEIRO traz as instruções, com exemplos inventados.
Quinto adendo (2026-12-16): aba V_escrita, 60 frases (censo de 40 com instrumento nao-IA e 20 sorteadas com IA),
tambem gravada sozinha em coding_R2_escrita_cod1.xlsx para o primeiro codificador; gabarito em
coding_R2_key_escrita.csv.
Uso: python3 sample_r2_segunda_pessoa.py
"""
import csv
import random
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font

from analyze_network import SHOCK
from analyze_r2_acts import AI, load
from analyze_r2_parse import load_corpus
from sample_r2_coding import mark, sheet

DATA = Path(__file__).parent / "data"
YNU = ["yes", "no", "unclear"]

GUIA = [
    ("t", "Como preencher"),
    ("p", "São cinco abas. Em cada linha, leia o texto e escolha uma opção na lista da célula (a setinha ao lado). "
          "Decida só pelo texto que está na planilha, sem abrir o link. Na dúvida, escolha unclear (onde não houver, "
          "other). Não converse sobre os casos com ninguém do projeto até terminar. Ao acabar, salve e devolva este "
          "mesmo arquivo. Todos os exemplos abaixo são inventados."),
    ("t", "Aba 1, V_concepcao (50 frases, 1 coluna)"),
    ("p", "Pergunta: nesta frase, o verbo entre [[ ]] fala de decidir, escolher, planejar ou avaliar algo do negócio "
          "ou do produto (o que construir, para quem, a que preço, se continua ou muda de direção)?"),
    ("p", "yes: \"We [[chose]] a subscription model\"; \"I [[validated]] the idea with 20 calls\"."),
    ("p", "no: \"I [[decided]] to move to Lisbon\"; \"[[Imagine]] if your fridge could talk\"; \"I [[picked]] tabs over spaces\"."),
    ("t", "Aba 2, V_atos (168 frases, 2 colunas)"),
    ("p", "Coluna agente. Pergunta: segundo a frase, quem faz a ação do verbo entre [[ ]]?"),
    ("p", "ai: uma IA faz, ou a ação é feita por meio de uma IA. \"I used a chatbot to [[write]] the emails\". Vale "
          "também quando a frase é geral: \"AI can [[write]] decent poems\" é ai. E vale quando é o produto que usa IA "
          "para fazer aquilo: \"my app uses GPT to [[write]] recipes\" é ai."),
    ("p", "tool: o mesmo, com uma ferramenta que não é IA. \"[[Deployed]] on Heroku\"; \"I [[built]] the shop with Wix\"."),
    ("p", "self: o autor (I, we) faz, e a frase não diz que foi por meio de IA ou de ferramenta. \"I [[built]] an AI "
          "recipe app\" é self: a IA é o que foi construído, não quem construiu."),
    ("p", "other: outra pessoa, o you genérico, uma empresa, ou ninguém em particular. \"You should [[build]] an audience\"."),
    ("p", "not_act: use só quando o que está entre [[ ]] não é uma ação de fazer (um substantivo, um nome, uma "
          "expressão). \"Check my [[build]] log\". Frase geral sobre o que a IA faz não é not_act; é ai."),
    ("p", "Coluna escopo. Pergunta: de quem é o trabalho de que a frase fala?"),
    ("p", "own: o autor fazendo o próprio trabalho, inclusive construir o próprio produto. \"I [[built]] RecipePal\" é "
          "own; \"a chatbot [[wrote]] my landing page\" é own."),
    ("p", "product: o que o produto, depois de pronto, faz para os usuários dele. \"RecipePal [[writes]] your shopping list\"."),
    ("p", "general: opinião, conselho, previsão ou fala sobre terceiros. \"AI can [[write]] decent poems\"."),
    ("p", "other: nenhum dos três, ou não dá para decidir."),
    ("t", "Aba 3, V_escrita (60 frases, 1 coluna)"),
    ("p", "Coluna agente: a mesma pergunta e as mesmas opções da aba 2 (quem faz a ação do verbo entre [[ ]]?)."),
    ("t", "Aba 4, B1_filtro_HN (50 textos, 1 coluna)"),
    ("p", "Coluna is_solo. yes: o texto é fala DE ou SOBRE empreendimento solo (o autor se apresenta como solo founder, "
          "solopreneur ou indie hacker, ou o assunto é construir ou tocar um negócio de uma pessoa só). Se o autor se "
          "apresenta assim, é yes mesmo que o assunto do comentário seja outro. no: o termo aparece só de passagem."),
    ("t", "Aba 5, B2_credito (60 textos, 6 colunas)"),
    ("p", "builds_own: yes se o autor narra construir, lançar ou entregar o PRÓPRIO produto, site, negócio ou conteúdo."),
    ("p", "ai_used_own_work: yes se o autor diz que usou uma IA, de qualquer forma, no próprio trabalho. Produto que tem "
          "IA dentro não conta. Opinião sobre IA, uso por terceiros ou só intenção de usar: no."),
    ("p", "exec_ai: yes se o autor diz que a IA PRODUZIU algo dele (código, texto, design). \"Built it with Cursor\" conta. "
          "IA que só explicou, ensinou ou revisou: no."),
    ("p", "concep_ai: yes se o autor diz que usou IA para DECIDIR ou PLANEJAR o negócio (o que construir, preço, validação)."),
    ("p", "tool_named: yes se o autor nomeia uma ferramenta que NÃO é IA usada para construir ou tocar o produto (Stripe, "
          "Next.js, Figma...). Linguagens, bancos de dados e frameworks contam."),
    ("p", "ai_tone: none se ai_used_own_work = no; plain se o uso de IA é contado com naturalidade ou orgulho; hedged se "
          "o autor se desculpa, se defende ou põe ressalva por ter usado IA (\"I reviewed every line myself\")."),
    ("p", "Coerência: se ai_used_own_work = no, então exec_ai = no, concep_ai = no e ai_tone = none."),
]


AGENTE = ["self", "ai", "tool", "other", "not_act", "unclear"]
GUIA_ESCRITA = [
    ("t", "Como preencher (60 frases, 1 coluna)"),
    ("p", "Pergunta: segundo a frase, quem faz a ação do verbo entre [[ ]]? São as mesmas opções da aba V_atos."),
] + [g for g in GUIA if g[1].startswith(("ai:", "tool:", "self:", "other: outra", "not_act:"))]


def escrita():
    """Censo: ato de producao simbolica na mesma frase que um instrumento nao-IA (HN pos-choque); mais 20 com IA
    em que a regra nao roteou o ato a maquina."""
    docs, acts = load("hn")
    g = [a for a in acts if a["fam"] == "g" and a["cls"] == "symbolic" and docs[a["doc"]]["date"] >= SHOCK]
    non_ai = [a for a in g if a["sent_gen"] or a["sent_toolp"]]
    keys = {(a["doc"], a["tok_idx"]) for a in non_ai}
    ai = [a for a in g if a["sent_ai"] and a["agent_w"] != AI and (a["doc"], a["tok_idx"]) not in keys]
    rng = random.Random(42)
    items = [(a, "GEN" if a["sent_gen"] else "TOOLP") for a in non_ai] + [(a, "AI") for a in rng.sample(ai, 20)]
    rng.shuffle(items)
    texts = {r["id"]: r["text_g"] for r in load_corpus("hn")}
    rows, key = [], []
    for n, (a, st) in enumerate(items, 1):
        ctx, frase = mark(texts[a["doc"]], a)
        rows.append([n, ctx, frase, a["tok"], None, None, a["doc"], f"https://news.ycombinator.com/item?id={a['doc']}"])
        key.append({"n": n, "doc": a["doc"], "tok_idx": a["tok_idx"], "verb": a["verb"], "stratum": st,
                    "sent_gen": a["sent_gen"], "sent_toolp": a["sent_toolp"], "sent_ai": a["sent_ai"],
                    "agent": a["agent"], "agent_w": a["agent_w"], "pop_ai": len(ai)})
    with (DATA / "coding_R2_key_escrita.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(key[0]))
        w.writeheader()
        w.writerows(key)
    return rows


def folha_escrita(wb, rows):
    sheet(wb, "V_escrita", ["n", "contexto_antes", "frase (verbo entre [[ ]])", "verbo", "agente", "notes", "id", "url"],
          rows, {"A": 5, "B": 45, "C": 90, "D": 12, "E": 12, "F": 30}, {"E": AGENTE})


def guia(ws, linhas):
    ws.title = "LEIA_PRIMEIRO"
    ws.column_dimensions["A"].width = 120
    for i, (k, t) in enumerate(linhas, 1):
        c = ws.cell(i, 1, t)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        if k == "t":
            c.font = Font(bold=True, size=13)


def main():
    red = load_workbook(DATA / "coding_R2_validacao_parser_reduzida.xlsx")
    seg = load_workbook(DATA / "coding_R2_segundo_codificador.xlsx")
    vals = lambda ws: [list(r) for r in ws.iter_rows(min_row=2, values_only=True)]
    vc, va = vals(red["V_concepcao"]), vals(red["V_atos"])
    b1, b2 = vals(seg["B1_filtro_HN"]), vals(seg["B2_credito"])
    assert all(r[4] is None for r in vc) and all(c is None for r in va for c in r[4:8])
    assert all(r[2] is None for r in b1) and all(c is None for r in b2 for c in r[2:9])
    rng = random.Random(42)
    b1 = [b1[i] for i in sorted(rng.sample(range(len(b1)), 50))]
    b2 = [b2[i] for i in sorted(rng.sample(range(len(b2)), 60))]
    wb = Workbook()
    guia(wb.active, GUIA)
    h = lambda ws: [c.value for c in ws[1]]
    sheet(wb, "V_concepcao", h(red["V_concepcao"]), vc,
          {"A": 5, "B": 45, "C": 90, "D": 12, "E": 12, "F": 30}, {"E": YNU})
    # a coluna opcional `instrumento` sai: o primeiro codificador a deixou em branco
    sheet(wb, "V_atos", [x for x in h(red["V_atos"]) if x != "instrumento"], [r[:6] + r[7:] for r in va],
          {"A": 5, "B": 45, "C": 90, "D": 12, "E": 12, "F": 12, "G": 30},
          {"E": AGENTE, "F": ["own", "product", "general", "other"]})
    esc = escrita()
    folha_escrita(wb, esc)
    sheet(wb, "B1_filtro_HN", h(seg["B1_filtro_HN"])[:4] + ["id"], [r[:5] for r in b1],
          {"A": 5, "B": 90, "C": 12, "D": 30}, {"C": YNU})
    sheet(wb, "B2_credito", h(seg["B2_credito"])[:10], [r[:10] for r in b2],
          {"A": 5, "B": 90, "C": 12, "D": 18, "E": 12, "F": 12, "G": 12, "H": 12, "I": 30},
          {**{c: YNU for c in "CDEFG"}, "H": ["none", "plain", "hedged"]})
    wb.save(DATA / "coding_R2_segunda_pessoa.xlsx")
    print({w.title: w.max_row - 1 for w in wb.worksheets[1:]}, "decisoes:", 50 + 168 * 2 + len(esc) + 50 + 60 * 6)
    um = Workbook()
    guia(um.active, GUIA_ESCRITA)
    folha_escrita(um, esc)
    um.save(DATA / "coding_R2_escrita_cod1.xlsx")


if __name__ == "__main__":
    main()
