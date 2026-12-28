#!/usr/bin/env python3
"""
make_figures_revision.py — figuras novas da revisao SSHO, a partir dos JSONs de resultados.

  Fig S (serie):  data/timing_users_hn.json  -> figuras/fig_series_its.{png,pdf}
      (a) % de documentos que mencionam uma ferramenta de IA, por trimestre
      (b) % dos atos de competencia atribuidos a maquina (IA) e a ferramentas nao-IA (placebo)
      Marcadores: ChatGPT (30 Nov 2022) e inicio de 2025 (ferramentas agenticas). Ajuste
      segmentado (OLS em dois segmentos) desenhado em linha fina.

  Fig P (polos):  data/control_tool_hn{,_early,_late}.json -> figuras/fig_three_poles.{png,pdf}
      Layout FIXO entre paineis: os tres polos ocupam sempre os mesmos vertices; cada verbo
      de oficio fica a uma distancia do seu polo dominante proporcional a (1 - fracao de
      inicializacoes em que co-clusteriza com ele); verbos sem polo estavel (<50%) ficam no
      centro, em cinza. Tamanho do polo = raiz da forca do no no grafo podado. Linhas finas
      verbo->polo com opacidade = fracao (so >= 15%). Tres paineis: antes; depois, 2022-12 a
      2024-12; depois, 2025-01 a 2026-06.  Variante 2 paineis (antes / depois inteiro):
      figuras/fig_three_poles_2panel.{png,pdf}.

Paleta validada (dataviz): self #2a78d6, maquina #eb6834, ferramenta #1baf7a; texto #0b0b0b/#52514e.
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "figuras"
C = {"self": "#2a78d6", "ai": "#eb6834", "tool": "#1baf7a", "ink": "#0b0b0b", "ink2": "#52514e",
     "muted": "#9a998f", "grid": "#e6e5e0", "surface": "#ffffff"}
S, A, T = "<SELF>", "<AI>", "<TOOL>"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": C["ink2"],
                     "axes.labelcolor": C["ink"], "xtick.color": C["ink2"], "ytick.color": C["ink2"],
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
MM = 1 / 25.4


# ----------------------------------------------------------------------------- Fig S
def fig_series():
    R = json.load((HERE / "data" / "timing_users_hn.json").open())
    q = R["quarterly"]
    labels = [r["q"] for r in q]
    x = np.arange(len(q))
    ment = np.array([r["mentions_ai"] * 100 for r in q])
    ai = np.array([r["ai_act_share"] * 100 for r in q])
    tool = np.array([r["tool_act_share"] * 100 for r in q])
    i_shock = labels.index("2022Q4")
    i_2025 = labels.index("2025Q1")

    fig, axes = plt.subplots(1, 2, figsize=(190 * MM, 78 * MM), dpi=300)
    for ax, y, title, unit in ((axes[0], ment, "(a) Documents that mention an AI tool", "% of documents"),
                               (axes[1], None, "(b) Competence acts attributed to an instrument", "% of competence acts")):
        ax.set_facecolor(C["surface"])
        ax.grid(axis="y", color=C["grid"], linewidth=0.5)
        ax.set_axisbelow(True)
        for xi, lab, style in ((i_shock - 0.5, "ChatGPT\n30 Nov 2022", "--"), (i_2025 - 0.5, "agentic coding\ntools, 2025", ":")):
            ax.axvline(xi, color=C["ink2"], linewidth=0.7, linestyle=style)
        ax.set_xticks([i for i, l in enumerate(labels) if l.endswith("Q1")])
        ax.set_xticklabels([l[:4] for l in labels if l.endswith("Q1")])
        ax.set_xlim(-0.6, len(q) - 0.4)
        ax.set_title(title, loc="left", fontsize=8.5, color=C["ink"], pad=6)
        ax.set_ylabel(unit, fontsize=7.5)
        ax.tick_params(length=2, labelsize=7)

    def seg_fit(ax, y, color):
        for lo, hi in ((0, i_shock), (i_shock, len(y))):
            xs, ys = x[lo:hi], y[lo:hi]
            if len(xs) >= 3:
                b, a = np.polyfit(xs, ys, 1)
                ax.plot(xs, a + b * xs, color=color, linewidth=0.8, alpha=0.45)

    ax = axes[0]
    ax.plot(x, ment, color=C["ai"], linewidth=1.6, marker="o", markersize=2.8, markerfacecolor=C["surface"], markeredgewidth=1.0)
    seg_fit(ax, ment, C["ai"])
    ax.annotate(f"{ment[-1]:.0f}%", (x[-1], ment[-1]), textcoords="offset points", xytext=(4, 0), va="center", fontsize=7, color=C["ink"])
    ax.annotate(f"{ment[i_shock]:.0f}%", (x[i_shock], ment[i_shock]), textcoords="offset points", xytext=(4, 4), fontsize=7, color=C["ink2"])
    ax.set_ylim(0, ment.max() * 1.22)
    ax.text(i_shock - 0.9, ax.get_ylim()[1] * 0.98, "ChatGPT\n30 Nov 2022", ha="right", va="top", fontsize=7, color=C["ink2"])
    ax.text(i_2025 - 0.9, ax.get_ylim()[1] * 0.70, "agentic\ncoding\ntools", ha="right", va="top", fontsize=7, color=C["ink2"])

    ax = axes[1]
    ax.plot(x, ai, color=C["ai"], linewidth=1.6, marker="o", markersize=2.8, markerfacecolor=C["surface"], markeredgewidth=1.0, label="machine (AI tool)")
    ax.plot(x, tool, color=C["tool"], linewidth=1.6, marker="s", markersize=2.6, markerfacecolor=C["surface"], markeredgewidth=1.0, label="non-AI tool (placebo)")
    seg_fit(ax, ai, C["ai"])
    ax.annotate(f"{ai[-1]:.1f}%", (x[-1], ai[-1]), textcoords="offset points", xytext=(4, 0), va="center", fontsize=7, color=C["ink"])
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 1.0))
    ax.set_ylim(0, max(ai.max(), tool.max()) * 1.28)
    fig.text(0.01, 0.015, "Hacker News, documents selected by nine markers of solo enterprise, quarterly, 2019Q1 to 2026Q2 (2026Q2 partial, to 10 June).\n"
             "Thin lines: separate linear fits before and after 30 Nov 2022. Effective agent includes delegation (\"I used X to build\" is attributed to X).",
             fontsize=7, color=C["ink2"], ha="left", va="bottom", linespacing=1.3)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(OUT / "fig_series_its.png", dpi=300)
    fig.savefig(OUT / "fig_series_its.pdf")
    plt.close(fig)
    print("fig_series_its ok")


# ----------------------------------------------------------------------------- Fig P
POLE_POS = {S: (0.5, 0.86), A: (0.10, 0.10), T: (0.90, 0.10)}
ARC = {S: (math.radians(215), math.radians(325)), A: (math.radians(8), math.radians(92)), T: (math.radians(88), math.radians(172))}
CENTER = (0.5, 0.42)
POLE_LABEL = {S: "self", A: "machine", T: "tool"}
POLE_COLOR = {S: C["self"], A: C["ai"], T: C["tool"]}


def place_verbs(table):
    """Devolve {verbo: (x, y)} e {verbo: (polo_dominante|None, frac_dom, fracs)} com layout fixo:
    cada polo tem um arco fixo de angulos; os verbos do polo se distribuem nele, a uma distancia
    d = base(n) + 0.40 * (1 - fracao), de modo que 100% fica mais perto que 50%."""
    groups = {S: [], A: [], T: [], None: []}
    info = {}
    for v, row in table.items():
        f = row["frac"]
        top = max((S, A, T), key=lambda k: f[k])
        if f[top] >= 0.5:
            groups[top].append(v)
            info[v] = (top, f[top], f)
        else:
            groups[None].append(v)
            info[v] = (None, f[top], f)
    pos = {}
    for pole, verbs in groups.items():
        verbs = sorted(verbs, key=lambda v: (-info[v][1], v))
        n = len(verbs)
        if pole is None:
            cols = 3
            for i, v in enumerate(verbs):
                r, c = divmod(i, cols)
                pos[v] = (CENTER[0] + (c - (min(n, cols) - 1) / 2) * 0.27, CENTER[1] + 0.10 - r * 0.075)
            continue
        px, py = POLE_POS[pole]
        a0, a1 = ARC[pole]
        for i, v in enumerate(verbs):
            ang = (a0 + a1) / 2 if n == 1 else a0 + (a1 - a0) * i / (n - 1)
            d = 0.17 + 0.02 * max(n - 1, 0) + 0.40 * (1 - info[v][1]) + (0.09 if (n > 2 and i % 2) else 0.0)
            pos[v] = (px + d * math.cos(ang), py + d * math.sin(ang))
    return pos, info


def draw_panel(ax, P, title):
    table, ns = P["table"], P["node_stats_pruned"]
    pos, info = place_verbs(table)
    ax.set_xlim(-0.10, 1.10)
    ax.set_ylim(-0.08, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=8.5, color=C["ink"], pad=4)
    # arestas verbo -> polo (fracao >= 0.15)
    for v, (x, y) in pos.items():
        for pole in (S, A, T):
            f = info[v][2][pole]
            if f >= 0.15:
                px, py = POLE_POS[pole]
                ax.plot([x, px], [y, py], color=POLE_COLOR[pole], linewidth=0.6 + 1.2 * f, alpha=0.15 + 0.55 * f, zorder=1, solid_capstyle="round")
    # polos
    for pole in (S, A, T):
        strength = ns[pole][2]
        r = 0.02 + 0.055 * math.sqrt(strength / 8422) if strength else 0.0
        px, py = POLE_POS[pole]
        if strength:
            ax.add_patch(plt.Circle((px, py), r, color=POLE_COLOR[pole], zorder=3, linewidth=0))
        else:
            ax.add_patch(plt.Circle((px, py), 0.02, facecolor="none", edgecolor=POLE_COLOR[pole], linestyle=(0, (2, 2)), zorder=3, linewidth=0.8))
        txt = f"{POLE_LABEL[pole]}\n{strength:,}" if strength else f"{POLE_LABEL[pole]}\nabsent"
        if pole == S:
            ax.text(px + r + 0.03, py, txt, ha="left", va="center", fontsize=7, color=C["ink"], zorder=4, linespacing=1.1)
        else:
            ax.text(px, py - r - 0.04, txt, ha="center", va="top", fontsize=7, color=C["ink"], zorder=4, linespacing=1.1)
    # verbos
    order = {}
    for v, (x, y) in pos.items():
        top, f, _ = info[v]
        col = POLE_COLOR[top] if top else C["muted"]
        ax.plot(x, y, marker="o", markersize=3.2, color=col, zorder=5, markeredgewidth=0)
        k = order.setdefault(top, 0)
        order[top] = k + 1
        up = (k % 2 == 0) if top else True
        ax.annotate(v, (x, y), textcoords="offset points", xytext=(0, 3.5 if up else -3.5), ha="center",
                    va="bottom" if up else "top", fontsize=6.3, color=C["ink"] if top else C["ink2"], zorder=6)


def fig_poles(files, titles, out, width_mm):
    Ps = []
    for f, key in files:
        R = json.load((HERE / "data" / f).open())
        Ps.append(R["periods"][key])
    fig, axes = plt.subplots(1, len(Ps), figsize=(width_mm * MM, 72 * MM), dpi=300)
    if len(Ps) == 1:
        axes = [axes]
    for ax, P, t in zip(axes, Ps, titles):
        draw_panel(ax, P, t)
    fig.text(0.01, 0.01, "Pole positions are identical in every panel. A verb sits nearer its pole the larger the share of 20 Louvain initializations in which it "
             "falls in that pole's community (100%: adjacent; 50%: far); verbs below 50% with every pole sit grey in the centre. Pole size: node strength in the pruned graph; "
             "dashed circle: node absent. Line opacity: co-membership share (drawn from 15%).", fontsize=5.6, color=C["ink2"], ha="left", wrap=True)
    fig.tight_layout(rect=(0, 0.10, 1, 0.98))
    fig.savefig(OUT / f"{out}.png", dpi=300)
    fig.savefig(OUT / f"{out}.pdf")
    plt.close(fig)
    print(out, "ok")



def fig_dots(files, titles, out, width_mm):
    Ps = [json.load((HERE / "data" / f).open())["periods"][k] for f, k in files]
    last = Ps[-1]["table"]
    # ordem das linhas: grupo do polo dominante no ultimo painel (self, machine, tool, none), depois fracao
    def key(v):
        f = last.get(v, {}).get("frac")
        if not f:
            return (4, 0, v)
        top = max((S, A, T), key=lambda k: f[k])
        g = {S: 0, A: 1, T: 2}[top] if f[top] >= 0.5 else 3
        return (g, -f[top], v)
    verbs = sorted({v for P in Ps for v in P["table"]}, key=key)
    y = {v: i for i, v in enumerate(verbs)}
    fig, axes = plt.subplots(1, len(Ps), figsize=(width_mm * MM, (30 + 4.2 * len(verbs)) * MM), dpi=300, sharey=True)
    mk = {S: ("o", C["self"], "self"), A: ("s", C["ai"], "machine"), T: ("^", C["tool"], "non-AI tool")}
    for ax, P, t in zip(axes, Ps, titles):
        tb, ns = P["table"], P["node_stats_pruned"]
        ax.set_xlim(-4, 104)
        ax.set_ylim(len(verbs) - 0.4, -0.6)
        ax.grid(axis="x", color=C["grid"], linewidth=0.5)
        ax.set_axisbelow(True)
        for v in verbs:
            yy = y[v]
            ax.axhline(yy, color=C["grid"], linewidth=0.4, zorder=0)
            if v not in tb:
                ax.text(0, yy, "absent", fontsize=5.8, color=C["muted"], va="center", ha="left")
                continue
            f = tb[v]["frac"]
            for pole in (S, A, T):
                m, col, _ = mk[pole]
                val = f[pole] * 100
                if val > 0:
                    ax.plot(val, yy, marker=m, markersize=4.2, color=col, markeredgecolor=C["surface"], markeredgewidth=0.6, zorder=3, linestyle="none")
                else:
                    ax.plot(val, yy, marker=m, markersize=2.6, color=col, alpha=0.35, zorder=2, linestyle="none", markeredgewidth=0)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0", "25", "50", "75", "100%"], fontsize=6.5)
        ax.tick_params(length=2)
        ax.axvline(50, color=C["ink2"], linewidth=0.5, linestyle=":")
        strength = "node strength: " + " · ".join(f"{ns[p][2]:,}" if ns[p][2] else "absent" for p in (S, A, T))
        ax.set_title(f"{t}\n{strength}", loc="left", fontsize=7, color=C["ink"], pad=5)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(list(y.values()))
    axes[0].set_yticklabels(verbs, fontsize=7)
    axes[0].tick_params(axis="y", length=0)
    handles = [plt.Line2D([], [], marker=mk[p][0], color=mk[p][1], linestyle="none", markersize=4.5, label=mk[p][2]) for p in (S, A, T)]
    axes[-1].legend(handles=handles, frameon=False, fontsize=6.5, loc="lower right")
    fig.text(0.01, 0.012, "Share of 20 Louvain initializations in which the verb falls in the same community as each pole (x axis). Dotted line: 50%. Faint markers: 0%.\n"
             "Subtitle: node strength of self, machine and non-AI tool in the pruned graph. Rows ordered by the verb's dominant pole in panel (c).",
             fontsize=5.8, color=C["ink2"], ha="left", va="bottom", linespacing=1.3)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / f"{out}.png", dpi=300)
    fig.savefig(OUT / f"{out}.pdf")
    plt.close(fig)
    print(out, "ok")


if __name__ == "__main__":
    fig_dots([("control_tool_hn.json", "PRE"), ("control_tool_hn_early.json", "POS"), ("control_tool_hn_late.json", "POS")],
             ["(a) Before: May 2019 to Nov 2022", "(b) After: Dec 2022 to Dec 2024", "(c) After: Jan 2025 to Jun 2026"],
             "fig_three_poles_dots", 190)
    fig_series()
    fig_poles([("control_tool_hn.json", "PRE"), ("control_tool_hn_early.json", "POS"), ("control_tool_hn_late.json", "POS")],
              ["(a) Before: May 2019 to Nov 2022", "(b) After: Dec 2022 to Dec 2024", "(c) After: Jan 2025 to Jun 2026"],
              "fig_three_poles", 190)
    fig_poles([("control_tool_hn.json", "PRE"), ("control_tool_hn.json", "POS")],
              ["(a) Before: May 2019 to Nov 2022", "(b) After: Dec 2022 to Jun 2026"],
              "fig_three_poles_2panel", 150)
