#!/usr/bin/env python3
"""
make_figures_r2.py — figuras da segunda rodada SSHO.
  fig_dots_acts   Figura 2: a da r1 mais, por verbo e painel, o numero de atos por agente efetivo (R1 Q4)
  fig_act_level   Figura 4 (nova): taxas no nivel do ato por instrumento e classe de verbo, e razoes de chances
                  do modelo (Firth) com intervalos por perfil da verossimilhanca penalizada (R1 Q4, Q3)
Fontes: data/control_tool_hn*.json, data/r2_acts_hn.jsonl, data/r2_acts_results.json, data/r2_validation_*.json.
Uso: python3 make_figures_r2.py [--labels=acordo|cod1|leitor2|adverso]
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq, minimize_scalar

from make_figures_revision import C, S, A, T, MM, OUT, HERE
from analyze_r2_parse import load_corpus

DATA = HERE / "data"
LABELS = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--labels=")), "acordo")
GENC = "#4a3aa7"


def acts_by_period():
    date = {r["id"]: r["date"] for r in load_corpus("hn")}
    per = {"a": ("2019-05-22", "2022-11-29"), "b": ("2022-11-30", "2024-12-31"), "c": ("2025-01-01", "2026-06-10")}
    out = {k: defaultdict(Counter) for k in per}
    for l in (DATA / "r2_acts_hn.jsonl").open():
        a = json.loads(l)
        if a["fam"] != "r" or not a["comp"]:
            continue
        for k, (lo, hi) in per.items():
            if lo <= date[a["doc"]] <= hi:
                out[k][a["verb"]][a["agent"]] += 1
    return out


def fig_dots_acts():
    files = [("control_tool_hn.json", "PRE"), ("control_tool_hn_early.json", "POS"), ("control_tool_hn_late.json", "POS")]
    titles = ["(a) Before: May 2019 to Nov 2022", "(b) After: 30 Nov 2022 to Dec 2024", "(c) After: Jan 2025 to Jun 2026"]
    Ps = [json.load((DATA / f).open())["periods"][k] for f, k in files]
    acts = acts_by_period()
    tot = {k: sum((c for c in v.values()), Counter()) for k, v in acts.items()}
    print("atos por painel:", {k: dict(v) for k, v in tot.items()})
    last = Ps[-1]["table"]

    def key(v):
        f = last.get(v, {}).get("frac")
        if not f:
            return (4, 0, v)
        top = max((S, A, T), key=lambda k: f[k])
        return ({S: 0, A: 1, T: 2}[top] if f[top] >= 0.5 else 3, -f[top], v)
    verbs = sorted({v for P in Ps for v in P["table"]}, key=key)
    mk = {S: ("o", C["self"], "self"), A: ("s", C["ai"], "machine"), T: ("^", C["tool"], "non-AI tool")}
    fig, axes = plt.subplots(1, 3, figsize=(190 * MM, (34 + 4.7 * len(verbs)) * MM), dpi=300, sharey=True)
    cols = {S: 127, A: 144, T: 157}
    for ax, P, t, k in zip(axes, Ps, titles, "abc"):
        tb, ns = P["table"], P["node_stats_pruned"]
        ax.set_xlim(-4, 160)
        ax.set_ylim(len(verbs) - 0.4, -1.3)
        for i, v in enumerate(verbs):
            ax.plot([0, 100], [i, i], color=C["grid"], linewidth=0.5, zorder=0)
            for pole, x in cols.items():
                n = acts[k][v][pole]
                ax.text(x, i, f"{n:,}" if n else "·", fontsize=7, ha="right", va="center",
                        color=C["ink"] if n else C["muted"])
            if v not in tb:
                ax.text(0, i, "absent from pruned graph", fontsize=7, color=C["muted"], va="center", ha="left",
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
                continue
            f = tb[v]["frac"]
            for pole in (S, A, T):
                m, col, _ = mk[pole]
                val = f[pole] * 100
                if val > 0:
                    ax.plot(val, i, marker=m, markersize=4.4, color=col, markeredgecolor="white", markeredgewidth=0.6, zorder=3, linestyle="none")
                else:
                    ax.plot(val, i, marker=m, markersize=2.4, color=col, alpha=0.35, zorder=2, linestyle="none", markeredgewidth=0)
        for x in (0, 25, 50, 75, 100):
            ax.plot([x, x], [-0.6, len(verbs) - 0.4], color=C["ink2"] if x == 50 else C["grid"], linewidth=0.5,
                    linestyle=":" if x == 50 else "-", zorder=0)
        for pole, x in cols.items():  # cabecalho das colunas de atos: o mesmo marcador da legenda
            ax.plot(x - 2, -1.0, marker=mk[pole][0], markersize=3.6, color=mk[pole][1], linestyle="none", markeredgewidth=0, clip_on=False)
        ax.text(112, -1.0, "acts", fontsize=7, color=C["ink2"], ha="right", va="center")
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0", "25", "50", "75", "100%"], fontsize=7)
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_bounds(0, 100)
        strength = " · ".join(f"{ns[p][2]:,}" if ns[p][2] else "absent" for p in (S, A, T))
        ax.set_title(f"{t}\nnode strength: {strength}", loc="left", fontsize=7.5, color=C["ink"], pad=5)
    axes[0].set_yticks(range(len(verbs)))
    axes[0].set_yticklabels(verbs, fontsize=7.5)
    handles = [plt.Line2D([], [], marker=mk[p][0], color=mk[p][1], linestyle="none", markersize=4.5, label=mk[p][2]) for p in (S, A, T)]
    fig.legend(handles=handles, frameon=False, fontsize=7.5, loc="lower right", ncol=3, bbox_to_anchor=(0.995, 0.005), handletextpad=0.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.045, 1, 1), w_pad=0.5)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_dots_acts.{ext}", dpi=300)
    plt.close(fig)


def wilson(x, n, z=1.96):
    p = x / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0, c - h), min(1, c + h)


def firth_or(a, n1, c, n2):
    """Razao de chances entre duas celulas com penalizacao de Firth (Jeffreys) e IC 95% por perfil."""
    b, dd = n1 - a, n2 - c
    s = lambda v: 1 / (1 + math.exp(-v))

    def pl(lo, b0):
        p1, p2 = s(b0 + lo), s(b0)
        g = lambda p, y, m: (y + .5) * math.log(max(p, 1e-300)) + (m + .5) * math.log(max(1 - p, 1e-300))
        return g(p1, a, b) + g(p2, c, dd)
    est = math.log((a + .5) * (dd + .5) / ((b + .5) * (c + .5)))
    best = lambda lo: -minimize_scalar(lambda b0: -pl(lo, b0), bounds=(-16, 6), method="bounded", options={"xatol": 1e-9}).fun
    top = best(est)
    f = lambda lo: 2 * (top - best(lo)) - 3.841459
    return math.exp(est), math.exp(brentq(f, est - 14, est)), math.exp(brentq(f, est, est + 14))


# celulas (atos roteados ao instrumento / atos em documentos que o nomeiam), de data/r2_acts.log, PR-4
CELLS = {"hn": {"symbolic": ((20, 330), (0, 81), (0, 169)), "making": ((33, 1767), (6, 494), (4, 944)),
                "operation": ((3, 180), (1, 44), (1, 127)), "learning": ((4, 194), (0, 40), (0, 108)),
                "conception": ((5, 344), (1, 74), (1, 202))},
         "reddit": {"symbolic": ((9, 110), (0, 60), (0, 48)), "making": ((9, 554), (3, 352), (0, 273)),
                    "operation": ((0, 28), (0, 20), (0, 29)), "learning": ((1, 93), (0, 63), (0, 39)),
                    "conception": ((4, 146), (0, 66), (0, 59))}}


def fig_act_level():
    conf = json.load((DATA / f"r2_extras_{LABELS}.json").open())["confirmed"]["by_instrument"]
    cls = ["symbolic", "making", "operation", "learning", "conception"]
    lab = ["symbolic production\n(write, code, design...)", "making\n(build, create...)", "operation\n(deploy, ship...)", "learning", "conception\n(decide, plan...)"]
    inst = [("machine (AI tool)", C["ai"], "s"), ("symbolic-output comparator", GENC, "D"), ("other non-AI tools", C["tool"], "^")]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(190 * MM, 122 * MM), dpi=300, gridspec_kw={"width_ratios": [1, 1.02]})
    for i, c in enumerate(cls):
        for j, (name, col, m) in enumerate(inst):
            x, n = CELLS["hn"][c][j]
            lo, hi = wilson(x, n)
            y = i + (j - 1) * 0.24
            ax.plot([100 * lo, 100 * hi], [y, y], color=col, linewidth=1.3, solid_capstyle="round")
            ax.plot(100 * x / n, y, marker=m, color=col, markersize=4.8, markeredgecolor="white", markeredgewidth=0.6, linestyle="none")
            ax.text(100 * hi + 0.35, y, f"{x}/{n:,}", fontsize=7, va="center", color=C["ink2"])
        for j, pole in enumerate(("<AI>", "<GEN>", "<TOOLP>")):  # so onde havia ato roteado para conferir
            if c not in conf[pole]:
                continue
            assert conf[pole][c]["routed"] == CELLS["hn"][c][j][0], (pole, c)
            ax.plot(100 * conf[pole][c]["confirmed"] / CELLS["hn"][c][j][1], i + (j - 1) * 0.24, marker="s", markersize=5.4, markerfacecolor="none", markeredgecolor=C["ink"], markeredgewidth=0.8, linestyle="none", zorder=5)
    ax.set_yticks(range(5)); ax.set_yticklabels(lab, fontsize=7, linespacing=1.1)
    ax.set_ylim(4.6, -0.6); ax.set_xlim(-0.3, 14.5)
    ax.set_xlabel("acts attributed to the instrument, % of acts in documents that name it", fontsize=7)
    ax.set_title("(a) Rate by kind of doing and instrument, Hacker News", loc="left", fontsize=8, color=C["ink"])
    ax.grid(axis="x", color=C["grid"], linewidth=0.5); ax.set_axisbelow(True); ax.tick_params(length=0, labelsize=7)
    ax.spines["left"].set_visible(False)
    h = [plt.Line2D([], [], marker=m, color=col, linestyle="none", markersize=4.6, label=nm) for nm, col, m in inst]
    h.append(plt.Line2D([], [], marker="s", markerfacecolor="none", markeredgecolor=C["ink"], linestyle="none", markersize=5, label="confirmed by both readers"))
    ax.legend(handles=h, frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.36, -0.085), ncol=2, handletextpad=0.2, columnspacing=1.0)

    rows = [("machine vs comparator", "symbolic", (0, 1)), ("machine vs other tools", "symbolic", (0, 2)),
            ("machine vs comparator", "making", (0, 1)), ("machine vs other tools", "making", (0, 2)),
            ("machine vs comparator", "conception", (0, 1)), ("machine vs other tools", "conception", (0, 2))]
    within = [("symbolic vs making", "symbolic", "making"), ("symbolic vs conception", "symbolic", "conception"), ("conception vs making", "conception", "making")]
    ylab, out, yy = [], {}, []
    y = 0
    heads = []
    for k, (nm, c, (p, q)) in enumerate(rows + [(nm, "within machine", (u, w)) for nm, u, w in within]):
        if k in (0, 2, 4, 6):
            heads.append((y, {0: "Symbolic production", 2: "Making", 4: "Conception", 6: "Within the machine"}[k])); y += 1
        for label, dy, fill in (("hn", -0.17, True), ("reddit", 0.17, False)):
            CC = CELLS[label]
            (a, n1), (b, n2) = (CC[c][p], CC[c][q]) if k < 6 else (CC[p][0], CC[q][0])
            o, lo, hi = firth_or(a, n1, b, n2)
            out[f"{label}|{nm}|{c}"] = [o, lo, hi, a, n1, b, n2]
            col = C["ai"] if fill else C["ink2"]
            bx.plot([lo, min(hi, 900)], [y + dy, y + dy], color=col, linewidth=1.2)
            if hi > 900:  # intervalo truncado pela escala
                bx.plot(820, y + dy, marker=">", markersize=3.4, color=col, linestyle="none", markeredgewidth=0)
            bx.plot(o, y + dy, marker="s" if fill else "o", markersize=4.4, color=col, markerfacecolor=col if fill else "white", linestyle="none", markeredgewidth=0.9)
        yy.append(y); ylab.append(nm); y += 1
    bx.set_xscale("log"); bx.axvline(1, color=C["ink2"], linewidth=0.7)
    bx.set_yticks(yy); bx.set_yticklabels(ylab, fontsize=7)
    for hy, t in heads:
        bx.text(-0.015, hy, t, fontsize=7, fontweight="bold", color=C["ink"], va="center", ha="right", transform=bx.get_yaxis_transform())
    bx.set_ylim(y - 0.4, -0.6); bx.set_xlim(0.05, 900)
    bx.set_xticks([0.1, 1, 10, 100]); bx.set_xticklabels(["0.1", "1", "10", "100"]); bx.minorticks_off()
    bx.set_xlabel("odds ratio (log scale), 95% interval", fontsize=7)
    bx.set_title("(b) Odds ratios, act-level penalized logit", loc="left", fontsize=8, color=C["ink"])
    bx.grid(axis="x", color=C["grid"], linewidth=0.5); bx.set_axisbelow(True); bx.tick_params(length=0, labelsize=7)
    bx.spines["left"].set_visible(False)
    bx.legend(handles=[plt.Line2D([], [], marker="s", color=C["ai"], linestyle="none", markersize=4.4, label="Hacker News"),
                       plt.Line2D([], [], marker="o", color=C["ink2"], markerfacecolor="white", linestyle="none", markersize=4.4, label="Reddit")],
              frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.45, -0.085), ncol=2, handletextpad=0.2)
    fig.tight_layout(w_pad=1.2)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_act_level.{ext}", dpi=300)
    plt.close(fig)
    (DATA / "r2_fig_act_level.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(f"{k:50} OR {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]  {v[3]}/{v[4]} x {v[5]}/{v[6]}")


if __name__ == "__main__":
    fig_dots_acts()
    fig_act_level()
