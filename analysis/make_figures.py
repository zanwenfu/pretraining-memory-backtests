"""Figures for the paper, drawn from analysis/numbers.json only."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
N = json.loads((HERE / "numbers.json").read_text())

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
})
# Okabe-Ito, colour-blind safe.
BLUE, ORANGE, GREEN, GREY, VERM, SKY = "#0072B2", "#E69F00", "#009E73", "#999999", "#D55E00", "#56B4E9"
LABEL = {"ICL": "ICL\n5-shot", "CoT": "CoT", "QLoRA48": "QLoRA\n48", "QLoRA96": "QLoRA\n96",
         "QLoRA192": "QLoRA\n192", "QLoRA384": "QLoRA\n384"}
ORDER = ["ICL", "CoT", "QLoRA48", "QLoRA96", "QLoRA192", "QLoRA384"]
SHORT = ["ICL", "CoT", "48", "96", "192", "384$^\\dagger$"]


def rate(c, s, v):
    return 100 * N[f"{c}.{s}.{v}"]["rate"]


def figure1() -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(5.5, 2.15), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # (a) The same 128 answers under three scoring rules.
    rules = [("lenient", "Score-first", BLUE),
             ("text_first", "Result-first", ORANGE),
             ("coherent", "Coherent: result = score = truth", GREEN)]
    conds = ["ICL", "QLoRA192"]
    w = 0.26
    for j, (v, lab, col) in enumerate(rules):
        xs = [i + (j - 1) * w for i in range(len(conds))]
        ys = [rate(c, "overall", v) for c in conds]
        lo = [y - 100 * N[f"{c}.overall.{v}"]["cluster95"][0] for c, y in zip(conds, ys)]
        hi = [100 * N[f"{c}.overall.{v}"]["cluster95"][1] - y for c, y in zip(conds, ys)]
        ax.bar(xs, ys, w * 0.92, color=col, label=lab, zorder=2)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor="#333333", elinewidth=0.6, capsize=1.5, zorder=3)
        for x, y in zip(xs, ys):
            ax.text(x, 3, f"{y:.1f}", ha="center", va="bottom", fontsize=6.3, color="white", rotation=90, zorder=4)
    ax.axhline(100 * N["always_home.overall"], color=GREY, lw=0.7, ls="--", zorder=1, label="Always home win")
    ax.set_xticks(range(len(conds)), ["ICL, 5-shot", "QLoRA, 192"])
    ax.set_ylim(0, 122)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_ylabel("Accuracy on 128 answers (%)")
    ax.set_title("(a) The same answers, three rules", loc="left")
    ax.legend(loc="upper center", frameon=False, handlelength=1.0, borderaxespad=0.0, fontsize=6.3, ncol=1)

    # (b) What the lenient rule counts as correct, named half.
    xs = range(len(ORDER))
    via = [N[f"{c}.named.recall"]["lenient_correct_via_exact"] for c in ORDER]
    tot = [N[f"{c}.named.recall"]["lenient_correct"] for c in ORDER]
    rest = [t - v for t, v in zip(tot, via)]
    bx.bar(xs, via, 0.62, color=VERM, label="Score line is the exact real score", zorder=2)
    bx.bar(xs, rest, 0.62, bottom=via, color=SKY, label="Any other correct answer", zorder=2)
    for x, t in zip(xs, tot):
        bx.text(x, t + 0.8, str(t), ha="center", fontsize=6.5)
    bx.axhline(64 * N["always_home.named"], color=GREY, lw=0.7, ls="--", zorder=1, label="Always home win")
    bx.set_xticks(list(xs), SHORT)
    bx.set_xlabel("ICL, CoT, then QLoRA by training size", fontsize=7.5)
    bx.set_ylim(0, 66)
    bx.set_yticks([0, 16, 32, 48, 64])
    bx.set_ylabel("Correct under score-first rule\n(of 64 named matches)")
    bx.set_title("(b) Where the score-first credit comes from", loc="left")
    bx.legend(loc="upper left", frameon=False, handlelength=1.0, borderaxespad=0.1, fontsize=6.4)

    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "fig1_rules_and_recall.pdf", bbox_inches="tight")
    plt.close(fig)


def figure2() -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(5.5, 2.0), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # (a) Exact real score written, by condition and half, against chance.
    xs = range(len(ORDER))
    w = 0.36
    for j, (s, lab, col) in enumerate([("named", "Named", BLUE), ("anon", "Names masked", ORANGE)]):
        ys = [100 * N[f"{c}.{s}.recall"]["exact"] / 64 for c in ORDER]
        lo = [y - 100 * N[f"{c}.{s}.recall"]["exact_wilson"][0] for c, y in zip(ORDER, ys)]
        hi = [100 * N[f"{c}.{s}.recall"]["exact_wilson"][1] - y for c, y in zip(ORDER, ys)]
        px = [x + (j - 0.5) * w for x in xs]
        ax.bar(px, ys, w * 0.92, color=col, label=lab, zorder=2)
        ax.errorbar(px, ys, yerr=[lo, hi], fmt="none", ecolor="#333333", elinewidth=0.6, capsize=1.3, zorder=3)
    ax.axhspan(0, 100 * N["chance_exact.best_constant_oracle"], color="#dddddd", zorder=0, lw=0,
               label="Best constant guess")
    ax.set_xticks(list(xs), SHORT)
    ax.set_xlabel("ICL, CoT, then QLoRA by training size", fontsize=7.5)
    ax.set_ylim(0, 90)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylabel("Exact real 2022 score (%)")
    ax.set_title("(a) Recall of the real score", loc="left")
    ax.legend(loc="upper left", frameon=False, handlelength=1.0, fontsize=6.3, ncol=1)

    # (b) Disagreements on the named half: which field was right?
    ys = list(range(len(ORDER)))[::-1]
    for y, c in zip(ys, ORDER):
        d = N[f"{c}.named.disagree"]
        segs = [(d["score_right"], VERM), (d["text_right"], BLUE), (d["neither"], "#cccccc")]
        left = 0
        for v, col in segs:
            bx.barh(y, v, left=left, color=col, height=0.62, zorder=2)
            if v >= 3:
                bx.text(left + v / 2, y, str(v), ha="center", va="center", fontsize=6.2,
                        color="white" if col != "#cccccc" else "#333333")
            left += v
    bx.set_yticks(ys, ["ICL", "CoT", "QLoRA-48", "QLoRA-96", "QLoRA-192", "QLoRA-384$^\\dagger$"])
    bx.set_xlim(0, 52)
    bx.set_xlabel("Answers whose result and score disagree")
    bx.set_title("(b) Which field was right", loc="left")
    from matplotlib.patches import Patch
    bx.legend(handles=[Patch(color=VERM, label="Score"), Patch(color=BLUE, label="Stated result"),
                       Patch(color="#cccccc", label="Neither")], loc="upper right", frameon=False, fontsize=6.3,
              handlelength=1.0, title="Right field", title_fontsize=6.4)

    fig.tight_layout(w_pad=1.0)
    fig.savefig(OUT / "fig2_recall_and_direction.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    figure1()
    figure2()
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
