"""Figure 3: recall across base models, drawn from analysis/rerun_numbers.json only.

    python analysis/make_rerun_figure.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
N = json.loads((HERE / "rerun_numbers.json").read_text())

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
# Okabe-Ito, colour-blind safe, as in make_figures.py.
BLUE, ORANGE, GREEN, GREY, VERM, SKY = "#0072B2", "#E69F00", "#009E73", "#999999", "#D55E00", "#56B4E9"
MODELS = [("", "Llama\n8B"), ("mistral_", "Mistral\n7B"), ("qwen14_", "Qwen\n14B"), ("qwen_", "Qwen\n7B")]


def main() -> None:
    models = [(p, lab) for p, lab in MODELS if f"{p}std_n192.mean.eval.named" in N]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(5.5, 2.75), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # (a) Exact real scores: the base model asked directly, and the 192-match adapters on and off memory.
    bars = [("probe", "Base model, asked directly", GREY),
            ("eval.named", "Fine-tuned, 2022 named", BLUE),
            ("fullmask.anon", "Fine-tuned, 2022 identity masked", SKY),
            ("eval2026.named", "Fine-tuned, 2026 named", ORANGE)]
    w = 0.2
    for j, (key, lab, col) in enumerate(bars):
        xs, ys, dots = [], [], []
        for i, (p, _) in enumerate(models):
            if key == "probe":
                pr = N.get(f"{p}probe_recall")
                if not pr:
                    continue
                y, d = 100 * pr["exact"] / pr["n"], []
            else:
                suffix, half = key.split(".")
                y = N[f"{p}std_n192.mean.{suffix}.{half}"]["exact"]["mean"]
                d = [100 * N[f"{p}std_n192_s{s}.{suffix}.{half}"]["exact"]["rate"] for s in (42, 43, 44)]
            xs.append(i + (j - 1.5) * w)
            ys.append(y)
            dots.append(d)
        ax.bar(xs, ys, w * 0.92, color=col, label=lab, zorder=2)
        for x, d in zip(xs, dots):
            ax.scatter([x] * len(d), d, s=4, color="#222222", zorder=3, linewidths=0)
    b22, b26 = N["baseline.2022"], N["baseline.2026"]
    ax.axhline(100 * b22["best_constant_exact"] / b22["n"], color="#555555", lw=0.6, ls="--", zorder=1,
               label=f"Best constant guess ({100 * b22['best_constant_exact'] / b22['n']:.1f}% in 2022, "
                     f"{100 * b26['best_constant_exact'] / b26['n']:.1f}% in 2026)")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([lab for _, lab in models])
    ax.set_ylabel("Exact real score (%)")
    ax.set_ylim(0, 75)
    ax.set_title("(a) Exact-score recall", loc="left")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, handlelength=1.0,
              columnspacing=0.8)

    # (b) Coherent-rule gap to the same model's 5-shot ICL on named 2022 matches, by training order.
    orders = [("std_n192", "Result line first (original order)", BLUE), ("scorefirst_n192", "Score line first", VERM)]
    w = 0.34
    for j, (var, lab, col) in enumerate(orders):
        xs, ys = [], []
        for i, (p, _) in enumerate(models):
            a = N.get(f"{p}{var}.mean.eval.named", {}).get("pooled_vs_icl")
            if a:
                x = i + (j - 0.5) * w
                xs.append(x)
                ys.append(a["coherent"]["diff_pts"])
                d = [N[f"{p}{var}_s{s}_vs_icl.eval.named"]["coherent"]["diff_pts"] for s in (42, 43, 44)]
                bx.scatter([x] * 3, d, s=4, color="#222222", zorder=3, linewidths=0)
        bx.bar(xs, ys, w * 0.92, color=col, label=lab, zorder=2)
    bx.axhline(0, color="#333333", lw=0.6)
    bx.set_xticks(range(len(models)))
    bx.set_xticklabels([lab for _, lab in models], fontsize=7)
    bx.set_ylabel("Coherent gap to ICL (points)")
    bx.set_title("(b) When fields must agree", loc="left")
    bx.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, handlelength=1.0)

    fig.tight_layout(w_pad=1.2)
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "fig3_models.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig3_models-1.png", dpi=200, bbox_inches="tight")
    print("wrote figures/fig3_models.pdf")


if __name__ == "__main__":
    main()
