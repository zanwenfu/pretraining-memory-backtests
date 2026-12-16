"""Round rv38, amendment of Dec 8, 2026 (notes/amendment_rv38_scoring_dec8.md, item 8): what each registered cut costs in precision.
CPU arithmetic only. Uses power_rv38.py's functions unchanged (imported) and the dry run's measured widths (rerun/rv38/dry/widths_rv38.json).

A cut of seed 44 of form f leaves f with 2 seeds while the other form keeps 3. The seed part of a cell's variance is then larger:
  - a comparison of two forms, D(g - f): the seed variance becomes (1/3 + 1/2) / (2/3) = 1.25 times as large (the two forms' seed
    variances taken as equal);
  - a names gain of the cut form alone, NG(f): 3/2 = 1.5 times as large.
The club part does not change (the same matches and clubs). rv32's pool contrast gives the split (club 0.780 and 0.603, seed 0.368 and
0.470 RPS points; analysis/rv32p_s.json), so the seed part is 26.8% of a comparison's variance. For a names gain the split is not known;
both ends are shown: the comparison's split, and all of it from seeds (the worst case).

    python power_cut_rv38_a2.py [--widths rerun/rv38/dry/widths_rv38.json] [--out F.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import power_rv38 as P  # noqa: E402
from scipy import stats  # noqa: E402

CLUB2 = 0.7798 ** 2 + 0.6031 ** 2
SEED2 = 0.3678 ** 2 + 0.4701 ** 2
SEED_SHARE = SEED2 / (CLUB2 + SEED2)


def factor(seed_mult, share=SEED_SHARE):
    return math.sqrt((1 - share) + share * seed_mult)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default=str(HERE / "dry" / "widths_rv38.json"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    w = json.load(open(a.widths))
    out = {"seed_share_of_a_comparison": SEED_SHARE}
    f_cmp, f_ng, f_ng_worst = factor(1.25), factor(1.5), factor(1.5, 1.0)
    out["se_factor"] = {"comparison_one_form_cut": f_cmp, "names_gain_of_the_cut_form": f_ng, "names_gain_worst_case": f_ng_worst}
    # Test 2: the pooled D(ST - T) at the planning width (rv32's pool contrast, pooled at rho 0.3) and NG(T) at the dry run's measured
    # width of the grid's totals names gain (se 0.0141, 20.6 df) and at rv32's Qwen names gain (se 0.0309, 19.2 df)
    sp = P.SE * math.sqrt(1.3 / 2)
    t2 = {}
    for lab, f in (("all 3 seeds", 1.0), ("T seed 44 cut", f_cmp)):
        s = sp * f
        t2[lab] = {"pooled_se": s, "reaches_at_0.15_first_of_three": P.p_reach(0.15, s, 3), "reaches_at_0.10_first_of_three": P.p_reach(0.10, s, 3),
                   "bounded_at_no_effect": P.p_bounded(0.0, s, 0.15), "half90": stats.t.ppf(0.95, P.DF) * s}
    out["test2_pooled_D_ST_minus_T_planning_width"] = t2
    ng = {}
    for base_se, df, name in ((w["w4_totals_names_gain_q7i"]["se_n"], w["w4_totals_names_gain_q7i"]["df"], "grid totals width"),
                              (0.0309, 19.2, "rv32 Qwen names-gain width")):
        a90, a95 = stats.t.ppf(0.95, df), stats.t.ppf(0.975, df)
        for lab, f in (("all 3 seeds", 1.0), ("T seed 44 cut, comparison's split", f_ng), ("T seed 44 cut, all seed (worst)", f_ng_worst)):
            s = base_se * f
            ng[f"{name} | {lab}"] = {"se": s, "bounded_at_no_effect": P.p_bounded(0.0, s, 0.10, a90, a95),
                                    "bounded_with_a_0.02_artifact": P.p_bounded(0.02, s, 0.10, a90, a95),
                                    "half90_upper_at_0": a90 * s}
    out["test2_NG_T"] = ng
    # the words question (not counted): D(W - L) pooled, the same factor as any comparison with one form cut
    ww = {}
    for lab, f in (("all 3 seeds", 1.0), ("W seed 44 cut", f_cmp)):
        s = sp * f
        ww[lab] = {"pooled_se": s, "bounded_at_no_effect": P.p_bounded(0.0, s, 0.15), "reaches_at_0.15_first_of_three": P.p_reach(0.15, s, 3)}
    out["words_pooled_D_W_minus_L_planning_width"] = ww
    # Test 1 is never cut (forms L and SR)
    out["test1"] = "forms L and SR are never cut: Test 1's precision is the same under every release label"
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
