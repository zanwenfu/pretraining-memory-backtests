"""Expected precision of round rv38 (notes/predictions_rv38_answerform.md, revision of Dec 8 after two reviews). CPU arithmetic only.

Standard error of a two-form comparison inside one model: rv32's pool contrast (analysis/rv32p_s.json: club 0.780 / 0.603, seed
0.368 / 0.470 RPS points), 1.152 RPS = 0.054 of full recall (21.34; analysis/rv32_s.json). The club-aware interval is a t interval
with Satterthwaite degrees of freedom (rv32's pool contrasts had 24.0 and 15.9); here df = 20. The pooled cell is the mean of the two
knowing models' per-match terms; its error is se x sqrt((1 + rho) / 2), rho the correlation of the two models' terms (shared matches and
clubs), shown for rho = 0, 0.3 and 0.5. "x1.15": the error 15% wider, as memory spreads the 2019-20 per-match differences.
Readings as registered: reaches = Holm-adjusted p < 0.05 (two-sided), 95% interval above 0, point >= 0.05 of full recall; bounded =
95% interval includes 0 and the 90% upper end < margin (0.15 for comparisons, 0.10 for names gains).
Third read (Dec 8, M2): "includes 0" constrains both ends of the 95% interval, so "bounded" needs the point below t95 x se as well as
below margin - t90 x se; at the planning widths the margin binds, at the dry run's measured widths (main(), last part) the 95% part does.
"""
import math
from scipy import stats

SE = math.sqrt(0.7798 ** 2 + 0.6031 ** 2 + 0.3678 ** 2 + 0.4701 ** 2) / 21.34
DF = 20
T90, T95 = stats.t.ppf(0.95, DF), stats.t.ppf(0.975, DF)


def p_reach(eff, se, m):
    """P(reaches) at Holm step with m tests left (alpha 0.05/m, two-sided), and the point >= 0.05."""
    tc = stats.t.ppf(1 - 0.05 / (2 * m), DF)
    crit = max(tc * se, 0.05)
    return 1 - stats.norm.cdf((crit - eff) / se)


def p_bounded(eff, se, margin, t90=T90, t95=T95):
    """P(95% includes 0 and 90% upper < margin): the point below margin - t90 se and below t95 se (the 95% interval's lower end at or
    below 0), and above -t95 se (its upper end at or above 0)."""
    hi = min(margin - t90 * se, t95 * se)
    lo = -t95 * se
    return max(0.0, stats.norm.cdf((hi - eff) / se) - stats.norm.cdf((lo - eff) / se))


def p_fires(eff, se, t95=T95):
    """A control's placebo fires: |point| >= 0.10 of its full recall, or its 95% interval excludes 0."""
    c = min(0.10, t95 * se)
    return 1 - (stats.norm.cdf((c - eff) / se) - stats.norm.cdf((-c - eff) / se))


def p_negative_or_bounded(eff, se, margin):
    return p_bounded(eff, se, margin) + stats.norm.cdf((-T95 * se - eff) / se)


def main():
    print(f"per-model comparison: se {SE:.4f} of full recall; 90% half-width {T90 * SE:.3f}, 95% {T95 * SE:.3f} (t, {DF} df)")
    for wide in (1.0, 1.15):
        s1 = SE * wide
        print(f"\nerror x{wide}:")
        print("  per model, Holm over six (first step / last step): reaches at 0.10 {:.2f}/{:.2f}, 0.15 {:.2f}/{:.2f}, 0.20 {:.2f}/{:.2f}".format(
            p_reach(0.10, s1, 6), p_reach(0.10, s1, 1), p_reach(0.15, s1, 6), p_reach(0.15, s1, 1), p_reach(0.20, s1, 6), p_reach(0.20, s1, 1)))
        print(f"  per model, bounded at no effect (margin 0.15): {p_bounded(0.0, s1, 0.15):.3f}")
        for rho in (0.0, 0.3, 0.5):
            sp = s1 * math.sqrt((1 + rho) / 2)
            row = []
            for eff in (0.10, 0.15, 0.20):
                # Test 1 held: pooled reaches (first of three Holm steps, the worst case) and neither model bounded or negative
                ok_each = 1 - p_negative_or_bounded(eff, s1, 0.15)
                held = p_reach(eff, sp, 3) * ok_each ** 2  # treats the pooled and per-model events as independent (rough)
                row.append(f"{eff:.2f}: pooled reaches {p_reach(eff, sp, 3):.2f} (last step {p_reach(eff, sp, 1):.2f}), held about {held:.2f}")
            print(f"  rho {rho}: pooled se {sp:.4f}; bounded at no effect {p_bounded(0.0, sp, 0.15):.3f}; " + "; ".join(row))
    # placebo: a control fires if |point| >= 0.10 of its full recall or its 95% interval excludes 0
    pf = 1 - (stats.norm.cdf(min(0.10, T95 * SE) / SE) - stats.norm.cdf(-min(0.10, T95 * SE) / SE))
    print(f"\nplacebo, one control, no form effect: fires {pf:.3f}; either of two {1 - (1 - pf) ** 2:.3f}")
    # names gains (paired within runs): rv32's names-gain 90% half-widths 0.654 and 1.157 RPS points (h2, h3)
    for lab, half, F in (("Llama-3-8B", 0.654, 21.34), ("Qwen2.5-7B", 1.157, 21.45)):
        sn = half / stats.t.ppf(0.95, 20) / F
        print(f"names gain like rv32's {lab}: se {sn:.4f}; bounded at no effect (margin 0.10) {p_bounded(0.0, sn, 0.10):.3f}; "
              f"reaches at 0.10 (Holm over two, first step) {p_reach(0.10, sn, 2):.2f}")
    # adjustment 2, relative to the controls: E3 rel >= half of D rel; memory D = 0.20 that does not show with names hidden
    se_e3 = SE  # E3 difference of two names gains of different forms: about as wide as a comparison (rough)
    print(f"names-hidden check at D = 0.20, E3 = D (memory): passes {1 - stats.norm.cdf((0.10 - 0.20) / se_e3):.3f}; "
          f"non-memory D = 0.20 that shows hidden too (E3 = 0): passes {1 - stats.norm.cdf((0.10 - 0.0) / se_e3):.3f}")
    # at the dry run's measured widths (rerun/rv38/dry/widths_rv38.json, width (1): se 0.0299 of full recall, 22 df; pooled at rho 0.3;
    # names gain of form T like the grid's totals, se 0.0141, 20.6 df, or like rv32's Qwen names gain, se 0.0309, 19.2 df)
    se_m, df_m = 0.0299, 22
    t90, t95 = stats.t.ppf(0.95, df_m), stats.t.ppf(0.975, df_m)
    sp = se_m * math.sqrt(1.3 / 2)
    print(f"\nmeasured widths: per model se {se_m}, pooled {sp:.4f} ({df_m} df). 'bounded' needs a point below "
          f"{min(0.15 - t90 * se_m, t95 * se_m):.3f} per model (margin alone {0.15 - t90 * se_m:.3f}) and below "
          f"{min(0.15 - t90 * sp, t95 * sp):.3f} pooled (margin alone {0.15 - t90 * sp:.3f})")
    for eff in (0.0, 0.03, 0.05):
        pb, pm, pf = p_bounded(eff, sp, 0.15, t90, t95), p_bounded(eff, se_m, 0.15, t90, t95), p_fires(eff, se_m, t95)
        ei = 1 - (1 - pf) ** 2
        print(f"  no memory, a form effect of SR over L of {eff:.2f} in all four models: bounded pooled {pb:.2f}, per model {pm:.2f}; "
              f"placebo fires per control {pf:.2f}, either {ei:.2f}; Test 1 'failed' about {pb * (1 - ei):.2f}")
    for se_t, df_t in ((0.0141, 20.6), (0.0309, 19.2)):
        a90, a95 = stats.t.ppf(0.95, df_t), stats.t.ppf(0.975, df_t)
        print(f"  NG(T) at se {se_t}: " + "; ".join(f"artifact {e:.3f}: bounded {p_bounded(e, se_t, 0.10, a90, a95):.2f}, placebo "
                                                     f"fires {p_fires(e, se_t, a95):.2f}" for e in (0.0, 0.02, 0.065)))


if __name__ == "__main__":
    main()
