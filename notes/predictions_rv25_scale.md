# rv25: the unlock on another scale (blind review 17; rule written 12:28 PM ET, Wed Nov 11, before any computation)

**Why.** The unlock (Eq. 1) is a difference in differences in accuracy points. It assumes hiding names costs the same number of
points in both seasons without memory, a parallel-trends assumption, and such an assumption can hold on one scale and fail on
another (Roth and Sant'Anna 2023, Econometrica 91(2), arXiv:2010.04814). Blind review 17 asked for a multiplicative or log-odds
version. Post hoc: chosen after every result; the rule below is fixed before computing it.

**Measure.** For each model's real Premier League arm (the arms and seeds of Table 2 / `rv11_s.plu10`, one-start answers, final
swapped tree), exact-score accuracy on the four tests pooled over seeds: s19, h19 (2019-20 names shown, hidden), s25, h25.
- Log-odds unlock: [logit(s19) - logit(h19)] - [logit(s25) - logit(h25)].
- Log (ratio) unlock: [log(s19) - log(h19)] - [log(s25) - log(h25)].
Intervals: the paper's club-aware t interval (`r18_s.t_based`: dyadic club variance plus the seed term, Satterthwaite) applied to the
delta-method linearisation (each term's coefficient divided by p(1-p), or by p, at its pooled mean). Holm over the ten models, as
for the unlock in points.

**Rule.** The unlock holds on the log-odds scale if, in each of the six models where it holds in points (the five knowing models
and Mistral-7B), the Holm-adjusted log-odds unlock is significant with its interval above zero. It fails if any of the six does
not. The log scale is reported beside it, without a rule. Whatever the result, it goes in the appendix (app:trends) and in one
main-text clause in "The one assumption".

**Expectation (not a computation):** from Table 2's rounded accuracies the log-odds unlocks are clearly positive in the knowing
models; whether every interval clears zero, Mistral-7B's in particular, is open.
