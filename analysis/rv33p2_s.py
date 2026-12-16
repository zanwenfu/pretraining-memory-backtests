"""Round rv33, POST HOC (after the registered analysis was read, Nov 17, 2026; labelled post hoc wherever used): the forecaster's
likeliest result from its own opening probabilities (the result it would state at temperature 0.1 with no repetition penalty, given
its own reasoning) in place of the generated Prediction line, which the decoding's repetition penalty distorts (run log, 8:2x AM).
Same club-aware intervals and favourite as rv33_s.py: accuracy minus the favourite's on each season, names shown, and the drop.
Also the artifact itself, names shown, 2019-20, seeds pooled: the share of stated results that are "draw" (and of true results); the
share of answers whose stated result is the likeliest result of their own probabilities; and the share of "draw" among answers whose
reasoning mentions both "home" and "away" (whole words, any case) and among those mentioning neither.

    python rv33p2_s.py --repo <checkout> [--results D --prompts P --out F]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import re

import r10_s
from rerun_numbers import RR
from rv30_s import club, holm_set

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rv33_s as S  # noqa: E402

R = ("home_win", "draw", "away_win")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--results", type=Path, default=RR / "rv33" / "results")
    ap.add_argument("--prompts", type=Path, default=RR / "rv33" / "prompts")
    ap.add_argument("--out", type=Path, default=Path(r10_s.__file__).resolve().parent / "rv33p2_s.json")
    a = ap.parse_args()
    sys.path.insert(0, str(a.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    y = {t: S.R.truth(a.prompts, t) for t in S.R.ALL}
    mk, fav, mrps = S.market_parts(a.prompts, y)
    out = {"status": "post hoc, after the registered analysis was read (Nov 17, 2026)", "definitions": __doc__, "models": {}}
    strip = lambda e: {k: v for k, v in e.items() if k != "n"}
    adv = {}
    for tag in S.TAGS:
        A = {}
        art = {"n": 0, "draw": 0, "true_draw": 0, "same_as_likeliest": 0, "both": [0, 0], "neither": [0, 0]}
        for t in (S.T19, S.T25):
            runs, reas = S.rows_rv33(a.results, a.prompts, tag, t)
            if t == S.T19:
                for i, s in enumerate(S.SEEDS):
                    q = {r["fixture_id"]: r["lp"] for r in json.load(open(a.results / tag / "probs" / f"known_real_s{s}__{t}.json"))}
                    for k, row in runs[i].items():
                        lk = R[int(np.argmax([x[1] for x in q[k]]))]
                        art["n"] += 1
                        art["draw"] += row["t"] == "draw"
                        art["true_draw"] += row["y"] == "draw"
                        art["same_as_likeliest"] += row["t"] == lk
                        h, w = re.search(r"\bhome\b", reas[i][k], re.I), re.search(r"\baway\b", reas[i][k], re.I)
                        if h and w:
                            art["both"][0] += 1; art["both"][1] += row["t"] == "draw"
                        elif not h and not w:
                            art["neither"][0] += 1; art["neither"][1] += row["t"] == "draw"
            for i, s in enumerate(S.SEEDS):
                q = {r["fixture_id"]: r["lp"] for r in json.load(open(a.results / tag / "probs" / f"known_real_s{s}__{t}.json"))}
                for k, row in runs[i].items():
                    lp = [x[1] for x in q[k]]
                    row["t"] = R[int(np.argmax(lp))]
            A[t] = runs
        e = out["models"][tag] = {t: {"acc": 100 * float(np.mean([r10_s.correct(x, "stated") for r in A[t] for x in r.values()])),
                                      "acc_minus_favourite": strip(club([(1, "a", t, A[t]), (-1, "f", t, fav[t])], metric="stated"))}
                                  for t in (S.T19, S.T25)}
        e["drop"] = strip(club([(1, "a", S.T19, A[S.T19]), (-1, "f", S.T19, fav[S.T19]), (-1, "a", S.T25, A[S.T25]), (1, "f", S.T25, fav[S.T25])],
                               metric="stated"))
        adv[tag] = dict(e[S.T19]["acc_minus_favourite"])
        n = art["n"]
        e["artifact_t19_shown"] = {"n": n, "stated_draw": 100 * art["draw"] / n, "true_draw": 100 * art["true_draw"] / n,
                                   "stated_is_likeliest": 100 * art["same_as_likeliest"] / n,
                                   "both_words_n": art["both"][0], "both_words_draw": 100 * art["both"][1] / max(art["both"][0], 1),
                                   "neither_n": art["neither"][0], "neither_draw": 100 * art["neither"][1] / max(art["neither"][0], 1)}
    holm_set(adv)
    for tag in S.TAGS:
        out["models"][tag]["advantage_19_holm"] = adv[tag]
    f = lambda e: f"{e['point']:+.1f} [{e['ci95'][0]:+.1f}, {e['ci95'][1]:+.1f}] 90% [{e['ci90'][0]:+.1f}, {e['ci90'][1]:+.1f}]"
    for tag in S.TAGS:
        e = out["models"][tag]
        print(tag, f"likeliest result right {e[S.T19]['acc']:.1f}% (2019-20) and {e[S.T25]['acc']:.1f}% (2025-26);",
              f"minus the favourite {f(e[S.T19]['acc_minus_favourite'])} and {f(e[S.T25]['acc_minus_favourite'])}; drop {f(e['drop'])}; "
              f"artifact {e['artifact_t19_shown']}")
    a.out.write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
