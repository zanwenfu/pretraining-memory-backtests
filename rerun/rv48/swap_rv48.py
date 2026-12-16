"""Round rv48's swap check (notes/predictions_rv48_skill_2000.md, "The swap check"; reported, never a gate). New file.

At the gate, Mistral-Nemo's seed-42 adapter scores the first 40 matches of 2025-26 (names shown and hidden) twice: with each match's
own Dixon-Coles line (rv46's head40 files) and with the line of the match 20 rows later in the same file (swap_head40_*). No outcome
is read. For each prompt, G is the result probabilities summed from the 36-score grid (rv38_forms.sr_dists, as every rv46 measure), and
D is the line's Dixon-Coles result probabilities (dc_rv46.json, unrounded).

The reading (draft 2, review B2): the signed slope of the forecaster's move on the line's move, over the three result probabilities
and the 80 prompts,
    slope = sum over prompts of (G_own - G_other) . (D_own - D_other)  /  sum over prompts of |D_own - D_other|^2
A forecaster that ignores the line reads 0, one that copies the line's result probabilities reads 1, one that puts weight w on the line
reads w; a forecaster jostled by the changed digits in a direction unrelated to the line also reads about 0 (draft 1's ratio of
distances could not tell that from reading the line). Registered wording (on the slope, fixed before any output): at least 1/3 "follows
the line" (the analogue of rv46's signal-use bar), under 0.1 "barely follows the line", otherwise "partly follows the line".
Reported beside it: a 90% interval from resampling the 40 matches (a match's names-shown and names-hidden prompts kept together; 2,000
draws, fixed seed), the slope for names shown and hidden apart, and draft 1's ratio of mean total-variation distances.

    python swap_rv48.py --self-test       stand-ins: a copier reads 1, an ignorer 0, a half-mix 0.5, a line-blind jitter "barely"
"""
from __future__ import annotations

import json
import math
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rv38_forms import GRID, RESULTS, res_of, sr_dists  # noqa: E402

FOLLOWS, BARELY = 1 / 3, 0.1
N_BOOT, SEED = 2000, 48
PAIRS = (("head40_test_all25_dc", "swap_head40_test_all25_dc"), ("head40_test_all25_mask_dc", "swap_head40_test_all25_mask_dc"))


class Bad(Exception):
    pass


def tv(p, q):
    return 0.5 * sum(abs(x - y) for x, y in zip(p, q))


def wording(x):
    return "follows the line" if x >= FOLLOWS else "barely follows the line" if x < BARELY else "partly follows the line"


def terms(own, swp, prompts, dc):
    """Per prompt: (numerator, denominator, TV of the forecast's move, TV of the line's move)."""
    if not (len(own) == len(swp) == len(prompts) and [x["fixture_id"] for x in own] == [x["fixture_id"] for x in swp]
            == [r["metadata"]["fixture_id"] for r in prompts]):
        raise Bad("the own-line and swapped rows are not the same matches in the same order")
    out = []
    for a, b, r in zip(own, swp, prompts):
        fid, src = a["fixture_id"], r["metadata"]["swap_line_from"]
        if src == fid:
            raise Bad(f"{fid}: the swap prompt carries its own line")
        ga, gb = sr_dists(a["lp"])["G"], sr_dists(b["lp"])["G"]
        da, db = dc[str(fid)]["p"], dc[str(src)]["p"]
        dg, dd = [x - y for x, y in zip(ga, gb)], [x - y for x, y in zip(da, db)]
        out.append((sum(u * v for u, v in zip(dg, dd)), sum(v * v for v in dd), tv(ga, gb), tv(da, db)))
    return out


def pass_through(pairs, dc):
    """pairs: [(own_rows, swap_rows, swap_prompts)] for names shown, then hidden (the same matches in the same order)."""
    T = [terms(o, s, p, dc) for o, s, p in pairs]
    n = len(T[0])
    if any(len(t) != n for t in T):
        raise Bad("the names-shown and names-hidden files differ in length")
    slope = lambda idx: sum(t[i][0] for t in T for i in idx) / sum(t[i][1] for t in T for i in idx)
    x = slope(range(n))
    rng = random.Random(SEED)
    boots = sorted(slope([rng.randrange(n) for _ in range(n)]) for _ in range(N_BOOT))
    ci = [boots[int(0.05 * N_BOOT)], boots[int(0.95 * N_BOOT) - 1]]
    ratio = statistics.mean(v[2] for t in T for v in t) / statistics.mean(v[3] for t in T for v in t)
    per = {k: sum(v[0] for v in t) / sum(v[1] for v in t) for k, t in zip(("shown", "hidden"), T)}
    return {"slope": x, "slope_ci90_resampled": ci, "wording": wording(x), "n_prompts": n * len(T), "n_matches": n,
            "slope_shown": per.get("shown"), "slope_hidden": per.get("hidden"),
            "tv_ratio_reported": ratio, "forecast_moved_tv": statistics.mean(v[2] for t in T for v in t),
            "line_moved_tv": statistics.mean(v[3] for t in T for v in t)}


def read_gate(w: Path, root: str, tag: str = "mn", pd46="data/prompts_rv46", pd48="data/prompts_rv48"):
    dc = json.loads(Path(w, pd46, "dc_rv46.json").read_text())
    pairs = []
    for own, swp in PAIRS:
        a = json.loads(Path(w, root, tag, "probs", f"SR_s42__{own}.json").read_text())
        b = json.loads(Path(w, root, tag, "probs", f"SR_s42__{swp}.json").read_text())
        pr = [json.loads(x) for x in Path(w, pd48, f"{swp}.jsonl").read_text().splitlines() if x.strip()]
        pairs.append((a, b, pr))
    return pass_through(pairs, dc)


def _lp_from_p(p, scale=1.0):
    """A stand-in grid whose result shares are p (score lines spread evenly within each result)."""
    n = {r: sum(1 for h, a in GRID if res_of(h, a) == r) for r in RESULTS}
    out = []
    for r in RESULTS:
        for h, a in GRID:
            own = res_of(h, a)
            out.append([h, a, r, math.log(scale * p[RESULTS.index(own)] / n[own]), math.log(0.98 if r == own else 0.01)])
    return out


def self_test():
    bad = []
    fids = list(range(100, 140))
    dc = {str(f): {"p": [0.2 + 0.015 * (i % 30), 0.25, 0.55 - 0.015 * (i % 30)]} for i, f in enumerate(fids)}
    prompts = [{"metadata": {"fixture_id": f, "swap_line_from": fids[(i + 20) % 40]}} for i, f in enumerate(fids)]
    flat = [0.45, 0.27, 0.28]

    def rows(w, line_of, jitter=0.0):
        out = []
        for i, f in enumerate(fids):
            p = [(1 - w) * u + w * v for u, v in zip(flat, dc[str(line_of(i, f))]["p"])]
            if jitter:  # a move of the given size in a direction that has nothing to do with the line
                s = 1 if (i * 7) % 3 else -1
                p = [p[0] + s * jitter, p[1] - s * jitter, p[2]]
            out.append({"fixture_id": f, "lp": _lp_from_p(p)})
        return out
    own_of, swp_of = (lambda i, f: f), (lambda i, f: fids[(i + 20) % 40])
    for w, lo, hi in ((1.0, 0.999, 1.001), (0.0, -1e-9, 1e-9), (0.5, 0.49, 0.51)):
        x = pass_through([(rows(w, own_of), rows(w, swp_of), prompts)] * 2, dc)
        if not lo <= x["slope"] <= hi or not x["slope_ci90_resampled"][0] <= x["slope"] <= x["slope_ci90_resampled"][1] + 1e-12:
            bad.append(f"weight {w}: slope {x['slope']:.4f} {x['slope_ci90_resampled']}")
        print(f"stand-in weight on the line {w}: slope {x['slope']:.4f} [{x['slope_ci90_resampled'][0]:.3f}, {x['slope_ci90_resampled'][1]:.3f}] "
              f"({x['wording']}); TV ratio {x['tv_ratio_reported']:.3f}")
    # review B2: a forecaster that ignores the line but is jostled by its changed digits (a TV move of 0.026 in an unrelated direction)
    x = pass_through([(rows(0.0, own_of), rows(0.0, swp_of, jitter=0.026), prompts)] * 2, dc)
    if x["wording"] != "barely follows the line" or abs(x["slope"]) >= BARELY:
        bad.append(f"line-blind jitter: slope {x['slope']:.4f} ({x['wording']})")
    print(f"stand-in line-blind jitter (TV move 0.026): slope {x['slope']:.4f} ({x['wording']}); draft 1's TV ratio would read "
          f"{x['tv_ratio_reported']:.3f} ({wording(x['tv_ratio_reported'])})")
    if wording(0.34) != "follows the line" or wording(0.05) != "barely follows the line" or wording(0.2) != "partly follows the line":
        bad.append("wording bands")
    for broken, name in ((lambda: pass_through([(rows(1, own_of), rows(1, own_of)[::-1], prompts)], dc), "rows out of order"),
                         (lambda: pass_through([(rows(1, own_of), rows(1, own_of),
                                                 [{"metadata": {"fixture_id": f, "swap_line_from": f}} for f in fids])], dc), "a prompt with its own line")):
        try:
            broken()
            bad.append(f"not refused: {name}")
        except Bad as e:
            print(f"refused as it should: {name} ({e})")
    if bad:
        raise SystemExit(f"swap_rv48 SELF-TEST FAILS: {bad}")
    print("swap_rv48 SELF-TEST PASSES")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
        sys.exit(0)
    sys.exit("usage: python swap_rv48.py --self-test (read_rv48.py and analysis/rv48_s.py import read_gate and pass_through)")
