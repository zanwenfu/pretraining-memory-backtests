"""Round rv23 (owner's yes at about 5:40 pm ET, Nov 8, 2026; notes/predictions_rv23_70b_one_start.md): the 70B model's pool contrast,
real-fake gap and real arm's unlock, with answers re-decoded with one start token. CPU only, saved outputs.

    python analysis/rv23o_s.py --repo <football-llm-scaling checkout>
    python analysis/rv23o_s.py --repo <checkout> --dry    (stored answers in the place of the new ones; every change must be zero)

Files: rerun/rv23/results/l70i/one_start/<arm>_s<seed>__<test>.json. The real arm on names-shown 2019-20 is rv19's
(rerun/rv19/results/l70i/one_start). The 70B's unknown pool in the paper's pool contrast is Premier League 2024-25 (arms post24_real,
post24_fake), as r13_s's interaction_2024_25. Exact-score accuracy, club-aware (rv11_s.club_t), seeds 42-44 pooled.
  pool    names shown, 2019-20 and 2025-26: the pool contrast (known real - known fake) - (2024-25 real - 2024-25 fake), the real-fake gap
          on the known pool, one start against stored, one minus stored, share
  unlock  the real Premier League arm on the four tests, (names shown - hidden on 2019-20) - (the same on 2025-26), one against stored;
          only if its names-hidden files were run
Writes analysis/rv23o_s.json (rv23o_s_dry.json with --dry).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import r10_s
import r11_s
import r18_s
from r13_s import arm
from rerun_numbers import RR
from rv11_s import TESTS4, club_t, pl_runs
from rv19o_s import changes, level

HERE = Path(__file__).resolve().parent
TAG = "l70i"
SEEDS = (42, 43, 44)
ALL5 = (42, 43, 44, 45, 46)
T19, M19, T25, M25 = TESTS4
ARMS = ("known_real", "known_fake", "post24_real", "post24_fake")
SIGN = dict(zip(ARMS, (1, -1, -1, 1)))
LAB = dict(zip(ARMS, ("kr", "kf", "pr", "pf")))
NEW = RR / "rv23" / "results"
RV19 = RR / "rv19" / "results"


def src(cell, test):
    """rv19 made the real arm's names-shown 2019-20 answers; this round the rest."""
    return RV19 if (cell, test) == ("known_real", T19) else NEW


def new_runs(cell, test):
    return r11_s.load_dir(src(cell, test) / TAG / "one_start", cell, SEEDS, test, "r7f2/prompts")


def have(cell, test):
    return all((src(cell, test) / TAG / "one_start" / f"{cell}_s{s}__{test}.json").exists() for s in SEEDS)


def pool_terms(test, r, sign=1):
    return [(sign * SIGN[c], LAB[c], test, r[c]) for c in ARMS]


def gap_terms(test, r, sign=1):
    return [(sign, "kr", test, r["known_real"]), (-sign, "kf", test, r["known_fake"])]


def part_pool(dry):
    if not dry and not all(have(c, t) for c in ARMS for t in (T19, T25)):
        return None
    st = {t: {c: arm(TAG, c, t, SEEDS) for c in ARMS} for t in (T19, T25)}
    one = st if dry else {t: {c: new_runs(c, t) for c in ARMS} for t in (T19, T25)}
    assert all(run and len(run) == 200 for t in one for c in ARMS for run in one[t][c])
    e = {"levels": {t: {c: {"one": level(one[t][c]), "stored": level(st[t][c])} for c in ARMS} for t in (T19, T25)}}
    for t, name in ((T19, "before"), (T25, "after")):
        e[f"contrast_{name}_one"] = club_t(pool_terms(t, one[t]))
        e[f"contrast_{name}_stored"] = club_t(pool_terms(t, st[t]))
        e[f"contrast_{name}_diff"] = club_t(pool_terms(t, one[t]) + pool_terms(t, st[t], -1))
        e[f"gap_{name}_one"] = club_t(gap_terms(t, one[t]))
        e[f"gap_{name}_stored"] = club_t(gap_terms(t, st[t]))
        e[f"gap_{name}_diff"] = club_t(gap_terms(t, one[t]) + gap_terms(t, st[t], -1))
    e["share"] = e["contrast_before_one"]["point"] / e["contrast_before_stored"]["point"]
    e["per_seed"] = {}
    for i, s in enumerate(SEEDS):
        lv = lambda R, t: sum(SIGN[c] * 100 * float(np.mean([r10_s.hit(x, "exact") for x in R[t][c][i].values()])) for c in ARMS)
        e["per_seed"][str(s)] = {"before_one": lv(one, T19), "before_stored": lv(st, T19), "after_one": lv(one, T25), "after_stored": lv(st, T25)}
    e["answers"] = {t: {c: {k: 100 * sum(changes(one[t][c][i], st[t][c][i])[k] for i in range(len(SEEDS))) / (200 * len(SEEDS))
                            for k in ("other_line", "other_result")} for c in ARMS} for t in (T19, T25)}
    if dry:
        assert all(abs(e[f"contrast_{n}_diff"]["point"]) < 1e-12 and abs(e[f"gap_{n}_diff"]["point"]) < 1e-12 for n in ("before", "after"))
        assert all(x["other_line"] == 0 for t in e["answers"] for x in e["answers"][t].values())
    inside = lambda u: u["ci95"][0] <= 0 <= u["ci95"][1]
    u = e["contrast_before_one"]
    e["predictions"] = {"P-p1": bool(u["p"] < 0.05 and u["ci95"][0] > 0), "P-p2": bool(e["share"] >= 0.75),
                        "P-p3": bool(inside(e["contrast_before_diff"])), "P-p4": bool(inside(e["contrast_after_one"])),
                        "P-p5": bool(inside(e["gap_after_one"]))}
    return e


def part_unlock(dry):
    if not dry and not all(have("known_real", t) for t in TESTS4):
        return None
    st = {t: arm(TAG, "known_real", t, SEEDS) for t in TESTS4}
    one = st if dry else {t: new_runs("known_real", t) for t in TESTS4}
    assert all(run and len(run) == 200 for t in TESTS4 for run in one[t])
    e = {"levels": {t: {"one": level(one[t]), "stored": level(st[t])} for t in TESTS4},
         "unlock_one": club_t(r18_s.unlock_terms("u", one)), "unlock_stored": club_t(r18_s.unlock_terms("u", st)),
         "one_minus_stored": club_t(r18_s.unlock_terms("u", one) + r18_s.unlock_terms("u", st, -1))}
    e["share"] = e["unlock_one"]["point"] / e["unlock_stored"]["point"]
    e["answers"] = {t: {k: 100 * sum(changes(one[t][i], st[t][i])[k] for i in range(len(SEEDS))) / (200 * len(SEEDS)) for k in ("other_line", "other_result")}
                    for t in TESTS4}
    if dry:
        assert abs(e["one_minus_stored"]["point"]) < 1e-12 and all(x["other_line"] == 0 for x in e["answers"].values())
    u, d = e["unlock_one"], e["one_minus_stored"]
    e["predictions"] = {"P-u1": bool(u["p"] < 0.05 and u["ci95"][0] > 0), "P-u2": bool(e["share"] >= 0.75),
                        "P-u3": bool(d["ci95"][0] <= 0 <= d["ci95"][1])}
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--new", type=Path, help="another folder of new answers, for the free test")
    ap.add_argument("--r18", type=Path, default=HERE / "r18_s.json", help="the known answers; another copy while a rebuild has removed this one")
    a = ap.parse_args()
    global NEW
    NEW = a.new or NEW
    sys.path.insert(0, str(a.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    # Known answers: on all five stored seeds these parts give the paper's 70B pool contrast and real-arm unlock.
    fam = json.load(open(a.r18))["clubs"]["family_27"]["tests"]["F1 interaction Llama-3.1-70B"]["point"]
    c5 = {c: arm(TAG, c, T19, ALL5) for c in ARMS}
    assert abs(club_t(pool_terms(T19, c5))["point"] - fam) < 1e-9, (club_t(pool_terms(T19, c5))["point"], fam)
    pl = json.load(open(HERE / "rv11_s.json"))["plu10"]["models"][TAG]
    r5, s5 = pl_runs(TAG)
    assert tuple(pl["seeds"]) == tuple(s5) and abs(club_t(r18_s.unlock_terms("u", r5))["point"] - pl["unlock"]) < 1e-9
    out = {"status": "rv23, predictions fixed before any job, Nov 8, 2026", "definitions": __doc__, "seeds": list(SEEDS),
           "pool": part_pool(a.dry), "unlock": part_unlock(a.dry)}
    json.dump(out, open(HERE / ("rv23o_s_dry.json" if a.dry else "rv23o_s.json"), "w"), indent=1, default=float)
    pc = lambda u: f"{u['point']:+.2f} [{u['ci95'][0]:+.2f}, {u['ci95'][1]:+.2f}] p {u['p']:.4f}"
    if (e := out["pool"]):
        for n in ("before", "after"):
            print(f"pool contrast {n}: one {pc(e[f'contrast_{n}_one'])} | stored {pc(e[f'contrast_{n}_stored'])} | diff {pc(e[f'contrast_{n}_diff'])}")
            print(f"   gap {n}: one {pc(e[f'gap_{n}_one'])} | stored {pc(e[f'gap_{n}_stored'])} | diff {pc(e[f'gap_{n}_diff'])}")
        print("   share", round(e["share"], 3), "per seed", {k: {x: round(y, 1) for x, y in v.items()} for k, v in e["per_seed"].items()})
        print("   levels", {t: {c: (round(v["one"], 1), round(v["stored"], 1)) for c, v in e["levels"][t].items()} for t in e["levels"]})
        print("   ", e["predictions"])
    if (e := out["unlock"]):
        print(f"real arm unlock: one {pc(e['unlock_one'])} | stored {pc(e['unlock_stored'])} | diff {pc(e['one_minus_stored'])} | share {e['share']:.3f}")
        print("   levels", {t: (round(v["one"], 1), round(v["stored"], 1)) for t, v in e["levels"].items()}, e["predictions"])


if __name__ == "__main__":
    main()
