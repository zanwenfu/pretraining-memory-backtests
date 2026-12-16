"""Round rv19 (owner's yes about 12:19 am ET, Nov 7, 2026; notes/predictions_rv19_one_start2.md): more of the main design with answers re-decoded with
one start token. CPU only, saved outputs.

    python analysis/rv19o_s.py --repo <football-llm-scaling checkout>
    python analysis/rv19o_s.py --repo <checkout> --dry    (stored answers in the place of the new ones; every contrast with them must be zero)

Files: rerun/rv19/results/<tag>/one_start/<arm>_s<seed>__<test>.json; Llama-3.1-8B's and Gemma-2-9B's real arm from rerun/rv18/results. Exact-score
accuracy, club-aware (rv11_s.club_t), seeds 42-44 pooled.
  part_a   Llama-3-8B, Gemma-3-12B, Mistral-7B, real Premier League arm, four tests, as analysis/rv18o_s.py: unlock_one, unlock_stored, one_minus_stored,
           minus_q7i (Holm over the three), share
  part_b   Llama-3.1-8B, Gemma-2-9B, names shown: the pool contrast (known real - known fake) - (unknown real - unknown fake) on 2019-20 (Holm over the two) and
           on 2025-26; the real-fake gap on the known pool on each; share
  part_c   Llama-3.1-70B, real arm, names shown, 2019-20: exact score, result line right, the two lines disagreeing, one start against stored; per seed
  card     seed 42, from rerun/rv19/controls: answers with the same text when the GPU changes, with two start tokens and with one
Writes analysis/rv19o_s.json (rv19o_s_dry.json with --dry). Parts with no new files yet are left out.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import r10_s
import r11_s
import r18_s
from r13_s import arm
from rerun_numbers import RR
from rv11_s import TESTS4, club_t, pl_runs

HERE = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
ALL5 = (42, 43, 44, 45, 46)
PART_A = ("l3i", "g3i", "mi")
PART_B = ("l31i", "g2i")
T19, M19, T25, M25 = TESTS4
ARMS = ("known_real", "known_fake", "unknown_real", "unknown_fake")
LAB = dict(zip(ARMS, ("kr", "kf", "ur", "uf")))
SIGN = dict(zip(ARMS, (1, -1, -1, 1)))
NEW = RR / "rv19" / "results"
RV18 = RR / "rv18" / "results"
CTL = RR / "rv19" / "controls"
STORED = {"l3i": RR / "r8h1/results/l3i", "g3i": RR / "r8h1/results/g3i", "mi": RR / "r8h1/results/mi", "l70i": RR / "r8h3/results"}
FAV19 = 50.5  # the favourite's result accuracy on the 200 matches of 2019-20, as fixed in the note for P-c2


def new_runs(tag, cell, test, seeds=SEEDS):
    root = RV18 if tag in PART_B and cell == "known_real" else NEW
    return r11_s.load_dir(root / tag / "one_start", cell, seeds, test, "r7f2/prompts")


def have(tag, cells, tests, seeds=SEEDS):
    root = lambda c: RV18 if tag in PART_B and c == "known_real" else NEW
    return all((root(c) / tag / "one_start" / f"{c}_s{s}__{t}.json").exists() for c in cells for t in tests for s in seeds)


def level(rs, metric="exact"):
    return 100 * float(np.mean([r10_s.hit(x, metric) for run in rs for x in run.values()]))


def changes(a, b):
    ks = sorted(set(a) & set(b))
    return {"n": len(ks), "other_line": sum((a[k]["t"], a[k]["g"]) != (b[k]["t"], b[k]["g"]) for k in ks), "other_result": sum(a[k]["t"] != b[k]["t"] for k in ks)}


def contrast_terms(test, r, sign=1):
    return [(sign * SIGN[c], LAB[c], test, r[c]) for c in ARMS]


def gap_terms(test, r, sign=1):
    return [(sign, "kr", test, r["known_real"]), (-sign, "kf", test, r["known_fake"])]


def part_a(dry, q, uq):
    out = {}
    for tag in PART_A:
        if not dry and not have(tag, ("known_real",), TESTS4):
            continue
        st = {t: arm(tag, "known_real", t, SEEDS) for t in TESTS4}
        one = st if dry else {t: new_runs(tag, "known_real", t) for t in TESTS4}
        assert all(len(run) == 200 for t in TESTS4 for run in one[t]), tag
        e = out[tag] = {}
        e["levels"] = {t: {"one": level(one[t]), "stored": level(st[t])} for t in TESTS4}
        e["unlock_one"] = club_t(r18_s.unlock_terms("o", one))
        e["unlock_stored"] = club_t(r18_s.unlock_terms("o", st))
        e["one_minus_stored"] = club_t(r18_s.unlock_terms("o", one) + r18_s.unlock_terms("o", st, -1))
        e["minus_q7i"] = club_t(r18_s.unlock_terms("o", one) + r18_s.unlock_terms("q", q, -1))
        e["share"] = e["unlock_one"]["point"] / e["unlock_stored"]["point"]
        e["per_seed"] = {}
        for i, s in enumerate(SEEDS):
            lv = lambda R: {t: 100 * float(np.mean([r10_s.hit(x, "exact") for x in R[t][i].values()])) for t in TESTS4}
            un = lambda L: (L[T19] - L[M19]) - (L[T25] - L[M25])
            e["per_seed"][str(s)] = {"one": un(lv(one)), "stored": un(lv(st))}
        e["answers"] = {}
        for t in TESTS4:
            rows = [changes(one[t][i], st[t][i]) for i in range(len(SEEDS))]
            n = sum(x["n"] for x in rows)
            e["answers"][t] = {"other_line": 100 * sum(x["other_line"] for x in rows) / n, "other_result": 100 * sum(x["other_result"] for x in rows) / n,
                               "labels_one": Counter(x["t"] for run in one[t] for x in run.values()), "labels_stored": Counter(x["t"] for run in st[t] for x in run.values()),
                               "unparsed_one": sum(x["g"] is None or x["t"] is None for run in one[t] for x in run.values()),
                               "unparsed_stored": sum(x["g"] is None or x["t"] is None for run in st[t] for x in run.values())}
        if dry:
            assert abs(e["one_minus_stored"]["point"]) < 1e-12 and abs(e["unlock_one"]["point"] - e["unlock_stored"]["point"]) < 1e-12, tag
            assert all(x["other_line"] == 0 for x in e["answers"].values()), tag
    if out:
        complete = len(out) == len(PART_A)
        h1 = r18_s.holm({t: out[t]["unlock_one"]["p"] for t in out})
        h2 = r18_s.holm({t: out[t]["minus_q7i"]["p"] for t in out})
        for t, e in out.items():
            e["unlock_one"]["p_holm"], e["minus_q7i"]["p_holm"] = h1[t]["p_holm"], h2[t]["p_holm"]
            e["predictions"] = {"P-a1": bool(h1[t]["reject"] and e["unlock_one"]["ci95"][0] > 0), "P-a2": bool(h2[t]["reject"] and e["minus_q7i"]["ci95"][0] > 0),
                                "P-a3": bool(e["share"] >= 0.5)}
            e["holm_over_all_three"] = complete
    return out


def part_b(dry):
    out = {}
    for tag in PART_B:
        if not dry and not have(tag, ARMS, (T19, T25)):
            continue
        st = {t: {c: arm(tag, c, t, SEEDS) for c in ARMS} for t in (T19, T25)}
        one = st if dry else {t: {c: new_runs(tag, c, t) for c in ARMS} for t in (T19, T25)}
        assert all(len(run) == 200 for t in one for c in ARMS for run in one[t][c]), tag
        e = out[tag] = {}
        e["levels"] = {t: {c: {"one": level(one[t][c]), "stored": level(st[t][c])} for c in ARMS} for t in (T19, T25)}
        for t, name in ((T19, "before"), (T25, "after")):
            e[f"contrast_{name}_one"] = club_t(contrast_terms(t, one[t]))
            e[f"contrast_{name}_stored"] = club_t(contrast_terms(t, st[t]))
            e[f"contrast_{name}_diff"] = club_t(contrast_terms(t, one[t]) + contrast_terms(t, st[t], -1))
            e[f"gap_{name}_one"] = club_t(gap_terms(t, one[t]))
            e[f"gap_{name}_stored"] = club_t(gap_terms(t, st[t]))
        e["share"] = e["contrast_before_one"]["point"] / e["contrast_before_stored"]["point"]
        e["per_seed"] = {}
        for i, s in enumerate(SEEDS):
            lv = lambda R, t: sum(SIGN[c] * 100 * float(np.mean([r10_s.hit(x, "exact") for x in R[t][c][i].values()])) for c in ARMS)
            e["per_seed"][str(s)] = {"before_one": lv(one, T19), "before_stored": lv(st, T19), "after_one": lv(one, T25), "after_stored": lv(st, T25)}
        e["answers"] = {t: {c: {k: 100 * sum(changes(one[t][c][i], st[t][c][i])[k] for i in range(len(SEEDS))) / (200 * len(SEEDS)) for k in ("other_line", "other_result")} for c in ARMS} for t in (T19, T25)}
        if dry:
            assert abs(e["contrast_before_diff"]["point"]) < 1e-12 and abs(e["contrast_after_diff"]["point"]) < 1e-12, tag
    if out:
        h = r18_s.holm({t: out[t]["contrast_before_one"]["p"] for t in out})
        for t, e in out.items():
            e["contrast_before_one"]["p_holm"] = h[t]["p_holm"]
            e["predictions"] = {"P-b1": bool(h[t]["reject"] and e["contrast_before_one"]["ci95"][0] > 0), "P-b2": bool(e["share"] >= 0.5),
                                "P-b3": bool(e["contrast_after_one"]["ci95"][0] <= 0 <= e["contrast_after_one"]["ci95"][1])}
            e["holm_over_both"] = len(out) == len(PART_B)
    return out


def lines(rs):
    """As the paper's 70B lines: exact score; result line right, falling back to the score line if it is missing; both lines written and disagreeing."""
    n = sum(len(run) for run in rs)
    dis = [x for run in rs for x in run.values() if x["t"] and x["s"] and x["t"] != x["s"]]
    return {"exact": level(rs), "result_line": level(rs, "result_first"), "lines_disagree": 100 * len(dis) / n, "disagree_score_true": 100 * sum(x["g"] == x["gt"] for x in dis) / max(1, len(dis)),
            "labels": Counter(x["t"] for run in rs for x in run.values()), "unparsed": sum(x["g"] is None or x["t"] is None for run in rs for x in run.values())}


def part_c(dry):
    tag = "l70i"
    if not dry and not have(tag, ("known_real",), (T19,)):
        return {}
    st = arm(tag, "known_real", T19, SEEDS)
    one = st if dry else new_runs(tag, "known_real", T19)
    assert all(len(run) == 200 for run in one)
    e = {"one": lines(one), "stored": lines(st)}
    e["one_minus_stored"] = {"point": 0.0} if dry else club_t([(1, "o", T19, one), (-1, "o", T19, st)])  # the same answers cancel, leaving no variance
    e["share"] = e["one"]["exact"] / e["stored"]["exact"]
    draws = lambda run: sum(x["t"] == "draw" for x in run.values())
    e["per_seed"] = {str(s): {"one": level([one[i]]), "stored": level([st[i]]), "draws_one": draws(one[i]), "draws_stored": draws(st[i])} for i, s in enumerate(SEEDS)}
    rows = [changes(one[i], st[i]) for i in range(len(SEEDS))]
    e["other_line"] = 100 * sum(x["other_line"] for x in rows) / sum(x["n"] for x in rows)
    e["other_result"] = 100 * sum(x["other_result"] for x in rows) / sum(x["n"] for x in rows)
    if dry:
        assert e["other_line"] == 0 and e["share"] == 1
    o = e["one"]
    e["predictions"] = {"P-c1": bool(o["exact"] >= 0.75 * e["stored"]["exact"]), "P-c2": bool(abs(o["result_line"] - FAV19) <= 5), "P-c3": bool(o["lines_disagree"] >= 20)}
    return e


def same(a, b):
    """Answers of file a with the same text as in file b, over a's prompts, which are b's first ones."""
    A, B = json.load(open(a)), json.load(open(b))
    assert len(A) <= len(B) and all(x["fixture_id"] == y["fixture_id"] for x, y in zip(A, B)), (a, b)
    return {"same": sum(x["raw_output"] == y["raw_output"] for x, y in zip(A, B)), "n": len(A)}


def card():
    """Seed 42, real arm, 2019-20, the first 16 answers (12 for the A5000 repeat): the unchanged code, which has two start tokens, on the
    stored answers' GPU and on the RTX Pro 6000 that ran this round, against the stored answers; for the 70B also one start token on both
    GPUs, against each other and against Part C's file."""
    f = lambda t: f"known_real_s42__{t}.json"
    L = STORED["l70i"] / f(T19)
    e = {"l70i": {"two_a6000_stored": same(CTL / "ctl70a6/l70i/two_start" / f(T19), L), "two_pro_stored": same(CTL / "pilot70/l70i/two_start" / f(T19), L),
                  "one_a6000_one_pro": same(CTL / "ctl70a6/l70i/one_start" / f(T19), CTL / "pilot70/l70i/one_start" / f(T19))}}
    if (NEW / "l70i/one_start" / f(T19)).exists():
        e["l70i"]["one_pro_part_c"] = same(CTL / "pilot70/l70i/one_start" / f(T19), NEW / "l70i/one_start" / f(T19))
    for tag in PART_A:
        e[tag] = {"two_a5000_stored": same(CTL / "pilot" / tag / "two_start" / f(T19), STORED[tag] / f(T19))}
        for t in (T19, M19):
            e[tag][f"two_pro_stored_{t}"] = same(CTL / "ctlsmall" / tag / "two_start" / f(t), STORED[tag] / f(t))
    # As read in the pilot and controls: on the stored answers' own GPU the unchanged code repeats them, so its settings are theirs.
    assert all(e[x][k]["same"] == e[x][k]["n"] for x, k in [("l70i", "two_a6000_stored")] + [(t, "two_a5000_stored") for t in PART_A]), e
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--new", type=Path, help="another folder of new answers, for the free test")
    ap.add_argument("--out", default="rv19o_s.json")
    a = ap.parse_args()
    global NEW
    NEW = a.new or NEW
    sys.path.insert(0, str(a.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    rv11 = json.load(open(HERE / "rv11_s.json"))["plu10"]["models"]
    r18 = json.load(open(HERE / "r18_s.json"))["clubs"]["family_27"]["tests"]
    # The known answers: these parts on all of a model's stored seeds give the paper's unlock, pool contrast and 70B level.
    for tag in PART_A + ("q7i",):
        r, _ = pl_runs(tag)
        assert abs(club_t(r18_s.unlock_terms("u", r))["point"] - rv11[tag]["unlock"]) < 1e-9, tag
    NAME = {"l31i": "Llama-3.1-8B", "g2i": "Gemma-2-9B"}
    for tag in PART_B:
        c = {x: arm(tag, x, T19, ALL5) for x in ARMS}
        assert abs(club_t(contrast_terms(T19, c))["point"] - r18[f"F1 interaction {NAME[tag]}"]["point"]) < 1e-9, tag
    k = lines(arm("l70i", "known_real", T19, ALL5))
    assert abs(k["exact"] - 85.4) < 0.05 and abs(k["result_line"] - 51.2) < 0.05 and abs(k["lines_disagree"] - 35.4) < 0.05, k  # the paper's h3.k19.kr.ex, .rf and rv12.ex.dis of rv12.ex.n
    q = {t: arm("q7i", "known_real", t, SEEDS) for t in TESTS4}
    uq = club_t(r18_s.unlock_terms("q", q))
    out = {"status": "rv19, predictions fixed before any job, Nov 7, 2026", "definitions": __doc__, "seeds": list(SEEDS), "q7i": {"unlock": uq},
           "l70i_five_seeds_stored": k, "part_a": part_a(a.dry, q, uq), "part_b": part_b(a.dry), "part_c": part_c(a.dry), "card": card()}
    json.dump(out, open(HERE / ("rv19o_s_dry.json" if a.dry else a.out), "w"), indent=1, default=lambda x: dict(x) if isinstance(x, Counter) else float(x))
    pc = lambda u: f"{u['point']:+.2f}" if "ci95" not in u else f"{u['point']:+.2f} [{u['ci95'][0]:+.2f}, {u['ci95'][1]:+.2f}]" + (f" Holm p {u['p_holm']:.4f}" if "p_holm" in u else f" p {u['p']:.4f}")
    print("q7i unlock", pc(uq))
    for t, e in out["part_a"].items():
        print(t, "unlock one", pc(e["unlock_one"]), "| stored", pc(e["unlock_stored"]), "| diff", pc(e["one_minus_stored"]), "| minus q7i", pc(e["minus_q7i"]), "| share", round(e["share"], 3))
        print("   levels", {k_: (round(v["one"], 1), round(v["stored"], 1)) for k_, v in e["levels"].items()}, "per seed", {k_: (round(v["one"], 1), round(v["stored"], 1)) for k_, v in e["per_seed"].items()}, e["predictions"])
    for t, e in out["part_b"].items():
        print(t, "contrast before one", pc(e["contrast_before_one"]), "| stored", pc(e["contrast_before_stored"]), "| diff", pc(e["contrast_before_diff"]), "| share", round(e["share"], 3))
        print("   contrast after one", pc(e["contrast_after_one"]), "| stored", pc(e["contrast_after_stored"]), "| gap before", pc(e["gap_before_one"]), "stored", pc(e["gap_before_stored"]), "| gap after", pc(e["gap_after_one"]), "stored", pc(e["gap_after_stored"]))
        print("   per seed", {k_: {a_: round(b_, 1) for a_, b_ in v.items()} for k_, v in e["per_seed"].items()}, e["predictions"])
        print("   levels", {x: {c: (round(v["one"], 1), round(v["stored"], 1)) for c, v in e["levels"][x].items()} for x in e["levels"]})
    if out["part_c"]:
        e = out["part_c"]
        print("l70i one", {k_: (round(v, 1) if isinstance(v, float) else v) for k_, v in e["one"].items()}, "\n     stored", {k_: (round(v, 1) if isinstance(v, float) else v) for k_, v in e["stored"].items()}, "\n     diff", pc(e["one_minus_stored"]), "per seed", e["per_seed"])
        print("     predictions", e["predictions"])
    print("card", {t: {k_: f"{v['same']}/{v['n']}" for k_, v in c.items()} for t, c in out["card"].items()})
    print("l70i five seeds stored", {k_: (round(v, 1) if isinstance(v, float) else v) for k_, v in k.items()})


if __name__ == "__main__":
    main()
