"""Round rv20 (owner's yes shortly before 12:52 am ET, Nov 8, 2026; notes/predictions_rv20_one_start3.md): the pool contrast of Llama-3-8B and Gemma-3-12B
and the League Two arm's unlock in the five smaller models, with answers re-decoded with one start token. CPU only, saved outputs.

    python analysis/rv20o_s.py --repo <football-llm-scaling checkout>
    python analysis/rv20o_s.py --repo <checkout> --dry    (stored answers in the place of the new ones; every contrast with them must be zero)

Files: rerun/rv20/results/<tag>/one_start/<arm>_s<seed>__<test>.json. One-start answers made in rv19 are read from rerun/rv19/results: the real
arm of Llama-3-8B and Gemma-3-12B, and the names-shown League Two answers of Llama-3.1-8B and Gemma-2-9B. Exact-score accuracy, club-aware
(rv11_s.club_t), seeds 42-44 pooled.
  part_d   Llama-3-8B, Gemma-3-12B, names shown: the pool contrast (known real - known fake) - (unknown real - unknown fake) on 2019-20 (Holm over
           the two) and on 2025-26, and the real-fake gap on the known pool on each, one start against stored, as rv19o_s.part_b
  part_e   Llama-3.1-8B, Llama-3-8B, Gemma-2-9B, Gemma-3-12B, Mistral-7B, the League Two real arm, four tests: unlock_one, unlock_stored,
           one_minus_stored (Holm over the five), share, as rv19o_s.part_a
Writes analysis/rv20o_s.json (rv20o_s_dry.json with --dry). Parts with no new files yet are left out.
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
from rv11_s import TESTS4, club_t
from rv19o_s import ARMS, SIGN, changes, contrast_terms, gap_terms, level

HERE = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
ALL5 = (42, 43, 44, 45, 46)
PART_D = ("l3i", "g3i")
PART_E = ("l31i", "l3i", "g2i", "g3i", "mi")
NAME = {"l31i": "Llama-3.1-8B", "l3i": "Llama-3-8B", "g2i": "Gemma-2-9B", "g3i": "Gemma-3-12B", "mi": "Mistral-7B"}
T19, M19, T25, M25 = TESTS4
NEW = RR / "rv20" / "results"
RV19 = RR / "rv19" / "results"


def src(tag, cell, test):
    """The folder holding a one-start file: rv19's for the answers it made, this round's for the rest."""
    if cell == "known_real" or (cell == "unknown_real" and tag in ("l31i", "g2i") and test in (T19, T25)):
        return RV19
    return NEW


def new_runs(tag, cell, test):
    return r11_s.load_dir(src(tag, cell, test) / tag / "one_start", cell, SEEDS, test, "r7f2/prompts")


def have(tag, cells, tests):
    return all((src(tag, c, t) / tag / "one_start" / f"{c}_s{s}__{t}.json").exists() for c in cells for t in tests for s in SEEDS)


def part_d(dry):
    out = {}
    for tag in PART_D:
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
        e["answers"] = {t: {c: {k: 100 * sum(changes(one[t][c][i], st[t][c][i])[k] for i in range(len(SEEDS))) / (200 * len(SEEDS)) for k in ("other_line", "other_result")}
                            for c in ARMS} for t in (T19, T25)}
        if dry:
            assert abs(e["contrast_before_diff"]["point"]) < 1e-12 and abs(e["contrast_after_diff"]["point"]) < 1e-12, tag
    if out:
        h = r18_s.holm({t: out[t]["contrast_before_one"]["p"] for t in out})
        inside = lambda u: u["ci95"][0] <= 0 <= u["ci95"][1]
        for t, e in out.items():
            e["contrast_before_one"]["p_holm"] = h[t]["p_holm"]
            e["predictions"] = {"P-d1": bool(h[t]["reject"] and e["contrast_before_one"]["ci95"][0] > 0), "P-d2": bool(e["share"] >= 0.5),
                                "P-d3": bool(inside(e["contrast_after_one"])), "P-d4": bool(inside(e["gap_after_one"]))}
            e["holm_over_both"] = len(out) == len(PART_D)
    return out


def part_e(dry):
    out = {}
    for tag in PART_E:
        if not dry and not have(tag, ("unknown_real",), TESTS4):
            continue
        st = {t: arm(tag, "unknown_real", t, SEEDS) for t in TESTS4}
        one = st if dry else {t: new_runs(tag, "unknown_real", t) for t in TESTS4}
        assert all(len(run) == 200 for t in TESTS4 for run in one[t]), tag
        e = out[tag] = {}
        e["levels"] = {t: {"one": level(one[t]), "stored": level(st[t])} for t in TESTS4}
        e["unlock_one"] = club_t(r18_s.unlock_terms("u", one))
        e["unlock_stored"] = club_t(r18_s.unlock_terms("u", st))
        e["one_minus_stored"] = club_t(r18_s.unlock_terms("u", one) + r18_s.unlock_terms("u", st, -1))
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
        h1 = r18_s.holm({t: out[t]["unlock_one"]["p"] for t in out})
        h0 = r18_s.holm({t: out[t]["unlock_stored"]["p"] for t in out})
        for t, e in out.items():
            e["unlock_one"]["p_holm"], e["unlock_stored"]["p_holm"] = h1[t]["p_holm"], h0[t]["p_holm"]
            u, d = e["unlock_one"], e["one_minus_stored"]
            e["verdicts"] = {"significant": bool(h1[t]["reject"] and u["ci95"][0] > 0), "stored_significant": bool(h0[t]["reject"] and e["unlock_stored"]["ci95"][0] > 0),
                             "half": bool(e["share"] >= 0.5), "change_includes_zero": bool(d["ci95"][0] <= 0 <= d["ci95"][1])}
            e["holm_over_all_five"] = len(out) == len(PART_E)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--new", type=Path, help="another folder of new answers, for the free test")
    ap.add_argument("--out", default="rv20o_s.json")
    ap.add_argument("--r18", type=Path, default=HERE / "r18_s.json", help="the known answers; another copy while a rebuild has removed this one")
    a = ap.parse_args()
    global NEW
    NEW = a.new or NEW
    sys.path.insert(0, str(a.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    C = json.load(open(a.r18))["clubs"]
    r18, nu = C["family_27"]["tests"], C["net_unlock_reference_arm"]["tests"]
    # The known answers: these parts on all of a model's stored seeds give the paper's pool contrast and League Two unlock.
    for tag in PART_D:
        c = {x: arm(tag, x, T19, ALL5) for x in ARMS}
        assert abs(club_t(contrast_terms(T19, c))["point"] - r18[f"F1 interaction {NAME[tag]}"]["point"]) < 1e-9, tag
    for tag in PART_E:
        r = {t: arm(tag, "unknown_real", t, ALL5) for t in TESTS4}
        assert abs(club_t(r18_s.unlock_terms("u", r))["point"] - nu[tag]["point"]) < 1e-9, tag
    out = {"status": "rv20, predictions fixed before any job, Nov 8, 2026", "definitions": __doc__, "seeds": list(SEEDS), "part_d": part_d(a.dry), "part_e": part_e(a.dry)}
    json.dump(out, open(HERE / ("rv20o_s_dry.json" if a.dry else a.out), "w"), indent=1, default=lambda x: dict(x) if isinstance(x, Counter) else float(x))
    pc = lambda u: f"{u['point']:+.2f} [{u['ci95'][0]:+.2f}, {u['ci95'][1]:+.2f}]" + (f" Holm p {u['p_holm']:.4f}" if "p_holm" in u else f" p {u['p']:.4f}")
    for t, e in out["part_d"].items():
        print(t, "contrast before one", pc(e["contrast_before_one"]), "| stored", pc(e["contrast_before_stored"]), "| diff", pc(e["contrast_before_diff"]), "| share", round(e["share"], 3))
        print("   contrast after one", pc(e["contrast_after_one"]), "| stored", pc(e["contrast_after_stored"]), "| gap before", pc(e["gap_before_one"]), "stored", pc(e["gap_before_stored"]),
              "| gap after", pc(e["gap_after_one"]), "stored", pc(e["gap_after_stored"]))
        print("   per seed", {k_: {a_: round(b_, 1) for a_, b_ in v.items()} for k_, v in e["per_seed"].items()}, e["predictions"])
        print("   levels", {x: {c: (round(v["one"], 1), round(v["stored"], 1)) for c, v in e["levels"][x].items()} for x in e["levels"]})
    for t, e in out["part_e"].items():
        print(t, "League Two unlock one", pc(e["unlock_one"]), "| stored", pc(e["unlock_stored"]), "| diff", pc(e["one_minus_stored"]), "| share", round(e["share"], 3))
        print("   levels", {k_: (round(v["one"], 1), round(v["stored"], 1)) for k_, v in e["levels"].items()}, "per seed", {k_: (round(v["one"], 1), round(v["stored"], 1)) for k_, v in e["per_seed"].items()}, e["verdicts"])


if __name__ == "__main__":
    main()
