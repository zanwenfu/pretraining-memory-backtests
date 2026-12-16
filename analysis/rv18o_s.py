"""Round rv18 (owner's yes about 4:07 pm ET, Nov 6, 2026; notes/predictions_rv18_one_start.md): the main design's real Premier League arm with
answers re-decoded with one start token, the form of training and of the score grids. CPU only, saved outputs.

    python analysis/rv18o_s.py --repo <football-llm-scaling checkout>
    python analysis/rv18o_s.py --repo <checkout> --dry    (stored answers in the place of the new ones; every contrast with them must be zero)

Files: rerun/rv18/results/<tag>/<kind>/known_real_s<seed>__<test>.json, kinds one_start and two_start_pro. Exact-score accuracy, club-aware
(rv11_s.club_t), seeds 42-44 pooled:
  unlock_one, unlock_stored   (s19 - h19) - (s25 - h25) of the new answers and of the stored ones, same seeds; Holm over the two models (P-o1)
  one_minus_stored            the difference, one label, so its seed term is the spread of the same adapters' differences (P-o3)
  minus_q7i                   each model's one-start unlock minus Qwen2.5-7B's stored one, which has no extra token; Holm over the two (P-o2)
  share                       unlock_one / unlock_stored (P-o4)
  levels, per_seed, answers   the four accuracies; each seed's unlock; how many answers change, against the stored answers
  one_minus_two_pro           with the unchanged code on the Pro for all three seeds: the token alone, on one card; two_pro_minus_stored, the card alone
  card                        Llama-3.1-8B: one start token on an A5000 (rv17's test, first 100) against the RTX Pro 6000; both models, seed 42: the
                              unchanged code on the Pro against the stored answers, and one start on the Pro against it
Writes analysis/rv18o_s.json (rv18o_s_dry.json with --dry).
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
MODELS = ("l31i", "g2i")
T19, M19, T25, M25 = TESTS4
NEW = RR / "rv18" / "results"
DIAG = RR / "rv17" / "results_diag"
RAW = {"l31i": RR / "r7f2" / "results", "g2i": RR / "r8h1" / "results" / "g2i"}


def new_runs(tag, kind, test, seeds=SEEDS):
    return r11_s.load_dir(NEW / tag / kind, "known_real", seeds, test, "r7f2/prompts")


def level(rs, keys=None):
    return 100 * float(np.mean([r10_s.hit(x, "exact") for run in rs for k, x in run.items() if keys is None or k in keys]))


def raw(f):
    return {r["sample_idx"]: r["raw_output"] for r in json.load(open(f))}


def changes(a, b, ra=None, rb=None):
    """a, b: {match: row} of one seed and test, on the matches they share. ra, rb: the raw answers."""
    ks = sorted(set(a) & set(b))
    out = {"n": len(ks), "other_line": sum((a[k]["t"], a[k]["g"]) != (b[k]["t"], b[k]["g"]) for k in ks),
           "other_result": sum(a[k]["t"] != b[k]["t"] for k in ks),
           "hits_a": sum(r10_s.hit(a[k], "exact") for k in ks), "hits_b": sum(r10_s.hit(b[k], "exact") for k in ks)}
    if ra is not None:
        idx = sorted(set(ra) & set(rb))
        out["identical_text"] = sum(ra[i] == rb[i] for i in idx)
    return out


def card():
    """The controls, on whatever files exist. Llama-3.1-8B: one start token on an A5000 against the Pro. Both models, seed 42: the unchanged code on the Pro
    against the stored answers (the card alone) and one start on the Pro against it (the token alone)."""
    rows = lambda f, t: {r["match"]: r for r in r10_s.load_rows(f, f"r7f2/prompts/{t}.jsonl", r10_s.PARSE)}
    out = {"llama_one_start_pro_vs_a5000": {}}
    for s in (42, 43):
        for t in (T19, M19):
            f, g = NEW / "l31i" / "one_start" / f"known_real_s{s}__{t}.json", DIAG / f"one_start_s{s}__{t}.json"
            if f.exists():
                out["llama_one_start_pro_vs_a5000"][f"s{s} {t}"] = changes(rows(f, t), rows(g, t), raw(f), raw(g))
    for tag in MODELS:
        s, card_only, token_only = 42, {}, {}
        for t in TESTS4:
            two, one = (NEW / tag / k / f"known_real_s{s}__{t}.json" for k in ("two_start_pro", "one_start"))
            st = RAW[tag] / f"known_real_s{s}__{t}.json"
            if two.exists():
                card_only[t] = changes(rows(two, t), rows(st, t), raw(two), raw(st))
                if one.exists():
                    token_only[t] = changes(rows(one, t), rows(two, t), raw(one), raw(two))
        e = out[tag] = {"card_only": card_only, "token_only": token_only}
        if len(card_only) == 4:
            un = lambda d, k: 100 * ((d[T19][k] / d[T19]["n"] - d[M19][k] / d[M19]["n"]) - (d[T25][k] / d[T25]["n"] - d[M25][k] / d[M25]["n"]))
            e["unlock_seed42"] = {"two_start_pro": un(card_only, "hits_a"), "stored": un(card_only, "hits_b"), **({"one_start_pro": un(token_only, "hits_a")} if len(token_only) == 4 else {})}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--new", type=Path, help="another folder of new answers, for the free test")
    ap.add_argument("--out", default="rv18o_s.json")
    a = ap.parse_args()
    global NEW
    NEW = a.new or NEW
    sys.path.insert(0, str(a.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    rv11 = json.load(open(HERE / "rv11_s.json"))["plu10"]["models"]
    q = {t: arm("q7i", "known_real", t, SEEDS) for t in TESTS4}
    uq = club_t(r18_s.unlock_terms("q", q))
    out = {"status": "rv18, predictions fixed before any job, Nov 6, 2026", "definitions": __doc__, "seeds": list(SEEDS), "q7i": {"unlock": uq}, "models": {}}
    # The known answer: this file's parts on all of a model's stored seeds give the main unlock.
    for tag in MODELS + ("q7i",):
        r, _ = pl_runs(tag)
        assert abs(club_t(r18_s.unlock_terms("u", r))["point"] - rv11[tag]["unlock"]) < 1e-9, tag
    for tag in MODELS:
        st = {t: arm(tag, "known_real", t, SEEDS) for t in TESTS4}
        one = st if a.dry else {t: new_runs(tag, "one_start", t) for t in TESTS4}
        assert all(len(run) == 200 for t in TESTS4 for run in one[t]), tag
        e = out["models"][tag] = {}
        e["levels"] = {t: {"one": level(one[t]), "stored": level(st[t])} for t in TESTS4}
        e["unlock_one"] = club_t(r18_s.unlock_terms("o", one))
        e["unlock_stored"] = club_t(r18_s.unlock_terms("o", st))
        e["one_minus_stored"] = club_t(r18_s.unlock_terms("o", one) + r18_s.unlock_terms("o", st, -1))
        e["minus_q7i"] = club_t(r18_s.unlock_terms("o", one) + r18_s.unlock_terms("q", q, -1))
        e["share"] = e["unlock_one"]["point"] / e["unlock_stored"]["point"]
        two = None if a.dry else {t: new_runs(tag, "two_start_pro", t) for t in TESTS4}
        if two and all(two.values()):
            e["one_minus_two_pro"] = club_t(r18_s.unlock_terms("o", one) + r18_s.unlock_terms("o", two, -1))
            e["two_pro_minus_stored"] = club_t(r18_s.unlock_terms("o", two) + r18_s.unlock_terms("o", st, -1))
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
        if a.dry:  # the same answers on both sides must cancel exactly
            assert abs(e["one_minus_stored"]["point"]) < 1e-12 and abs(e["unlock_one"]["point"] - e["unlock_stored"]["point"]) < 1e-12, tag
            assert all(x["other_line"] == 0 for x in e["answers"].values()), tag
    h1 = r18_s.holm({t: out["models"][t]["unlock_one"]["p"] for t in MODELS})
    h2 = r18_s.holm({t: out["models"][t]["minus_q7i"]["p"] for t in MODELS})
    for t in MODELS:
        e = out["models"][t]
        e["unlock_one"]["p_holm"], e["minus_q7i"]["p_holm"] = h1[t]["p_holm"], h2[t]["p_holm"]
        out["models"][t]["predictions"] = {"P-o1": bool(h1[t]["reject"] and e["unlock_one"]["ci95"][0] > 0), "P-o2": bool(h2[t]["reject"] and e["minus_q7i"]["ci95"][0] > 0),
                                           "P-o3": bool(e["unlock_one"]["point"] < e["unlock_stored"]["point"]), "P-o4": bool(e["share"] >= 0.5)}
    if not a.dry:
        out["card"] = card()
    json.dump(out, open(HERE / ("rv18o_s_dry.json" if a.dry else a.out), "w"), indent=1, default=lambda x: dict(x) if isinstance(x, Counter) else float(x))
    for t in MODELS:
        e = out["models"][t]
        print(t, "one", round(e["unlock_one"]["point"], 2), np.round(e["unlock_one"]["ci95"], 2), "stored", round(e["unlock_stored"]["point"], 2), np.round(e["unlock_stored"]["ci95"], 2),
              "diff", round(e["one_minus_stored"]["point"], 2), np.round(e["one_minus_stored"]["ci95"], 2), "minus_q", round(e["minus_q7i"]["point"], 2), np.round(e["minus_q7i"]["ci95"], 2),
              "per_seed", {k: (round(v["one"], 1), round(v["stored"], 1)) for k, v in e["per_seed"].items()})
        print("  levels", {k: (round(v["one"], 1), round(v["stored"], 1)) for k, v in e["levels"].items()}, e["predictions"])
    print("q7i", round(uq["point"], 2), np.round(uq["ci95"], 2))
    if not a.dry:
        print(json.dumps({k: (v.get("unlock_seed42") if k in MODELS else v) for k, v in out["card"].items()}, default=float)[:1500])


if __name__ == "__main__":
    main()
