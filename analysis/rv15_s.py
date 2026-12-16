"""Blind review 15 (Nov 3, 2026; post hoc): the share's sensitivity to equal cost, the 2,000-match pools' unlock, and Q3
(why Gemma-3-12B's fine-tuned arm is exact less often than its base model asked directly). CPU only, saved outputs.

    python analysis/rv15_s.py --repo <football-llm-scaling checkout>

  sensitivity  The unlock (Eq. 1) assumes hiding names costs the same before and after the cutoff. If it costs d points
               more after the cutoff than before, the memory part is unlock + d (d < 0: it costs more before, and the
               unlock overstates memory). Share(d) = (unlock + d) / named 2019-20 accuracy, with the Fieller 95% interval
               of rv13_s.shares (club-aware variance; d is a constant). d = 0 reproduces rv13_s.shares exactly.
               zero_at: the d at which the unlock's club-aware 95% interval reaches zero; half_at: the d at which the
               share's point falls to 50%.
  big          The unlock (Eq. 1, club-aware) of the arms trained on the 2,000-match pools of round 13 (Premier League
               2012-18, known; English tiers 1-4 2024-25, after every cutoff), their names-hidden tests, and the
               difference known minus after.
  q3           Per match on the 2019-20 Premier League test: the base model's direct question (greedy answer, P(true) on
               the 0-0 to 5-5 grid) against the fine-tuned real and fake arms (all seeds of Table 2's arm): exact on the
               matches the base model answers exactly ("retained") and on the others; on the base-exact matches, how
               often the result line is right and how often the score is exact when it is; how often the arm writes
               the base model's greedy score; how concentrated the arm's scores are. The 70B's instruction-tuned model
               was also asked directly (round 8 H3), so its two direct questions are compared.
Writes analysis/rv15_s.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import r10_s
import r18_s
import r8_h1
from rerun_numbers import RR
from rv11_s import club_t, pl_runs
from rv12_s import slim

HERE = Path(__file__).resolve().parent
KN = ("l31i", "l3i", "g2i", "g3i", "l70i")
T19 = "test_known19"
DELTAS = (-6, -3, 0, 3, 6)
TESTS = ("test_known19", "test_known19_mask", "test_known25", "test_known25_mask")


def sensitivity():
    rv13 = json.load(open(HERE / "rv13_s.json"))["shares"]
    out = {}
    for tag in KN + ("mi",):
        r, seeds = pl_runs(tag)
        terms = r18_s.unlock_terms("u", r)
        S, info = r18_s.spec(terms + [(-1.0, "u", T19, r[T19])], "exact")
        Su = S[:-1]
        un = sum(c * m.mean() for c, _, _, m in Su)
        acc = S[-1][3].mean()
        u = r18_s.t_based(Su, info, un)
        e = out[tag] = {"seeds": list(seeds), "unlock": 100 * un, "unlock_ci95": u["ci95"], "named_19": 100 * acc,
                        "zero_at": -u["ci95"][0], "half_at": 50 * acc - 100 * un, "by_d": {}}
        grid = np.arange(-0.50, 2.0001, 0.0025)
        for d in DELTAS:
            off = d / 100

            def accepts(r0):
                S0 = Su + [(-r0,) + S[-1][1:]]
                return r18_s.t_based(S0, info, un + off - r0 * acc)["p"] >= 0.05
            ok = [r0 for r0 in grid if accepts(r0)]
            e["by_d"][str(d)] = {"share": 100 * (un + off) / acc, "fieller95": [100 * min(ok), 100 * max(ok)] if ok else None,
                                 "open": bool(ok and (min(ok) <= grid[0] + 1e-9 or max(ok) >= grid[-1] - 1e-9))}
        z = e["by_d"]["0"]
        assert abs(z["share"] - rv13[tag]["share"]) < 1e-6 and np.allclose(z["fieller95"], rv13[tag]["fieller95"]), tag
    return out


def big():
    import r13d_s
    out = {}
    for tag in r13d_s.BIG:
        e = out[tag] = {}
        arms = {}
        for cell in ("big_known_real", "big_after_real"):
            seeds = sorted({int(f.name.split("_s")[1][:2]) for f in (r13d_s.D / tag).glob(f"{cell}_s*__{T19}.json")})
            rs = {t: r13d_s.runs13(tag, cell, t, seeds) for t in TESTS}
            if not all(rs.values()):
                continue
            arms[cell] = rs
            x = slim(club_t(r18_s.unlock_terms(cell, rs)))
            named = 100 * float(np.mean([r10_s.hit(z, "exact") for run in rs[T19] for z in run.values()]))
            e[cell] = {"seeds": seeds, "unlock": x, "named_19": named, "share": 100 * x["point"] / named}
        if len(arms) == 2:
            e["known_minus_after"] = slim(club_t(r18_s.unlock_terms("k", arms["big_known_real"])
                                                 + r18_s.unlock_terms("a", arms["big_after_real"], -1)))
        r, _ = pl_runs(tag)
        e["main_design_unlock"] = slim(club_t(r18_s.unlock_terms("u", r)))
    return out


def direct70(model):
    meta = {json.loads(l)["metadata"]["fixture_id"]: json.loads(l)["metadata"] for l in open(RR / "r7f2" / "prompts" / f"{T19}.jsonl")}
    D = RR / "r8h3" / "results" / "probe"
    g = {}
    for o in json.load(open(D / f"{model}__gen_{T19}.json")):
        h = r8_h1.SCORE.search(o["raw_output"])
        g[o["fixture_id"]] = (int(h.group(1)), int(h.group(2))) if h else None
    p = {}
    for o in json.load(open(D / f"{model}__grid_{T19}.json")):
        probs = {(a, b): float(np.exp(l)) for a, b, l in o["grid"]}
        gt = tuple(int(x) for x in meta[o["fixture_id"]]["score"].split("-"))
        p[o["fixture_id"]] = probs.get(gt, 0.0) / sum(probs.values())
    truth = {k: tuple(int(x) for x in m["score"].split("-")) for k, m in meta.items()}
    return g, p, truth


def direct_small(tag):
    meta = {json.loads(l)["sample_idx"]: json.loads(l)["metadata"] for l in open(r8_h1.H1 / "prompts" / f"probe_{T19}.jsonl")}
    g = {}
    for o in json.load(open(r8_h1.H1 / "results" / tag / f"probe_gen__{T19}.json")):
        h = r8_h1.SCORE.search(o["raw_output"])
        g[meta[o["sample_idx"]]["fixture_id"]] = (int(h.group(1)), int(h.group(2))) if h else None
    k = r8_h1.knowledge(tag, T19)
    truth = {m["fixture_id"]: tuple(int(x) for x in m["score"].split("-")) for m in meta.values()}
    return g, k["p"], truth


def arm_facts(runs, known, greedy):
    rate = lambda ks, f: 100 * float(np.mean([f(run[k]) for run in runs for k in ks if k in run])) if ks else None
    ex = lambda z: r10_s.hit(z, "exact")
    kk = [k for k in runs[0] if known.get(k)]
    uk = [k for k in runs[0] if k in known and not known[k]]
    res_ok = [(run, k) for run in runs for k in kk if run[k]["t"] is not None and run[k]["t"] == run[k]["y"]]
    scores = [run[k]["g"] for run in runs for k in run]
    top = Counter(s for s in scores if s is not None).most_common(1)
    return {"exact_all": rate(list(runs[0]), ex), "exact_on_base_exact": rate(kk, ex), "exact_on_base_miss": rate(uk, ex),
            "n_base_exact": len(kk),
            "result_line_right_on_base_exact": rate(kk, lambda z: z["t"] is not None and z["t"] == z["y"]),
            "exact_given_result_right_on_base_exact": 100 * float(np.mean([ex(run[k]) for run, k in res_ok])) if res_ok else None,
            "lines_disagree_on_base_exact": rate(kk, lambda z: z["t"] is not None and z["s"] is not None and z["t"] != z["s"]),
            "writes_base_greedy_all": 100 * float(np.mean([run[k]["g"] == greedy.get(k) for run in runs for k in run if greedy.get(k)])),
            "writes_base_greedy_on_base_miss": 100 * float(np.mean([run[k]["g"] == greedy.get(k) for run in runs for k in uk
                                                                    if greedy.get(k)] or [np.nan])),
            "modal_score": f"{top[0][0][0]}-{top[0][0][1]}" if top else None,
            "modal_share": 100 * top[0][1] / len(scores) if top else None,
            "distinct_scores_per_seed": float(np.mean([len({run[k]["g"] for k in run}) for run in runs]))}


def q3():
    out = {}
    for tag in KN:
        g, p, truth = direct70("llama70b") if tag == "l70i" else direct_small(tag)
        known = {k: g.get(k) == truth[k] for k in truth if k in g}
        e = out[tag] = {"base_greedy_exact": 100 * float(np.mean(list(known.values()))),
                        "base_share_p50": 100 * float(np.mean([v >= 0.5 for v in p.values()])),
                        "base_mean_p": float(np.mean(list(p.values())))}
        r, seeds = pl_runs(tag)
        e["real"] = arm_facts(r[T19], known, g) | {"seeds": list(seeds)}
        f = r18_s.four(tag, "known_fake")
        if f:
            e["fake"] = arm_facts(f[T19], known, g) | {"seeds": len(f[T19])}
        # By the base model's P(true): the retained share among matches it holds at P >= 0.5.
        hi = {k: v >= 0.5 for k, v in p.items()}
        e["real"]["exact_on_p50"] = 100 * float(np.mean([r10_s.hit(run[k], "exact") for run in r[T19] for k in run if hi.get(k)]))
        e["real"]["exact_on_p50_miss"] = 100 * float(np.mean([r10_s.hit(run[k], "exact") for run in r[T19] for k in run if k in hi and not hi[k]]))
    gi, pi, truth = direct70("llama70i")
    out["l70i"]["instruct_greedy_exact"] = 100 * float(np.mean([gi.get(k) == truth[k] for k in truth if k in gi]))
    out["l70i"]["instruct_share_p50"] = 100 * float(np.mean([v >= 0.5 for v in pi.values()]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    out = {"status": "post hoc: blind review 15, Nov 3, 2026", "definitions": __doc__}
    for name, f in (("sensitivity", sensitivity), ("big", big), ("q3", q3)):
        out[name] = f()
        print(name, "done", flush=True)
    (HERE / "rv15_s.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
    for tag, e in out["sensitivity"].items():
        print(tag, round(e["named_19"], 1), {d: (round(v["share"], 1), [round(x, 1) for x in v["fieller95"]]) for d, v in e["by_d"].items()},
              "zero_at", round(e["zero_at"], 1), "half_at", round(e["half_at"], 1))
    for tag, e in out["big"].items():
        print(tag, {c: (round(v["unlock"]["point"], 1), [round(x, 1) for x in v["unlock"]["ci95"]]) if "unlock" in v else
                    (round(v["point"], 1), [round(x, 1) for x in v["ci95"]]) for c, v in e.items()})
    for tag, e in out["q3"].items():
        print(tag, json.dumps(e, default=lambda x: round(x, 1) if isinstance(x, float) else x)[:900])


if __name__ == "__main__":
    main()
