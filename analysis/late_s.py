"""Values the text of Nov 3 cites that no earlier analysis saved to a JSON (they were in verify outputs, notes or the
validation's blind checks). Saved outputs only, CPU. Writes analysis/late_s.json.

    python analysis/late_s.py --repo <football-llm-scaling checkout> [--quick]

Sections. "Added after the data" marks analyses no rule fixed in advance.
  big_pig      round 19's five-seed inflation on all 380 matches (r19_s.infl) under the club bootstrap (r18_s.draws "club",
               the pigeonhole bootstrap): the sensitivity the round's predictions named.
  big_share    share of 2019-20 exact accuracy lost with names hidden at test, five seeds, 380 matches, round 19's 2,000-match arms;
               (shown - hidden) / shown, as r13d_s's recall_share.
  r21_ac       added after the data: real minus fake with the known pool on 2025-26 alone, 380 matches, seeds 42-44, club_t.
  r21_sharing  how many of round 21's fake runs trained sharing a GPU (rerun/r21/checks/train_jobs.tsv: a job that trained more
               than one run shared its GPU).
  lt25_unlock  added after the data: net unlock of the League Two 2024-25 arm, five seeds, r18_s.ev of r18_s.unlock_terms.
  rps70_market the 70B's implied-result RPS on 2025-26 minus the closing odds' (average odds, margin removed), club_t, seeds 42-44.
  audit_alt    six-model rank correlation of the sides-swapped direct question's known share with the real-fake gap, counting
               the other orientation (the mirrored true score) as the hit, beside the true orientation.
  slope        interval of round 19's slope of the real-fake gap on P(true) (points per unit), from analysis/r25_verify.py's slope():
               dyadic club variance plus a seed term, Satterthwaite; and its pigeonhole bootstrap. Hits read by the paper's parser.
  yes_rates    Mistral-7B's fake-trained arms (known_fake, five seeds) on the rebuilt placebo: share answering yes.
  chance       mean P(true) of a model that knows only how often each score occurs (sum of squared in-grid score shares, as
               d.chancep), by which frequencies are used.
  strict       the largest change in a main-design cell (exact score, stated and implied result, real-fake gap) when answers are
               read strictly: labelled lines only ("Prediction: <home_win|draw|away_win>", "Score: h-a" with a hyphen or an en
               dash, as the paper's labelled score), case-insensitive as the paper reads, so without the paper's extras
               (an unlabelled or bare score, table rows, home_loss, away_draw); strict_case_sensitive adds case-sensitivity,
               and strict_hyphen_only drops the en dash (one 70B seed writes "Score: 2–1"), as sensitivities.
  overlap      matches dated on or before Gemma-3-12B's documented cutoff (end of its month; r16_s.json) in each 2024-25 pool.
  fake_goals   mean goals a match of fake targets minus real ones, every league fake pool.
  wide         Gemma-3-12B's known share of the Premier League pool with its out-of-grid matches rescored on 0-9 (r12_s.json).
  rules        rule constants as committed in the round scripts, and the learning rates of round 23's runs.
"""
from __future__ import annotations

import argparse
import calendar
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import stats

import r10_s
import r18_s
import r19_s
import r20_s
import r21_s
import r23_s
from r13_s import arm
from rerun_numbers import RR, load_rows

HERE = Path(__file__).resolve().parent
S3, S5 = r19_s.S3, r19_s.S5
SIX = r18_s.SIX
# notes/predictions_r19.md, item 6, prediction 8: "No form lifts the six-model rank correlation to 0.8 or more."
RHO_GOAL = 0.8


def n_draws():
    return 400 if r18_s.QUICK else r18_s.B


def big_pig():
    """r19_s.infl with its contrast evaluated by the club bootstrap instead of club_t and the match bootstrap."""
    def club(S, info):
        point = sum(c * m.mean() for c, _, _, m in S)
        return {"point": 100 * float(point), "club": r18_s.summ(r18_s.draws(S, info, "club", n=n_draws()), point)}
    orig, r19_s.ev_S = r19_s.ev_S, club
    try:
        return {tag: r19_s.infl(tag, S5, "380") for tag in r19_s.BIG}
    finally:
        r19_s.ev_S = orig


def big_share():
    out = {}
    for tag in r19_s.BIG:
        e = out[tag] = {}
        for cell, k in (("big_known_real", "known"), ("big_after_real", "after")):
            lv = {}
            for form, suf in (("shown", ""), ("hidden", "_mask")):
                a = r19_s.old200(tag, cell, f"test_known19{suf}", S5)
                b = r19_s.x_runs(tag, cell, f"test_x19{suf}", S5)
                rows = [{**x, **y} for x, y in zip(a, b)]
                assert len(rows) == len(S5) and all(len(r) == 380 for r in rows)
                lv[form] = r19_s.level(rows)
            e[k] = {**lv, "n": 380, "seeds": len(S5), "share_lost_pct": 100 * (lv["shown"] - lv["hidden"]) / lv["shown"]}
    return out


def r21_ac():
    out = {}
    for tag in r19_s.BIG:
        r = r21_s.data(tag, "380", S3, S3)
        ks = sorted(set.intersection(*(set(x) for lab in ("KR", "KF") for x in r[lab, "25"])))
        S = [(c, lab, "25", np.array([[r10_s.hit(x[k], "exact") for k in ks] for x in r[lab, "25"]], dtype=float))
             for lab, c in (("KR", 1), ("KF", -1))]
        info = {"25": r19_s.info_for(ks, r19_s.tm_all("25"))}
        point = sum(c * m.mean() for c, _, _, m in S)
        out[tag] = {"point": 100 * float(point), "n": len(ks), "club_t": r18_s.t_based(S, info, point)}
    return out


def r21_sharing():
    rows = [l.rstrip("\n").split("\t") for l in open(RR / "r21/checks/train_jobs.tsv") if not l.startswith("#")][1:]
    per_job = Counter(r[2] for r in rows)
    return {"n_fake_runs": len(rows), "n_shared": sum(per_job[r[2]] > 1 for r in rows), "largest_group": max(per_job.values())}


def lt25_unlock():
    out = {}
    for g in r19_s.FIVE:
        r = {t: r19_s.runs19(g, "l224_real", t, S5) for t in r19_s.T4}
        out[g] = r18_s.ev(r18_s.unlock_terms("n", r))
    return out


def rps70_market():
    import bookmaker_baseline as bk
    mk = bk.market("test_known25")
    rows = [r19_s.grid_rows("l70i", f"known_real_s{s}", "test_known25") for s in S3]
    implied = [{k: x["implied"] for k, x in r.items()} for r in rows]
    market = [{k: bk.rps(v[1], v[2]) for k, v in mk.items()}]
    e = r19_s.ev_num([(1, "k", "test_known25", implied), (-1, "m", "test_known25", market)])
    e["market_rps"] = float(np.mean(list(market[0].values())))
    return e


def audit_alt():
    probe = dict(zip(SIX, ("l31b", "l3b", "mi", "g2b", "g3b", "l70b")))
    gaps = json.load(open(HERE / "r19_s.json"))["item6"]["gaps_2019_20"]
    name = "audit_t19_swap_sides"
    meta = {json.loads(l)["sample_idx"]: json.loads(l)["metadata"] for l in open(r19_s.P / f"{name}.jsonl")}
    sc = lambda s: tuple(int(c) for c in s.split("-"))
    share = {"true": {}, "mirrored": {}}
    for t in SIX:
        rows = json.load(open(r19_s.D / "audit" / f"{probe[t]}__grid_{name}.json"))
        for k, field in (("true", "score"), ("mirrored", "mirrored_true")):
            ps = [r19_s.grid_p(o, sc(meta[o["sample_idx"]][field]))[0] for o in rows]
            share[k][t] = 100 * float(np.mean([p >= 0.5 for p in ps]))
    rho = {k: float(stats.spearmanr([v[t] for t in SIX], [gaps[t] for t in SIX]).statistic) for k, v in share.items()}
    return {"shares": share, "rho_six": rho, "models": list(SIX)}


def slope():
    import r25_verify as v25
    out = {}
    for tag, probe in (("l31i", "l31b"), ("mi", "mi")):
        g = v25.grid(probe)
        kr, kf = arm(tag, "known_real", "test_known19", S5), arm(tag, "known_fake", "test_known19", S5)
        keys = sorted(set(g) & set(kr[0]) & set(kf[0]))
        assert len(keys) == 200
        n, h, a, nc = v25.info_for(keys, {k: (g[k]["home"], g[k]["away"]) for k in keys})
        x = np.array([g[k]["p"] for k in keys])
        R = np.array([[r10_s.hit(r[k], "exact") for k in keys] for r in kr], dtype=float)
        F = np.array([[r10_s.hit(r[k], "exact") for k in keys] for r in kf], dtype=float)
        e = v25.slope(x, R, F, h, a, nc)
        out[tag] = {"points_per_unit_p": e["b"], "ci95": list(e["ci95"]), "p": e["p"], "df": e["df"], "pig_ci95": list(e["pig"]),
                    "pig_p": e["pig_p"], "n": e["n"], "grid": probe}
    return out


def yes_rates():
    out = {}
    for form, stem in (("orig", "placebo_same"), ("neg", "placebo_same_neg")):
        v = []
        for s in S5:
            rows = json.load(open(r19_s.D / "yesno" / "mi" / f"known_fake_s{s}__{stem}.json"))["rows"]
            v += [r["lp_yes"] > r["lp_no"] for r in rows]
        out[form] = {"yes_pct": 100 * float(np.mean(v)), "answers": len(v)}
    return {"mi_known_fake": out}


def sq_share(scores):
    c = Counter(s for s in scores if max(int(x) for x in s.split("-")) <= 5)
    tot = sum(c.values())
    return float(sum((v / tot) ** 2 for v in c.values()))


def chance():
    sc = lambda f: [json.loads(l)["metadata"]["score"] for l in open(RR / f)]
    t19 = sc("r7f2/prompts/test_known19.jsonl")
    kp, up = sc("r7f2/prompts/train_known_real.jsonl"), sc("r7f2/prompts/train_unknown_real.jsonl")
    out = {"test 2019-20 (200)": sq_share(t19), "season 2019-20 (380)": sq_share(t19 + sc("r19/prompts/test_x19.jsonl")),
           "Premier League pool": sq_share(kp), "League Two pool": sq_share(up), "both pools": sq_share(kp + up)}
    return {"levels": out, "min": min(out.values()), "max": max(out.values())}


RESULTS = {"home_win", "draw", "away_win"}


def strict_parse(raw, flags=re.I, dash="-–"):
    """The paper's reading without its extras: labelled lines only, a score joined by a hyphen or an en dash (as the paper's
    labelled score), the three result words. Case-insensitive, as the paper reads; strict_parse_cs and strict_parse_hyphen are
    the sensitivities."""
    raw = raw.replace("**", "")
    t = re.search(r"Prediction:\s*(home_win|draw|away_win)\b", raw, flags)
    s = re.search(rf"Score:\s*(\d+)\s*[{dash}]\s*(\d+)", raw, flags)
    lab = lambda h, a: "home_win" if h > a else "away_win" if a > h else "draw"
    g = (int(s[1]), int(s[2])) if s else None
    return SimpleNamespace(text_label=SimpleNamespace(value=t[1].lower()) if t else None,
                           score_label=SimpleNamespace(value=lab(*g)) if g else None,
                           home_goals=g[0] if g else None, away_goals=g[1] if g else None)


def strict_parse_cs(raw):
    return strict_parse(raw, 0)


def strict_parse_hyphen(raw):
    return strict_parse(raw, dash="-")


def strict(paper_parse, strict_parse=strict_parse):
    pat = re.compile(r"^(known|unknown|post24)_(real|fake)_s(\d+)__(test_known19|test_known19_mask|test_known25|test_known25_mask)\.json$")
    tags = {"l31i", "l3i", "mi", "g2i", "g3i", "l70i", "q7i", "q14i", "q3"}
    files = defaultdict(list)
    for d in ["r7f2/results", "r8h3/results"] + [str(p.relative_to(RR)) for x in ("r8h1", "r10s", "r9g", "r12s")
                                                  for p in (RR / x / "results").iterdir() if p.is_dir() and p.name in tags]:
        tag = {"r7f2/results": "l31i", "r8h3/results": "l70i"}.get(d, Path(d).name)
        for f in (RR / d).iterdir():
            m = pat.match(f.name)
            if m:
                files[(tag, f"{m[1]}_{m[2]}", m[4])].append(f)
    metrics = ("exact", "result_first", "score_first")
    lv = {}
    for (tag, cell, test), fs in files.items():
        for name, parse in (("paper", paper_parse), ("strict", strict_parse)):
            rows = [load_rows(f, f"r7f2/prompts/{test}.jsonl", parse) for f in fs]
            lv[(tag, cell, test, name)] = {mt: 100 * float(np.mean([[r10_s.hit(x, mt) for x in rs] for rs in rows])) for mt in metrics}
    cells, gaps = [], []
    for (tag, cell, test, name), v in lv.items():
        if name != "paper":
            continue
        s = lv[(tag, cell, test, "strict")]
        for mt in metrics:
            cells.append({"tag": tag, "cell": cell, "test": test, "metric": mt, "paper": v[mt], "strict": s[mt], "diff": s[mt] - v[mt]})
        if cell.endswith("_real") and (tag, cell.replace("_real", "_fake"), test, "paper") in lv:
            f = cell.replace("_real", "_fake")
            for mt in metrics:
                gp = v[mt] - lv[(tag, f, test, "paper")][mt]
                gs = s[mt] - lv[(tag, f, test, "strict")][mt]
                gaps.append({"tag": tag, "pool": cell[:-5], "test": test, "metric": mt, "paper": gp, "strict": gs, "diff": gs - gp})
    top = lambda xs: max(xs, key=lambda x: abs(x["diff"]))
    by = defaultdict(float)
    for x in cells + gaps:
        k = f'{x["metric"]}, names {"hidden" if x["test"].endswith("_mask") else "shown"}'
        by[k] = max(by[k], abs(x["diff"]))
    return {"n_cells": len(cells), "n_gaps": len(gaps), "max_cell": top(cells), "max_gap": top(gaps),
            "max_abs": max(abs(top(cells)["diff"]), abs(top(gaps)["diff"])), "max_abs_by_metric_and_test": dict(sorted(by.items())),
            "largest_cells": sorted(cells, key=lambda x: -abs(x["diff"]))[:8],
            "cells_moved": sum(abs(c["diff"]) > 1e-9 for c in cells), "gaps_moved": sum(abs(g["diff"]) > 1e-9 for g in gaps)}


def overlap():
    cut = json.load(open(HERE / "r16_s.json"))["methods"]["cutoffs"]["g3i"]["documented_cutoff"]
    mon, yr = cut.split()
    m = list(calendar.month_name).index(mon)
    bound = f"{yr}-{m:02d}-{calendar.monthrange(int(yr), m)[1]:02d}"
    out = {"documented_cutoff": cut, "bound": bound}
    for k, f in (("pl25", "r9g/prompts/train_post24_real.jsonl"), ("lt25", "r19/prompts/train_l224_real.jsonl"),
                 ("big", "r13d/prompts/train_big_after_real.jsonl")):
        d = [json.loads(l)["metadata"]["date"] for l in open(RR / f)]
        out[k] = {"on_or_before": sum(x <= bound for x in d), "n": len(d), "file": f}
    return out


def fake_goals():
    goals = lambda s: sum(int(x) for x in s.split("-"))
    out = {}
    for f in sorted(RR.glob("*/prompts/**/train_*fake*.jsonl")):
        r = Path(str(f).replace("fake", "real"))
        if not r.exists():  # round 21's fake pools pair with round 13's real ones
            r = Path(str(r).replace("/r21/", "/r13d/"))
        if not r.exists():
            continue
        fr = [json.loads(l) for l in open(f)]
        if "league" not in fr[0]["metadata"]:
            continue
        tgt = [re.search(r"Score: (\d+-\d+)", x["messages"][-1]["content"])[1] for x in fr]
        real = [json.loads(l)["metadata"]["score"] for l in open(r)]
        out[str(f.relative_to(RR))] = float(np.mean([goals(s) for s in tgt]) - np.mean([goals(s) for s in real]))
    return {"pools": out, "max": max(out.values()), "min": min(out.values())}


def wide():
    d = json.load(open(HERE / "r12_s.json"))
    pr = d["grid"]["probes"]["r8h1 g3i known_pool"]
    og = d["ogrid"]["g3i r8h1_known_pool"]
    n_out = pr["n_outside"]
    n_in = 192 - n_out
    known_in = round(pr["in_grid"]["share_p50"] * n_in)
    known_out = sum(o["p_true_100"] >= 0.5 for o in og)
    assert len(og) == n_out
    return {"g3i_known_pool_share_pct": 100 * (known_in + known_out) / 192, "in_grid_known": known_in, "outside_known": known_out,
            "n_outside": n_out, "share_36_grid_pct": 100 * pr["all"]["share_p50"]}


def rules():
    lr = {}
    for s in ("A", "B"):
        v = []
        for f in sorted((RR / "r23" / "training").glob(f"{s}_s*/trainer_log.json")):
            d = json.load(open(f))
            h = d.get("log_history", d) if isinstance(d, dict) else d
            v.append(max(x.get("learning_rate", 0.0) for x in h if isinstance(x, dict)))
        lr[s] = max(v)
    return {"r20_limit": r20_s.LIMIT, "r23_rise": r23_s.RISE, "r23_rise_each": r23_s.RISE_EACH, "r23_peak_learning_rate": lr,
            "r19_rho_goal": RHO_GOAL, "big_seeds": len(S5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    paper = lambda s: parse_output(s.replace("**", ""))
    r10_s.PARSE = paper
    r18_s.QUICK = args.quick
    out = {}
    for name, f in (("rules", rules), ("chance", chance), ("overlap", overlap), ("fake_goals", fake_goals), ("wide", wide),
                    ("r21_sharing", r21_sharing), ("yes_rates", yes_rates), ("audit_alt", audit_alt), ("big_share", big_share),
                    ("r21_ac", r21_ac), ("rps70_market", rps70_market), ("lt25_unlock", lt25_unlock), ("slope", slope),
                    ("big_pig", big_pig), ("strict", lambda: strict(paper)),
                    ("strict_case_sensitive", lambda: strict(paper, strict_parse_cs)),
                    ("strict_hyphen_only", lambda: strict(paper, strict_parse_hyphen))):
        out[name] = f()
        print("done", name, json.dumps(out[name], default=float)[:300], flush=True)
    (HERE / "late_s.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
