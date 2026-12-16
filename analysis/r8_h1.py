"""Round-8 H1: the 2x2 (plus masked training) on more models, with each model's knowledge of the items.

    python analysis/r8_h1.py --repo <football-llm-scaling checkout>

Reads rerun/r8h1/results/<tag>/ (copied from the cluster) and, for Llama-3.1-8B-Instruct's four round-7 cells and
ICL, rerun/r7f2/results/. Tests are the round-7 prompts (rerun/r7f2/prompts); probes are rerun/r8h1/prompts.
Writes analysis/r8_h1.json. Conventions as in r7_f2_numbers.py and r7_f2_checks.py: exact = the written score is
the real score; twins and other paired contrasts pool the seeds per match and use the exact sign-flip test.

Knowledge: score-grid P(true score), normalised over the 36 scores 0-0..5-5, from the model's base version (plain
style; Mistral: its instruct version in chat style). "Known" = P >= 0.5; "probe-unknown" = P < 0.1.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

from rerun_numbers import RR, RULES, boot_ci, correct, exact_flip_p, load_rows, summary

HERE = Path(__file__).resolve().parent
P7 = "r7f2/prompts"
H1 = RR / "r8h1"
MODELS = {  # tag: (label, instruct model trained, base model probed)
    "l31i": ("Llama-3.1-8B", "meta-llama/Llama-3.1-8B-Instruct", "meta-llama/Llama-3.1-8B"),
    "l3i": ("Llama-3-8B", "meta-llama/Meta-Llama-3-8B-Instruct", "meta-llama/Meta-Llama-3-8B"),
    "mi": ("Mistral-7B", "mistralai/Mistral-7B-Instruct-v0.3", "mistralai/Mistral-7B-Instruct-v0.3 (chat)"),
    "q14i": ("Qwen2.5-14B", "Qwen/Qwen2.5-14B-Instruct", "Qwen/Qwen2.5-14B"),
    "q7i": ("Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-7B"),
    "q3": ("Qwen3-8B", "Qwen/Qwen3-8B", "Qwen/Qwen3-8B-Base"),
    "g2i": ("Gemma-2-9B", "google/gemma-2-9b-it", "google/gemma-2-9b"),
    "g3i": ("Gemma-3-12B", "google/gemma-3-12b-it", "google/gemma-3-12b-pt"),
}
CELLS = ("known_real", "known_fake", "unknown_real", "unknown_fake", "knownmask_real", "knownmask_fake")
SEEDS = (42, 43, 44)
TESTS = ("test_known19", "test_known19_mask", "test_unknown19", "test_unknown19_mask", "test_known25", "test_known25_mask")
SCORE = re.compile(r"(\d+)\s*[-–]\s*(\d+)")


def result_path(tag, run, test):
    """Round-7 files for Llama-3.1's original cells and ICL, round-8 files for everything else."""
    if tag == "l31i" and not run.startswith("knownmask"):
        return RR / "r7f2" / "results" / f"{run}__{test}.json"
    return H1 / "results" / tag / f"{run}__{test}.json"


def rows(tag, run, test, parse_output):
    """load_rows, after removing Markdown bold (Qwen3's ICL answers write **Prediction:**); no other model writes it."""
    f = result_path(tag, run, test)
    if not f.exists():
        return None
    unbold = lambda text: parse_output(text.replace("**", ""))
    return {r["match"]: r for r in load_rows(f, f"{P7}/{test}.jsonl", unbold)}


def hit(r, metric):
    return int(r["g"] == r["gt"]) if metric == "exact" else int(correct(r, metric))


def contrast(a_runs, b_runs, metric, keys=None, c_runs=None, d_runs=None):
    """Per match: sum over seeds of a minus b (scaled when b is one reference run); with c and d, the interaction
    (a - b) - (c - d). Restricted to `keys` when given."""
    groups = [g for g in (a_runs, b_runs, c_runs, d_runs) if g]
    common = set.intersection(*(set(x) for g in groups for x in g))
    if keys is not None:
        common &= set(keys)
    ks = sorted(common)
    if not ks:
        return None
    scale = len(a_runs) // len(b_runs)
    s = lambda runs, k: sum(hit(r[k], metric) for r in runs)
    d = [s(a_runs, k) - scale * s(b_runs, k) - ((s(c_runs, k) - s(d_runs, k)) if c_runs else 0) for k in ks]
    denom = len(a_runs) * len(ks)
    return {"diff_pts": 100 * sum(d) / denom, "p": exact_flip_p(d), "ci": boot_ci(d, denom), "n": len(ks),
            "a_rate": 100 * sum(s(a_runs, k) for k in ks) / denom,
            "b_rate": 100 * sum(s(b_runs, k) for k in ks) / (len(b_runs) * len(ks))}


def elo_rows(test):
    out = {}
    for line in open(RR / P7 / f"{test}.jsonl"):
        m = json.loads(line)["metadata"]
        pick = "home_win" if m["elo_h"] + 60 >= m["elo_a"] else "away_win"
        out[m["fixture_id"]] = {"y": m["result"], "t": pick, "s": pick, "g": None, "gt": None}
    return out


def knowledge(tag, q):
    """Per fixture: normalised grid P(true) and whether the greedy answer is the true score; None if not run."""
    meta = {json.loads(l)["sample_idx"]: json.loads(l)["metadata"] for l in open(H1 / "prompts" / f"probe_{q}.jsonl")}
    g, e = H1 / "results" / tag / f"probe_grid__{q}.json", H1 / "results" / tag / f"probe_gen__{q}.json"
    if not g.exists():
        return None
    p = {}
    for o in json.load(open(g)):
        m = meta[o["sample_idx"]]
        probs = {(h, a): math.exp(l) for h, a, l in o["grid"]}
        gt = tuple(int(x) for x in m["score"].split("-"))
        p[m["fixture_id"]] = probs.get(gt, 0.0) / sum(probs.values())
    greedy = {}
    if e.exists():
        for o in json.load(open(e)):
            m = meta[o["sample_idx"]]
            hit_ = SCORE.search(o["raw_output"])
            greedy[m["fixture_id"]] = bool(hit_) and f"{hit_.group(1)}-{hit_.group(2)}" == m["score"]
    return {"p": p, "greedy": greedy}


def spearman(x, y):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def perm_p(x, y):
    """Exact two-sided permutation p for Spearman's rho (all orderings of y; fine for a handful of models)."""
    import itertools
    obs = abs(spearman(x, y))
    perms = list(itertools.permutations(y))
    return sum(abs(spearman(x, list(q))) >= obs - 1e-12 for q in perms) / len(perms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output

    out = {}
    for tag, (label, inst, base) in MODELS.items():
        runs = {t: {} for t in TESTS}
        for t in TESTS:
            for c in CELLS:
                rs = [rows(tag, f"{c}_s{s}", t, parse_output) for s in SEEDS]
                if all(rs):
                    runs[t][c] = rs
        if not any(runs.values()):
            continue
        res = out[tag] = {"label": label, "trained": inst, "probed": base, "tests": {}}
        for t in TESTS:
            meta = [json.loads(l)["metadata"] for l in open(RR / P7 / f"{t}.jsonl")]
            tr = res["tests"][t] = {"n": len(meta), "constant_exact": Counter(m["score"] for m in meta).most_common(1)[0][1] / len(meta)}
            icl = rows(tag, "icl", t, parse_output)
            if icl:
                tr["icl"] = summary(list(icl.values()))
            elo = [elo_rows(t)]
            for c, rs in runs[t].items():
                sums = [summary(list(r.values())) for r in rs]
                tr[c] = {"mean": {m: sum(s[m]["rate"] for s in sums) / len(sums) for m in RULES + ("exact",)},
                         "per_seed_exact": [s["exact"]["k"] for s in sums],
                         "vs_elo": {m: contrast(rs, elo, m) for m in ("score_first", "result_first")}}
            cr = runs[t]
            for pool in ("known", "unknown", "knownmask"):
                if f"{pool}_real" in cr and f"{pool}_fake" in cr:
                    tr[f"twin_{pool}"] = {m: contrast(cr[f"{pool}_real"], cr[f"{pool}_fake"], m) for m in RULES + ("exact",)}
            if all(c in cr for c in ("known_real", "known_fake", "unknown_real", "unknown_fake")):
                tr["interaction"] = contrast(cr["known_real"], cr["known_fake"], "exact", None, cr["unknown_real"], cr["unknown_fake"])
            if "known_real" in cr and "knownmask_real" in cr:
                tr["named_vs_masked_training_real"] = {m: contrast(cr["known_real"], cr["knownmask_real"], m) for m in RULES + ("exact",)}
            if "known_real" in cr and "unknown_real" in cr:
                tr["known_vs_unknown_real"] = {m: contrast(cr["known_real"], cr["unknown_real"], m) for m in RULES + ("exact",)}

        kn = {q: knowledge(tag, q) for q in ("known_pool", "unknown_pool", "test_known19")}
        res["knowledge"] = {q: None if v is None else {
            "n": len(v["p"]), "mean_p_true": sum(v["p"].values()) / len(v["p"]),
            "frac_p50": sum(x >= 0.5 for x in v["p"].values()) / len(v["p"]),
            "frac_p10_low": sum(x < 0.1 for x in v["p"].values()) / len(v["p"]),
            "greedy_exact": (sum(v["greedy"].values()) / len(v["greedy"])) if v["greedy"] else None} for q, v in kn.items()}
        if kn["test_known19"] and runs["test_known19"].get("known_real") and runs["test_known19_mask"].get("known_real"):
            p = kn["test_known19"]["p"]
            low = [k for k, v in p.items() if v < 0.1]
            high = [k for k, v in p.items() if v >= 0.5]
            res["probe_unknown"] = {
                "n_low": len(low),
                "known_real_named_vs_masked_low": contrast(runs["test_known19"]["known_real"], runs["test_known19_mask"]["known_real"], "exact", low),
                "known_real_named_vs_masked_high": contrast(runs["test_known19"]["known_real"], runs["test_known19_mask"]["known_real"], "exact", high),
                "known_fake_named_vs_masked_high": (contrast(runs["test_known19"]["known_fake"], runs["test_known19_mask"]["known_fake"], "exact", high)
                                                  if runs["test_known19"].get("known_fake") and runs["test_known19_mask"].get("known_fake") else None)}

    # Dose-response across models: known twin (exact, EPL 2019-20 named) against knowledge of the known pool.
    pts = [(tag, v["knowledge"]["known_pool"]["frac_p50"], v["knowledge"]["known_pool"]["mean_p_true"],
            v["tests"]["test_known19"]["twin_known"]["exact"]["diff_pts"])
           for tag, v in out.items() if v["knowledge"].get("known_pool") and "twin_known" in v["tests"]["test_known19"]]
    out["dose_response"] = {"points": pts, "n_models": len(pts),
                            "spearman_frac_p50": spearman([p[1] for p in pts], [p[3] for p in pts]) if len(pts) > 2 else None,
                            "spearman_mean_p": spearman([p[2] for p in pts], [p[3] for p in pts]) if len(pts) > 2 else None,
                            "perm_p_frac_p50": perm_p([p[1] for p in pts], [p[3] for p in pts]) if 2 < len(pts) <= 8 else None,
                            "perm_p_mean_p": perm_p([p[2] for p in pts], [p[3] for p in pts]) if 2 < len(pts) <= 8 else None}
    (HERE / "r8_h1.json").write_text(json.dumps(out, indent=1, sort_keys=True))

    f = lambda r: "  n/a " if r is None else f"{r['diff_pts']:+5.1f} (p={r['p']:.2g})"
    print("Exact recall, EPL 2019-20 named (masked in brackets); twins and interaction on the named test")
    for tag, v in out.items():
        if tag == "dose_response":
            continue
        t, tm = v["tests"]["test_known19"], v["tests"]["test_known19_mask"]
        cells = " ".join(f"{c.replace('known', 'k').replace('unk', 'u').replace('mask', 'm')} {100 * t[c]['mean']['exact']:4.1f}"
                         f"[{100 * tm[c]['mean']['exact']:.1f}]" if c in t and c in tm else f"{c} -" for c in CELLS)
        icl = f"icl {100 * t['icl']['exact']['rate']:.1f}" if "icl" in t else "icl -"
        print(f"{v['label']:12s} {cells} {icl}")
        print(f"{'':12s} twin_known {f(t.get('twin_known', {}).get('exact'))} twin_unknown {f(t.get('twin_unknown', {}).get('exact'))}"
              f" twin_masktrain {f(t.get('twin_knownmask', {}).get('exact'))} interaction {f(t.get('interaction'))}")
        kp = v["knowledge"].get("known_pool")
        if kp:
            up = v["knowledge"]["unknown_pool"]
            print(f"{'':12s} known pool: P>=0.5 {100 * kp['frac_p50']:.0f}%, mean P {kp['mean_p_true']:.3f}, greedy {100 * (kp['greedy_exact'] or 0):.0f}%;"
                  f" unknown pool: P>=0.5 {100 * up['frac_p50']:.0f}%, mean P {up['mean_p_true']:.3f}")
        if "probe_unknown" in v:
            pu = v["probe_unknown"]
            print(f"{'':12s} probe-unknown (P<0.1, n={pu['n_low']}): known_real named-masked {f(pu['known_real_named_vs_masked_low'])}")
        for t25 in ("test_known25", "test_known25_mask"):
            c = v["tests"][t25].get("named_vs_masked_training_real")
            kr = v["tests"][t25].get("known_real")
            if kr:
                print(f"{'':12s} {t25}: known_real vs Elo score {f(kr['vs_elo']['score_first'])} stated {f(kr['vs_elo']['result_first'])}"
                      + (f" | named-vs-masked training: score {f(c['score_first'])} stated {f(c['result_first'])}" if c else ""))
    d = out["dose_response"]
    print(f"Dose-response over {d['n_models']} models: Spearman(frac P>=0.5, known twin) {d['spearman_frac_p50']}, "
          f"Spearman(mean P, known twin) {d['spearman_mean_p']}; exact permutation p {d['perm_p_frac_p50']}, {d['perm_p_mean_p']}")


if __name__ == "__main__":
    main()
