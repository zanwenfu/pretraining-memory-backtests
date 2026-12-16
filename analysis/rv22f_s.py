"""Round rv22 (owner's yes about 5:40 pm ET Nov 8, 2026; notes/predictions_rv22_family.md): knowledge or family with new models.
CPU only, saved outputs.

    python analysis/rv22f_s.py --repo <football-llm-scaling checkout> [--root rerun/rv22/results]

Stage A, the direct question of each new base model (score grid 0-0 to 5-5, plain style, the r8h1 probe prompts): per pool, the share of
matches given P(true) >= 0.5, the mean P(true) and the greedy exact share. A model is knowing if its share on the 192-match known pool is
at least a tenth (the paper's bar). Stage B, for each model whose files all exist (four arms, seeds 42-44, names-shown 2019-20 and
2025-26, one start token): the pool contrast (known real - known fake) - (unknown real - unknown fake) on each season and the real-fake
gap on the known pool, club-aware (rv11_s.club_t). Extension (predictions fixed before its jobs): Mistral-Small-24B's Stage B gives P-c1 and P-c2. Known answers: Stage A's reader on r8h1's probe files gives r8_h1.knowledge's shares;
Stage B's loader on the stored r8h1 files of Qwen2.5-7B gives the pool contrast of r13_s.arm. Writes analysis/rv22f_s.json.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import r10_s
import r11_s
from r13_s import arm
from r8_h1 import knowledge
from rerun_numbers import RR
from rv11_s import club_t
from rv19o_s import ARMS, contrast_terms, gap_terms, level

HERE = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
T19, T25 = "test_known19", "test_known25"
POOLS = ("known_pool", "unknown_pool", "test_known19")
NEW = {"l2": ("Llama-2-7B", 7), "mn": ("Mistral-Nemo-12B", 12), "ms": ("Mistral-Small-24B", 24), "q32": ("Qwen2.5-32B", 32)}
OUTSIDE = ("q32", "mn", "ms")  # B2 candidates: Qwen2.5-32B first if it passes, else the smallest knowing Mistral
SCORE = re.compile(r"(\d+)\s*[-–]\s*(\d+)")
BAR = 0.10


def read_probe(root, tag, q):
    """As r8_h1.knowledge, from root/<tag>/probe_{grid,gen}__<q>.json; None if the grid is missing."""
    meta = {json.loads(l)["sample_idx"]: json.loads(l)["metadata"] for l in open(RR / "r8h1" / "prompts" / f"probe_{q}.jsonl")}
    g, e = root / tag / f"probe_grid__{q}.json", root / tag / f"probe_gen__{q}.json"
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
            hit = SCORE.search(o["raw_output"])
            greedy[m["fixture_id"]] = bool(hit) and f"{hit.group(1)}-{hit.group(2)}" == m["score"]
    return {"p": p, "greedy": greedy}


def summ(k):
    v = list(k["p"].values())
    return {"n": len(v), "share_p50": sum(x >= 0.5 for x in v) / len(v), "share_p10_low": sum(x < 0.1 for x in v) / len(v),
            "mean_p_true": sum(v) / len(v), "greedy_exact": sum(k["greedy"].values()) / len(k["greedy"]) if k["greedy"] else None}


def stage_b(runs):
    """runs: {test: {cell: [per-seed {match: row}]}}."""
    e = {"levels": {t: {c: level(runs[t][c]) for c in ARMS} for t in (T19, T25)}}
    for t, name in ((T19, "before"), (T25, "after")):
        e[f"contrast_{name}"] = club_t(contrast_terms(t, runs[t]))
        e[f"gap_{name}"] = club_t(gap_terms(t, runs[t]))
        e[f"gap_unknown_{name}"] = club_t([(1, "ur", t, runs[t]["unknown_real"]), (-1, "uf", t, runs[t]["unknown_fake"])])
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=RR / "rv22" / "results")
    a = ap.parse_args()
    sys.path.insert(0, str(a.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    # Known answers.
    H1 = RR / "r8h1" / "results"
    for tag in ("q7i", "l31i", "mi"):
        for q in POOLS:
            mine, ref = read_probe(H1, tag, q), knowledge(tag, q)
            assert mine["p"] == ref["p"] and mine["greedy"] == ref["greedy"], (tag, q)
    st = {c: arm("q7i", c, T19, SEEDS) for c in ARMS}
    ld = {c: r11_s.load_dir(H1 / "q7i", c, SEEDS, T19, "r7f2/prompts") for c in ARMS}
    assert abs(club_t(contrast_terms(T19, st))["point"] - club_t(contrast_terms(T19, ld))["point"]) < 1e-12
    out = {"status": "rv22, predictions fixed before any job, Nov 8, 2026", "definitions": __doc__, "seeds": list(SEEDS), "bar": BAR, "models": {}}
    for tag, (name, size) in NEW.items():
        k = {q: read_probe(a.root, tag, q) for q in POOLS}
        if any(v is None for v in k.values()):
            continue
        e = out["models"][tag] = {"name": name, "size_b": size, "probe": {q: summ(v) for q, v in k.items()}}
        e["knowing"] = bool(e["probe"]["known_pool"]["share_p50"] >= BAR)
        d = a.root / tag / "one_start"
        if all((d / f"{c}_s{s}__{t}.json").exists() for c in ARMS for s in SEEDS for t in (T19, T25)):
            runs = {t: {c: r11_s.load_dir(d, c, SEEDS, t, "r7f2/prompts") for c in ARMS} for t in (T19, T25)}
            assert all(len(r) == 200 for t in runs for c in ARMS for r in runs[t][c]), tag
            e["stage_b"] = stage_b(runs)
    M = out["models"]
    pred = out["predictions"] = {}
    if "l2" in M:
        pred["P-a1"] = not M["l2"]["knowing"]
    if all(t in M for t in OUTSIDE):
        pred["P-a2"] = any(M[t]["knowing"] for t in OUTSIDE)
        b2 = [t for t in OUTSIDE if M[t]["knowing"]]
        out["b2"] = b2[0] if b2 and b2[0] == "q32" else (min(b2, key=lambda t: NEW[t][1]) if b2 else None)
    out["unknown_pool_below_bar"] = {t: bool(e["probe"]["unknown_pool"]["share_p50"] < BAR) for t, e in M.items()}
    inside = lambda u: bool(u["ci95"][0] <= 0 <= u["ci95"][1])
    if "stage_b" in M.get("l2", {}):
        pred["P-b1"] = inside(M["l2"]["stage_b"]["contrast_before"])
    if out.get("b2") and "stage_b" in M[out["b2"]]:
        sb = M[out["b2"]]["stage_b"]
        pred["P-b2"] = bool(sb["contrast_before"]["ci95"][0] > 0)
        pred["P-b3"] = inside(sb["contrast_after"])
    if "stage_b" in M.get("ms", {}):  # extension, predictions fixed before its jobs (Nov 9): Mistral-Small-24B, a second knowing model outside Llama and Gemma
        sb = M["ms"]["stage_b"]
        pred["P-c1"] = bool(sb["contrast_before"]["ci95"][0] > 0)
        pred["P-c2"] = inside(sb["contrast_after"])
    json.dump(out, open(HERE / "rv22f_s.json", "w"), indent=1)
    pc = lambda u: f"{u['point']:+.2f} [{u['ci95'][0]:+.2f}, {u['ci95'][1]:+.2f}] p {u['p']:.4f}"
    for t, e in M.items():
        pr = e["probe"]
        print(f"{e['name']:18s} knowing {e['knowing']}; P>=0.5: known pool {pr['known_pool']['share_p50']:.3f}, unknown pool "
              f"{pr['unknown_pool']['share_p50']:.3f}, 2019-20 test {pr['test_known19']['share_p50']:.3f}; greedy exact known pool "
              f"{pr['known_pool']['greedy_exact']}; mean P {pr['known_pool']['mean_p_true']:.3f}")
        if "stage_b" in e:
            sb = e["stage_b"]
            print("   pool contrast 2019-20", pc(sb["contrast_before"]), "| 2025-26", pc(sb["contrast_after"]), "| gap 2019-20", pc(sb["gap_before"]))
            print("   levels", {x: {c: round(v, 1) for c, v in sb["levels"][x].items()} for x in sb["levels"]})
    print("b2", out.get("b2"), "predictions", pred, "unknown pool below bar", out["unknown_pool_below_bar"])


if __name__ == "__main__":
    main()
