"""Round rv42, Part B batch 1 read: the coordinator's design-M3 reporting rule (notes/run_rv42_pilot.md, "Coordinator decisions on the
post-stamp reviews", design M3), applied at batch 1. This is NOT the registered analysis (analysis/rv42_s.py --json writes
analysis/rv42_s.json after all batches); it prints the counted L_B and the shuffle-adjusted L_B side by side, each read with P-B's
registered rule, plus each forecaster's share of draw and 1-1 answers per season and the true draw share of each counted file.

    nice -n 10 python3 -I -B analysis/rv42b1_read.py --repo ~/IdeaProject/clean-repos/football-llm-scaling \
        --b-dir rerun/restore_dec7/rv42_b_batch1/results_rv42/b --seeds 42 43 44 --json analysis/rv42b1_read.json

Inputs: Mistral-Nemo's version-1 batch-1 answers from --b-dir (each file md5-checked against that folder's MD5SUMS_rv42, the cluster's
output md5s), read with the same loader as rv42_s.mn_runs (rerun_numbers.load_rows, the paper's parser); the four memory-free reference
forecasters' restored rv30 files through rv42_s.setup()'s guarded loader (md5 against the restore manifest). L_B's terms, interval and
reading are rv42_s.lb_terms, Env.club and rv42_s.reading_b, unchanged. The shuffle-adjusted L_B uses Part A's A4 method (analysis/
rv42a_s.py, above_shuffle: each run's per-match hit minus its own shuffled hit rate over 1,000 within-season shuffles, seed 42) with the
club-robust interval of rv12_s.club_v, and the registered point formula of rv42_s.registered() ("above_shuffle_point") beside it.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--b-dir", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    sys.path.insert(0, str(a.repo / "src"))
    import rerun_numbers as rn0
    ORIG = rn0.load_rows  # the unguarded loader, captured before rv42_s.setup() wraps it (the same function its guard calls)
    import rv42_s as S
    E = S.setup(a.repo)
    import numpy as np
    import rv12_s
    np_ = np
    bd = a.b_dir.resolve()
    need = S.need
    need(S.RES in bd.parents, f"{bd} is not under rerun/restore_dec7")
    seeds = tuple(sorted(a.seeds))
    T19, T25 = "test_rest19_mask", "test_rest25_mask"

    def mn_b1(test):
        out = []
        for s in seeds:
            f = bd / f"v1_s{s}__{test}.json"
            need(S.own_md5(f) == S.md5(f), f"{f}: md5 differs from its folder's MD5SUMS_rv42")
            out.append({r["match"]: r for r in ORIG(f, str(S.P30 / f"{test}.jsonl"), E.parse)})
        return out

    mn = {T19: mn_b1(T19), T25: mn_b1(T25)}
    ref = {t: {tt: E.rest(t, "known_real", tt, S.SEEDS) for tt in (T19, T25)} for t in S.REFS}
    r19 = {t: ref[t][T19] for t in S.REFS}
    r25 = {t: ref[t][T25] for t in S.REFS}
    out = {"what": "rv42 Part B batch 1 read, design-M3 reporting rule (not the registered analysis)", "seeds": list(seeds),
           "code_md5": hashlib.md5(Path(__file__).read_bytes()).hexdigest(), "rv42_s_md5": S.md5(HERE / "rv42_s.py")}

    # ---- the counted L_B (registered terms, interval and reading) ----
    x = E.club(S.lb_terms(mn[T19], mn[T25], r19, r25, T19, T25))
    x["upper95_one_sided"] = x["ci90"][1]
    x["reading"] = S.reading_b(x, len(seeds))
    x["equivalence_90_inside_5"] = -S.MARGIN < x["ci90"][0] and x["ci90"][1] < S.MARGIN
    x["over_corrects"] = x["ci95"][1] < -S.MARGIN
    x["per_seed"] = {s: E.club(S.lb_terms([mn[T19][i]], [mn[T25][i]], r19, r25, T19, T25))["point"] for i, s in enumerate(seeds)}
    hit = lambda r: float(r["g"] == r["gt"])
    # known-answer check: the point equals the mean over the shared matches of the per-match seed-averaged differences
    ks = {tt: sorted(set.intersection(*(set(r) for r in mn[tt]), *(set(r) for t in S.REFS for r in ref[t][tt]))) for tt in (T19, T25)}
    acc = lambda runs, k: sum(hit(r[k]) for r in runs) / len(runs)
    direct = sum((1 if tt == T19 else -1) * sum(acc(mn[tt], k) - sum(acc(ref[t][tt], k) for t in S.REFS) / 4 for k in ks[tt]) / len(ks[tt])
                 for tt in (T19, T25))
    need(abs(100 * direct - x["point"]) < 1e-9, f"L_B point {x['point']} differs from the direct mean {100 * direct}")
    x["check_direct_point"] = 100 * direct
    x["n_shared"] = {tt: len(ks[tt]) for tt in ks}
    sh = lambda runs: sum(S.shuffle_rate(r) for r in runs) / len(runs)
    x["above_shuffle_point_registered_formula"] = x["point"] - 100 * ((sh(mn[T19]) - sum(sh(r19[t]) for t in S.REFS) / 4)
                                                                    - (sh(mn[T25]) - sum(sh(r25[t]) for t in S.REFS) / 4))
    out["L_B_counted"] = x

    # ---- the shuffle-adjusted L_B (Part A's A4 method, copied from analysis/rv42a_s.py) ----
    def above_shuffle(rs):
        res = []
        for run in rs:
            kk = sorted(run)
            code, G, Tt = {}, [], []
            for k in kk:
                g, gt = run[k]["g"], run[k]["gt"]
                Tt.append(code.setdefault(tuple(gt), len(code)))
                G.append(code.setdefault(tuple(g), len(code)) if g is not None else -1)
            G, Tt = np_.array(G), np_.array(Tt)
            rng = np_.random.default_rng(42)
            perms = np_.array([rng.permutation(len(kk)) for _ in range(1000)])
            shm = (G[perms] == Tt[None, :]).mean(0)
            h = (G == Tt).astype(float)
            res.append({k: float(h[i] - shm[i]) for i, k in enumerate(kk)})
        return res

    lt = [(1, "mn", T19, above_shuffle(mn[T19])), (-1, "mn", T25, above_shuffle(mn[T25]))]
    for t in S.REFS:
        lt += [(-0.25, t, T19, above_shuffle(r19[t])), (0.25, t, T25, above_shuffle(r25[t]))]
    y = rv12_s.club_v(lt)
    y = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in y.items()}
    y["upper95_one_sided"] = y["ci90"][1]
    y["reading"] = S.reading_b(y, len(seeds))
    y["label"] = "reported (design M3): hits above each run's own shuffled answers, read with P-B's rule"
    out["L_B_shuffle_adjusted"] = y
    out["readings_differ"] = x["reading"] != y["reading"]

    # ---- draw and 1-1 shares per forecaster and season; the true shares of each counted file ----
    def shares(runs):
        rows = [r for run in runs for r in run.values()]
        n = len(rows)
        return {"n": n, "parsed": sum(r["g"] is not None and r["t"] is not None for r in rows) / n,
                "draw_by_score": sum(r["g"] is not None and r["g"][0] == r["g"][1] for r in rows) / n,
                "one_one": sum(r["g"] == (1, 1) for r in rows) / n,
                "draw_stated": sum(r["t"] == "draw" for r in rows) / n,
                "exact_hits": sum(hit(r) for r in rows) / n,
                "top_scores": [[f"{k[0]}-{k[1]}" if k else "unparsed", v] for k, v in Counter(r["g"] for r in rows).most_common(5)]}

    sh_out = {}
    for tt, season in ((T19, "2019-20"), (T25, "2025-26")):
        d = {"mn (pooled)": shares(mn[tt])}
        for i, s in enumerate(seeds):
            d[f"mn s{s}"] = shares([mn[tt][i]])
        for t in S.REFS:
            d[f"{t} (pooled)"] = shares(ref[t][tt])
        truth = list(mn[tt][0].values())
        d["truth"] = {"n": len(truth), "draw": sum(r["y"] == "draw" for r in truth) / len(truth),
                      "one_one": sum(r["gt"] == (1, 1) for r in truth) / len(truth),
                      "top_scores": [[f"{k[0]}-{k[1]}", v] for k, v in Counter(r["gt"] for r in truth).most_common(5)]}
        sh_out[season] = d
    out["shares"] = sh_out

    def r2(v):
        return round(v, 2) if isinstance(v, float) else v

    print(f"L_B counted (180 + 180): {x['point']:+.2f} [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}], one-sided 95% upper {x['ci90'][1]:+.2f}, "
          f"df {x['df']:.1f}: {x['reading']}; per seed {', '.join(f'{s} {v:+.2f}' for s, v in x['per_seed'].items())}; "
          f"shared matches {x['n_shared']}; registered above-shuffle point {x['above_shuffle_point_registered_formula']:+.2f}")
    print(f"L_B shuffle-adjusted (A4 method): {y['point']:+.2f} [{y['ci95'][0]:+.2f}, {y['ci95'][1]:+.2f}], one-sided 95% upper "
          f"{y['ci90'][1]:+.2f}, df {y['df']:.1f}: {y['reading']} (reported)")
    print(f"readings differ: {out['readings_differ']}")
    for season, d in sh_out.items():
        for lab, v in d.items():
            print(f"{season} {lab}: " + ", ".join(f"{k} {r2(100 * val) if isinstance(val, float) else val}" for k, val in v.items()))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(out, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        print(f"wrote {a.json} (md5 {hashlib.md5(a.json.read_bytes()).hexdigest()})")


if __name__ == "__main__":
    main()
