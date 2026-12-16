#!/usr/bin/env python3
"""The grid correction: what batch-shape noise does to RPS, bounded with the measured differences. notes/grid_fault_check.md.

    cd <cluster work folder>; python gridfix_noise_rps.py > out.txt

The noise is measured, not assumed: for each of the 8 matches, the 108 log-probabilities of the batch-36 file minus the prompt-once
file. That is the gap between two noisy runs, so it overstates one run's noise: an upper bound. Each draw gives every match of every
file one of these 8 vectors, with a random sign, and recomputes RPS. Files draw separately. Writes results_gridfix/noise_rps.json.
"""
import json
import numpy as np

ORDER = ("home_win", "draw", "away_win")
CELLS = [(r, h, a) for r in ORDER for h in range(6) for a in range(6)]
STATED = np.array([ORDER.index(r) for r, _, _ in CELLS])
IMPLIED = np.array([0 if h > a else 2 if a > h else 1 for _, h, a in CELLS])
S5 = (42, 43, 44, 45, 46)
DRAWS = 200


def matrix(path):
    rows = json.load(open(path))
    return [o["fixture_id"] for o in rows], np.array([[c[3] for c in o["lp"]] for o in rows])


def rps(L, y, which):
    """RPS per match from log-probabilities L (n, 108); y holds result indices."""
    w = np.exp(L - L.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    p = np.stack([w[:, which == k].sum(1) for k in range(3)], 1)
    o = np.eye(3)[y]
    d = np.cumsum(p - o, 1)[:, :2]
    return (d ** 2).sum(1) / 2


def truth(test):
    return {json.loads(l)["metadata"]["fixture_id"]: ORDER.index(json.loads(l)["metadata"]["result"])
            for l in open(f"data/prompts_r7f2/{test}.jsonl")}


def contrasts(m):
    """m[(arm, test)] = mean RPS of that arm, seeds averaged. Round 19's three figures, in RPS units."""
    a19, a25 = m["after", "test_known19"] - m["known", "test_known19"], m["after", "test_known25"] - m["known", "test_known25"]
    return {"gap_2019_20": a19, "gap_2025_26": a25, "inflation": a19 - a25}


def block(tag, path_of):
    rng = np.random.default_rng(0)
    data = {}
    for arm in ("known", "after"):
        for t in ("test_known19", "test_known25"):
            tr = truth(t)
            for s in S5:
                ids, L = matrix(path_of(arm, s, t))
                data[arm, t, s] = (L, np.array([tr[i] for i in ids]))
    out = {}
    for name, which in (("implied", IMPLIED), ("stated", STATED)):
        base = {k: rps(L, y, which).mean() for k, (L, y) in data.items()}
        arm_mean = lambda v: {(a, t): np.mean([v[a, t, s] for s in S5]) for a in ("known", "after") for t in ("test_known19", "test_known25")}
        c0 = contrasts(arm_mean(base))
        file_shift, draws = [], {k: [] for k in c0}
        for _ in range(DRAWS):
            v = {}
            for k, (L, y) in data.items():
                pick = rng.integers(0, len(NOISE), len(L))
                sign = rng.choice((-1.0, 1.0), len(L))[:, None]
                v[k] = rps(L + sign * NOISE[pick], y, which).mean()
                file_shift.append(abs(v[k] - base[k]))
            for k, x in contrasts(arm_mean(v)).items():
                draws[k].append(x - c0[k])
        out[name] = {"file_mean_shift_mean": float(np.mean(file_shift)), "file_mean_shift_max": float(np.max(file_shift)),
                     "contrast": {k: {"estimate": float(c0[k]), "noise_sd": float(np.std(d)), "noise_max": float(np.max(np.abs(d)))} for k, d in draws.items()}}
    print(tag, json.dumps(out, indent=0))
    return out


a = json.load(open("results_gridfix/test/fine_space.json"))
b = json.load(open("results_gridfix/test2/space__test_known19.json"))
NOISE = np.array([[x[3] - y[3] for x, y in zip(p["lp"], q["lp"])] for p, q in zip(a, b)])
NOISE = NOISE - NOISE.mean(1, keepdims=True)  # a shared shift changes nothing after normalising
tr = truth("test_known19")
ids = [o["fixture_id"] for o in a]
y = np.array([tr[i] for i in ids])
L0, L1 = np.array([[c[3] for c in o["lp"]] for o in a]), np.array([[c[3] for c in o["lp"]] for o in b])
res = {"eight_matches": {}, "noise_cell_sd": float(NOISE.std())}
for name, which in (("implied", IMPLIED), ("stated", STATED)):
    d = np.abs(rps(L0, y, which) - rps(L1, y, which))
    res["eight_matches"][name] = {"mean_abs": float(d.mean()), "max_abs": float(d.max())}
print(json.dumps(res))
res["mi_corrected"] = block("mi", lambda arm, s, t: f"results_gridfix/grid/mi/grid_big_{arm}_real_s{s}__{t}.json")
res["g3i_saved"] = block("g3i", lambda arm, s, t: f"results_{'r13d' if s < 45 else 'r19'}/grid/g3i/grid_big_{arm}_real_s{s}__{t}.json")
json.dump(res, open("results_gridfix/noise_rps.json", "w"), indent=1)
