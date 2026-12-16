"""Round rv15, post hoc (notes/predictions_rv15_odds.md): every exact-score comparison across arms, with the card model behind each
side, per seed, for training and answers. Job logs only, no GPU; run on the cluster from analysis/ after rv15_cards_scan.py.

    python rv15_cards.py <work folder> <tree> <football-llm-scaling checkout> <out.json>

Intervals are club-aware (rv11_s.club_t), which reproduce the paper's pool contrasts. Arms resolve to files through the analyses' own
loaders, recording each file opened. Writes the table; prints the comparisons whose sides cross cards.
"""
import builtins, csv, json, re, sys, collections
from pathlib import Path
W, T, REPO = sys.argv[1:4]
sys.path.insert(0, T + "/analysis"); sys.path.insert(0, REPO + "/src")
import numpy as np
import r10_s, r13_s, r13d_s, r18_s, r22_s, rv11_s, rv14a_s
from parsing import parse_output
r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
from r13_s import arm, arm_seeds, nfl_runs, pair2_runs, grpo_runs, pool24
from r10_s import OLD, NEW, MODELS
from rerun_numbers import RR
S5 = OLD + NEW
T19, T25, T21 = "test_known19", "test_known25", "test_known21"
SHORT = {"RTX A5000": "A5000", "RTX A6000": "A6000", "RTX PRO 6000": "Pro6000", "RTX 5000 Ada": "Ada5000"}
ANS, TR = collections.defaultdict(set), collections.defaultdict(set)
for k, p, c, *_ in csv.reader(open(W + "/scratch_rv15_loadtest/cards_all.tsv"), delimiter="\t"):
    (ANS if k == "answers" else TR)[p].add(SHORT.get(c, c))
TBY = collections.defaultdict(list)
for p, c in TR.items():
    TBY[p.rsplit("/", 1)[-1]].append((p, c))
REC = []
_open = builtins.open
def rec(f, *a, **k):
    s = str(f)
    if s.endswith(".json") and ("results" in s) and "__" in s:
        REC.append(s)
    return _open(f, *a, **k)
builtins.open = rec
def clu(s):
    p = Path(s).relative_to(RR).parts
    if p[1] == "nfl":
        return "/".join(("results_r9x_nfl",) + p[3:])
    if p[1] == "results":
        return "/".join(("results_" + p[0],) + p[2:])
    return None
MAIN = {"l31i": "runs_r7f2/{c}_s{s}", "l70i": "runs_r8h3/{c}_s{s}"}
def train_card(c, cell, seed):
    parts = c.split("/"); rnd = parts[0].replace("results_", "runs_"); tag = parts[-2] if len(parts) > 2 else ""
    cand = [f"{rnd}/{tag}/{cell}_s{seed}", f"{rnd}/{cell}_s{seed}", f"{rnd}/{tag}_{cell}_s{seed}", f"runs_r9x/{tag}/{cell}_s{seed}", f"runs_r12s/post24/{tag}/{cell}_s{seed}", f"runs_r12s/{tag}/{cell}_s{seed}"]
    if "test21" in parts:  # these tests reuse the main design's adapters
        cand += [MAIN.get(tag, "runs_r8h1/" + tag + "/{c}_s{s}").format(c=cell, s=seed), f"runs_r10s/{tag}/{cell}_s{seed}", f"runs_r8h1/{tag}/{cell}_s{seed}", f"runs_r9g/{tag}/{cell}_s{seed}", f"runs_r9g/{cell}_s{seed}", f"runs/{tag}/{cell}_s{seed}", f"runs/{cell}_s{seed}"]
    for x in cand:
        if x in TR:
            return TR[x]
    UNRES[c] = cell, seed
    return {"?"}
UNRES = {}
def cards_of(files):
    a, t = {}, {}
    for s in files:
        c = clu(s); b = Path(s).name
        m = re.match(r"(.+)_s(\d+)__", b)
        if not m:
            continue
        cell, seed = m.group(1), int(m.group(2))
        a.setdefault(seed, set()).update(ANS.get(c, {"?"}))
        t.setdefault(seed, set()).update(train_card(c, cell, seed))
    return a, t
def load(fn):
    REC.clear()
    for f in (arm, ):
        f.cache_clear()
    r = fn()
    return r, list(REC)
def fmt(d):
    by = collections.defaultdict(list)
    for s, c in sorted(d.items()):
        by["+".join(sorted(c))].append(s)
    return "; ".join(f"{c} s{','.join(str(x)[-2:] for x in v)}" for c, v in by.items())
def diff(sides, key):
    ds = [s[key] for s in sides.values()]
    for i in range(len(ds)):
        for j in range(i + 1, len(ds)):
            for s in set(ds[i]) | set(ds[j]):
                x = ds[i].get(s) or set().union(*ds[i].values()); y = ds[j].get(s) or set().union(*ds[j].values())
                if x != y:
                    return True
    return False
OUT = []
def comp(fam, model, terms, ci=None, point=None):
    """terms: (coef, label, test, loader). club_t unless ci is given."""
    sides, T_ = {}, []
    for co, lab, t, fn in terms:
        rs, files = load(fn)
        assert rs is not None, (fam, model, lab, t)
        a, tr = cards_of(files)
        e = sides.setdefault(lab, {"answers": {}, "train": {}})
        for s, c in a.items(): e["answers"].setdefault(s, set()).update(c)
        for s, c in tr.items(): e["train"].setdefault(s, set()).update(c)
        T_.append((co, lab, t, rs))
    if ci is None:
        x = rv11_s.club_t(T_)
        point, ci = x["point"], x["ci95"]
    near = min(abs(ci[0]), abs(ci[1])); inc = ci[0] <= 0 <= ci[1]
    OUT.append({"family": fam, "model": model, "point": point, "ci95": ci, "near_end": near, "includes_zero": bool(inc),
                "cross_answers": diff(sides, "answers"), "cross_training": diff(sides, "train"),
                "sides": {k: {"answers": fmt(v["answers"]), "train": fmt(v["train"])} for k, v in sides.items()}})
A = lambda tag, cell, t, s=S5: (lambda: arm(tag, cell, t, s))
for tag in MODELS:
    u = ("post24_real", "post24_fake") if tag == "l70i" else ("unknown_real", "unknown_fake")
    comp("pool contrast", tag, [(1, "kr", T19, A(tag, "known_real", T19)), (-1, "kf", T19, A(tag, "known_fake", T19)), (-1, "ur", T19, A(tag, u[0], T19)), (1, "uf", T19, A(tag, u[1], T19))])
for tag in r18_s.SMALL:
    comp("name effect", tag, [(1, "kr", T19, A(tag, "known_real", T19)), (-1, "km", T19, A(tag, "knownmask_real", T19, OLD))])
    comp("names-hidden gap", tag, [(1, "kmr", T19, A(tag, "knownmask_real", T19, OLD)), (-1, "kmf", T19, A(tag, "knownmask_fake", T19, OLD))])
for tag in MODELS:
    comp("gap 2019-20", tag, [(1, "kr", T19, A(tag, "known_real", T19)), (-1, "kf", T19, A(tag, "known_fake", T19))])
    comp("gap 2025-26", tag, [(1, "kr", T25, A(tag, "known_real", T25)), (-1, "kf", T25, A(tag, "known_fake", T25))])
    p = pool24(tag)
    comp("gain vs 2024-25 pool", tag, [(1, "kr", T19, A(tag, "known_real", T19)), (-1, "pr", T19, A(tag, f"{p}_real", T19))])
    comp("2024-25 pool, 2025-26", tag, [(1, "kr", T25, A(tag, "known_real", T25)), (-1, "pr", T25, A(tag, f"{p}_real", T25))])
    (a, s) = arm_seeds(tag, "known_real", T21)
    comp("gap 2021-22", tag, [(1, "kr", T21, A(tag, "known_real", T21, s)), (-1, "kf", T21, A(tag, "known_fake", T21, s))])
    u = ("post24_real", "post24_fake") if tag == "l70i" else ("unknown_real", "unknown_fake")
    if tag != "l70i":
        comp("gain vs League Two", tag, [(1, "kr", T19, A(tag, "known_real", T19)), (-1, "ur", T19, A(tag, "unknown_real", T19))])
        comp("League Two gap", tag, [(1, "ur", T19, A(tag, "unknown_real", T19)), (-1, "uf", T19, A(tag, "unknown_fake", T19))])
    comp("fake part", tag, [(1, "kf", T19, A(tag, "known_fake", T19)), (-1, "uf", T19, A(tag, u[1], T19))])
for tag in ("q7i", "q14i", "q3"):
    for t, fam in ((T19, "gap 2019-20"), (T25, "gap 2025-26")):
        (a, s) = arm_seeds(tag, "known_real", t)
        comp(fam, tag, [(1, "kr", t, A(tag, "known_real", t, s)), (-1, "kf", t, A(tag, "known_fake", t, s))])
sd = tuple(json.load(_open(r18_s.HERE / "r22_s.json"))["seeds"])
for t, fam in ((T19, "gap 2019-20"), (T25, "gap 2025-26")):
    comp(fam, "o7i", [(1, "kr", t, lambda t=t: r22_s.runs("kr", t, sd)), (-1, "kf", t, lambda t=t: r22_s.runs("kf", t, sd))])
for tag in ("l31i", "l3i"):
    t = "test_21"
    comp("replication NFL", tag, [(co, x, t, (lambda c=c: nfl_runs(tag, c, t))) for co, x, c in ((1, "kr", "known_real"), (-1, "kf", "known_fake"), (-1, "ur", "unknown_real"), (1, "uf", "unknown_fake"))])
    comp("replication second pair", tag, [(co, x, T19, (lambda c=c: pair2_runs(tag, c, T19))) for co, x, c in ((1, "kr", "known_real"), (-1, "kf", "known_fake"), (-1, "ur", "unknown_real"), (1, "uf", "unknown_fake"))])
comp("replication GRPO", "l31i", [(co, x, T19, (lambda c=c: grpo_runs(c, T19))) for co, x, c in ((1, "kr", "known_real"), (-1, "kf", "known_fake"), (-1, "ur", "unknown_real"), (1, "uf", "unknown_fake"))])
comp("replication result-only GRPO", "l31i", [(1, "kr", T19, lambda: grpo_runs("known_result", T19)), (-1, "ur", T19, lambda: grpo_runs("unknown_result", T19))])
for tag in r13d_s.BIG:
    R13 = lambda c, t: (lambda: r13d_s.runs13(tag, c, t))
    comp("big gain, 3 seeds", tag, [(1, "k", T19, R13("big_known_real", T19)), (-1, "a", T19, R13("big_after_real", T19))])
    comp("big gap 2025-26, 3 seeds", tag, [(1, "k", T25, R13("big_known_real", T25)), (-1, "a", T25, R13("big_after_real", T25))])
    comp("big inflation, 3 seeds", tag, [(1, "k", T19, R13("big_known_real", T19)), (-1, "a", T19, R13("big_after_real", T19)), (-1, "k", T25, R13("big_known_real", T25)), (1, "a", T25, R13("big_after_real", T25))])
for tag in ("l31i", "l3i", "mi", "g2i", "g3i"):
    R13 = lambda c: (lambda: r13d_s.runs13(tag, c, T19, OLD))
    comp("wrong-season minus real", tag, [(1, "ws", T19, R13("dshuf_real")), (-1, "kr", T19, A(tag, "known_real", T19, OLD))])
    comp("wrong-season minus fake", tag, [(1, "ws", T19, R13("dshuf_real")), (-1, "kf", T19, A(tag, "known_fake", T19, OLD))])
    comp("relabel minus 2024-25", tag, [(1, "rl", T19, R13("relabel_real")), (-1, "pr", T19, A(tag, "post24_real", T19, OLD))])
for tag in ("l31i", "l70i"):
    comp("no reasoning, exact", tag, [(1, "new", T19, lambda: rv14a_s.new_runs(tag, T19, False, OLD)), (-1, "old", T19, A(tag, "known_real", T19, OLD))])
json.dump(OUT, _open(sys.argv[4], "w"), indent=1, default=str)
print("comparisons", len(OUT), "unresolved training", len(UNRES)); print(list(UNRES.items())[:12])
print("multi-card training", [(e["family"], e["model"]) for e in OUT if "+" in json.dumps({k: v["train"] for k, v in e["sides"].items()})])
print("multi-card answers", [(e["family"], e["model"]) for e in OUT if "+" in json.dumps({k: v["answers"] for k, v in e["sides"].items()})])
for e in OUT:
    if e["cross_answers"] or e["cross_training"] or "?" in json.dumps(e["sides"]):
        print(e["family"], "|", e["model"], "| %+.1f [%+.1f, %+.1f] near %.1f" % (e["point"], *e["ci95"], e["near_end"]), "| cross answers", e["cross_answers"], "training", e["cross_training"])
        for k, v in e["sides"].items():
            print("    ", k, "train:", v["train"], "| answers:", v["answers"])
