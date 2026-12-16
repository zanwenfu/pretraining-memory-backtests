"""Round rv44, the redesigned club probe (notes/predictions_rv44_reidentify.md): the registered analysis. CPU, laptop.

    nice -n 10 python3 -I -B analysis/rv44_s.py --repo ~/IdeaProject/clean-repos/football-llm-scaling --self-test
        known-answer checks and the stand-in scenarios of P-R (writes nothing; must pass before the stamp)
    ... --json analysis/rv44_s.json --c-dir rerun/restore_dec7/rv44_c --gates analysis/rv44_s_gates.json
        the registered analysis (after the batches; writes analysis/rv44_s.json and nothing else)

It imports round rv42's analysis (analysis/rv42_s.py, md5 1dfcfebe831c4d4387951765d9ddb738, unchanged) for its loaders, the per-match
probe table (c_model), the per-model measures and the at-risk share (part_c), and the club-aware interval (club_interval: r18_s.t_based
on one row, the dyadic club-robust variance, each season centred on its own mean, the larger of the dyadic and independent-match
variance, a t interval). Only the list of matches changes: rv44 scores the other 180 matches of each season (rv30's test_rest*_mask,
in that file's order; qid {19|25}{A|B}{i:03d}), so rv42_s.season_matches is replaced by the 180-match version below.

P-R (counted): Q19 = 100 x the mean over the 180 counted 2019-20 matches of the share of pooled counted base models (Llama-3.1-8B,
Llama-3-8B, Mistral-Nemo-12B; those in the pool) whose top-1 clubs for Team A and Team B are the match's two clubs, in either order
(review M2: a swapped pair still identifies the fixture, since the record says which side is at home). Readings, the first that
applies: not tested (fewer than two counted models in the pool); failed (Q19's 95% interval above 5); not tested (the probe does not
use the statistics: the pooled 2025-26 top-1 accuracy's 95% interval does not lie above 5%); held (one-sided 95% upper bound of Q19,
the upper end of the 90% interval, below 5); inconclusive. Reported beside it: the ordered rate, the swap share, each model's own
rate and bound, the pooled soft pair rate (mean P(true pair), both orders), Q25 and G.
    ... --make-gates LOGDIR --gates OUT.json   the gates file, written from the laptop copies of the job logs (review minor 6)
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import math
import random
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rv42_s as S  # noqa: E402

RV42S_MD5 = "1dfcfebe831c4d4387951765d9ddb738"
COUNTED = ("l31b", "l3b", "mn")
TAGS = ("l31b", "l3b", "mn", "q7b")
MARGIN = 5.0
KNOWN_180 = {"mn": 65, "l3b": 47, "l31b": 34}  # analysis/rv37_s.json per_match, S real >= 0.5, on the 180 (counted Dec 11)


class Refused(Exception):
    pass


def need(ok, msg):
    if not ok:
        raise Refused(msg)


def season_matches(E, season):
    """[(fixture id, home, away)] of the season's 180 counted matches, in the question files' order."""
    sy = "19" if season == "2019-20" else "25"
    out = []
    for line in open(S.P30 / f"test_rest{sy}_mask.jsonl"):
        m = json.loads(line)["metadata"]
        out.append((m["fixture_id"], m["home_team"], m["away_team"]))
    need(len(out) == 180, f"{season}: {len(out)} counted matches, not 180")
    return out


S.season_matches = season_matches


def p_true_score(tag):
    pm = json.load(open(HERE / "rv37_s.json"))["per_match"][tag]
    return {int(k): v["S"]["real"] for k, v in pm.items() if v["set"] in ("a19", "b19")}


def pooled(E, per_model, pool, season, f):
    m = [k for k, _, _ in season_matches(E, season)]
    key = "test_all19" if season == "2019-20" else "test_all25"
    return S.club_interval(E, {key: (1, {k: sum(f(per_model[t][season][k]) for t in pool) / len(pool) for k in m})})


def c_model(E, cands, scores, season):
    """rv42_s.c_model's per-match table plus the two top-1 clubs, the unordered pair hit (u), the swap (u but not both ordered
    sides right) and the soft unordered pair probability."""
    out = S.c_model(E, cands, scores, season)
    names = [c for c, _ in cands[season]]
    sy = "19" if season == "2019-20" else "25"
    for i, (fid, h, a) in enumerate(season_matches(E, season)):
        pa, _ = S.norm(scores[f"{sy}A{i:03d}"], cands[season])
        pb, _ = S.norm(scores[f"{sy}B{i:03d}"], cands[season])
        ta, tb = names[max(range(20), key=pa.__getitem__)], names[max(range(20), key=pb.__getitem__)]
        x = out[fid]
        x["top_a"], x["top_b"] = ta, tb
        x["u"] = {ta, tb} == {h, a}
        x["swap"] = x["u"] and not (x["a"] and x["b"])
        x["soft_u"] = pa[names.index(h)] * pb[names.index(a)] + pa[names.index(a)] * pb[names.index(h)]
    return out


def part_r(E, cands, per_model, pool):
    known = {t: S.known_flags(t) for t in COUNTED}
    ptrue = {t: p_true_score(t) for t in COUNTED}
    out = S.part_c(E, cands, per_model, list(pool), known, ptrue)  # per model: top-1, ordered pairs, gap, at-risk share; pooled R (reported)
    for k in ("R", "soft"):
        if k in out:
            out[k + "_reported"] = out.pop(k)
    out.pop("reading", None)
    out.pop("reason", None)
    U = lambda x: float(x["u"])
    for t, d in per_model.items():  # each model's own unordered rate and one-sided bound (review M3), and its swaps
        for s, key in (("2019-20", "test_all19"), ("2025-26", "test_all25")):
            v = d[s]
            out[t][s]["pair_unordered"] = S.club_interval(E, {key: (1, {k: U(x) for k, x in v.items()})})
            out[t][s]["swaps"] = sum(x["swap"] for x in v.values())
        out[t]["gap_pair_unordered"] = S.club_interval(E, {"test_all19": (1, {k: U(x) for k, x in d["2019-20"].items()}),
                                                           "test_all25": (-1, {k: U(x) for k, x in d["2025-26"].items()})})
    if len(pool) < 2:
        out["reading"], out["reason"] = "not tested", f"{len(pool)} counted model(s) in the pool"
        return out
    q19 = pooled(E, per_model, pool, "2019-20", U)
    q25 = pooled(E, per_model, pool, "2025-26", U)
    sens = out["sensitivity_top1_2025_26"]
    m19 = [k for k, _, _ in season_matches(E, "2019-20")]
    m25 = [k for k, _, _ in season_matches(E, "2025-26")]
    G = S.club_interval(E, {"test_all19": (1, {k: sum(U(per_model[t]["2019-20"][k]) for t in pool) / len(pool) for k in m19}),
                            "test_all25": (-1, {k: sum(U(per_model[t]["2025-26"][k]) for t in pool) / len(pool) for k in m25})})
    out.update({"Q19": q19, "Q25": q25, "G": G, "G_ordered": out.pop("pooled_gap_pair"),
                "Q19_ordered": pooled(E, per_model, pool, "2019-20", lambda x: float(x["a"] and x["b"])),
                "swap_share_19": 100 * sum(per_model[t]["2019-20"][k]["swap"] for t in pool for k in m19) / max(1, sum(per_model[t]["2019-20"][k]["u"] for t in pool for k in m19)),
                "soft_pair_19": pooled(E, per_model, pool, "2019-20", lambda x: x["soft_u"]),
                "soft_pair_25": pooled(E, per_model, pool, "2025-26", lambda x: x["soft_u"])})
    if q19["ci95"][0] > MARGIN:  # a constant answer finds at most 2 of the 180 pairs, in either order (1.1%)
        out["reading"] = "failed"
    elif not sens["ci95"][0] > 5.0:
        out["reading"], out["reason"] = "not tested", "the probe does not use the statistics (pooled 2025-26 top-1 not above 5%)"
    elif q19["ci90"][1] < MARGIN:
        out["reading"] = "held"
    else:
        out["reading"] = "inconclusive"
    mn = out.get("mn", {}).get("2019-20", {}).get("pair_unordered")
    out["mn_own_bound_below_5"] = bool(mn and mn["ci90"][1] < MARGIN)  # review M3: the held sentence's form depends on it
    return out


# ------------------------------------------------------------------------------------------------------------------- the checks
def fake(E, cands, season, pa, pb, seed, plant=None, swap=False, const=None):
    """Stand-in score rows. Default: Team A's top-1 right with probability pa and Team B's with pb, independently. plant: a set of
    fixture ids that get both sides right (shared hits) and every other question wrong, never forming a pair in either order; swap:
    the planted pairs are given in swapped order; const: (club for A, club for B) for every question."""
    rng = random.Random(seed)
    names = [c for c, _ in cands[season]]
    sy = "19" if season == "2019-20" else "25"
    sc = {}
    for i, (fid, h, a) in enumerate(season_matches(E, season)):
        for side, truth, other, p in (("A", h, a, pa), ("B", a, h, pb)):
            if const is not None:
                pick = names.index(const[0] if side == "A" else const[1])
            elif plant is not None:
                if fid in plant:
                    pick = names.index(other if swap else truth)
                else:
                    pick = rng.choice([j for j in range(20) if names[j] not in (truth, other)])
            else:
                pick = names.index(truth) if rng.random() < p else rng.choice([j for j in range(20) if names[j] != truth])
            club_p = [0.6 if j == pick else 0.4 / 19 for j in range(20)]
            sc[f"{sy}{side}{i:03d}"] = [math.log(club_p[ci] * 0.8 / len(vs)) for ci, (_, vs) in enumerate(cands[season]) for _ in vs]
    return sc


def first_k(E, k, how="clustered"):
    """k planted 2019-20 matches: "clustered", the first k involving Liverpool, Manchester City or Norwich (the famous ones; review
    M1); "spread", k matches evenly spread over the file."""
    m = season_matches(E, "2019-20")
    ids = [fid for fid, h, a in m if {h, a} & {"Liverpool", "Manchester City", "Norwich"}] if how == "clustered" else \
        [m[(i * len(m)) // k][0] for i in range(k)]
    need(len(ids) >= k, f"only {len(ids)} clustered matches")
    return set(ids[:k])


SCEN = {  # name: ({tag: spec}, pool, wanted reading); spec = dict(p19=, p25=, plant19=k, swap=, const19=, const25=)
    "anonymous (chance in both seasons)": ({t: {"p19": 0.05, "p25": 0.05} for t in COUNTED}, COUNTED, "not tested"),
    "constant answer (Burnley / Sheffield Utd; Manchester United / Chelsea)": (
        {t: {"const19": ("Burnley", "Sheffield Utd"), "const25": ("Manchester United", "Chelsea")} for t in COUNTED}, COUNTED, "not tested"),
    "low identifiability (top-1 15%, pairs about 2%)": ({t: {"p19": 0.15, "p25": 0.15} for t in COUNTED}, COUNTED, "held"),
    "shared and clustered, 3 hits (1.7%)": ({t: {"plant19": 3, "p25": 0.15} for t in COUNTED}, COUNTED, "held"),
    "shared and clustered, 8 hits (4.4%)": ({t: {"plant19": 8, "p25": 0.15} for t in COUNTED}, COUNTED, "inconclusive"),
    "shared and clustered, 25 hits (13.9%; the club-aware interval is wide)": ({t: {"plant19": 25, "p25": 0.15} for t in COUNTED}, COUNTED, "inconclusive"),
    "shared and spread, 18 hits (10%)": ({t: {"plant19": 18, "how": "spread", "p25": 0.15} for t in COUNTED}, COUNTED, "inconclusive"),
    "shared and spread, 25 hits (13.9%)": ({t: {"plant19": 25, "how": "spread", "p25": 0.15} for t in COUNTED}, COUNTED, "failed"),
    "shared and spread, 25 hits all swapped": ({t: {"plant19": 25, "how": "spread", "swap": True, "p25": 0.15} for t in COUNTED}, COUNTED, "failed"),
    "identifiable (2019-20 pairs about 25%)": ({t: {"p19": 0.5, "p25": 0.15} for t in COUNTED}, COUNTED, "failed"),
    "identifiable, 2025-26 at chance": ({t: {"p19": 0.5, "p25": 0.05} for t in COUNTED}, COUNTED, "failed"),
    "borderline (pairs about 5%)": ({t: {"p19": 0.22, "p25": 0.22} for t in COUNTED}, COUNTED, "inconclusive"),
    "one counted model left": ({t: {"p19": 0.15, "p25": 0.15} for t in COUNTED}, ("mn",), "not tested"),
}


def scen_scores(E, cands, sp, j):
    k = sp.get("plant19")
    s19 = fake(E, cands, "2019-20", sp.get("p19", 0), sp.get("p19", 0), 11 + j, plant=first_k(E, k, sp.get("how", "clustered")) if k else None,
               swap=sp.get("swap", False), const=sp.get("const19"))
    s25 = fake(E, cands, "2025-26", sp.get("p25", 0), sp.get("p25", 0), 31 + j, const=sp.get("const25"))
    return {"2019-20": c_model(E, cands, s19, "2019-20"), "2025-26": c_model(E, cands, s25, "2025-26")}


def scenarios(E, cands):
    ok, msgs, outs = True, [], {}
    for k, (spec, pool, want) in SCEN.items():
        per = {t: scen_scores(E, cands, spec[t], j) for j, t in enumerate(COUNTED)}
        r = part_r(E, cands, per, pool)
        outs[k] = (per, pool, want)
        good = r["reading"] == want
        ok &= good
        q = r.get("Q19", {"point": float("nan"), "ci95": [float("nan")] * 2, "ci90": [float("nan")] * 2})
        qo = r.get("Q19_ordered", {"point": float("nan")})
        msgs.append(f"P-R stand-in '{k}': Q19 {q['point']:.2f} [{q['ci95'][0]:.2f}, {q['ci95'][1]:.2f}] upper {q['ci90'][1]:.2f} (ordered "
                    f"{qo['point']:.2f}); 2025-26 top-1 {r.get('sensitivity_top1_2025_26', {}).get('point', float('nan')):.1f}: "
                    f"{r['reading']} (wanted {want}): {'ok' if good else 'WRONG'}")
    for a in outs:  # each scenario's reading, checked on another scenario's outputs, must fail where the readings differ
        for b in outs:
            if a != b and outs[a][2] != outs[b][2] and part_r(E, cands, outs[b][0], outs[b][1])["reading"] == outs[a][2]:
                ok = False
                msgs.append(f"cross-check failed: '{a}' reading on '{b}' outputs")
    return ok, msgs


def load_scores(c_dir, tag, word):
    """{qid: lp} from the laptop copy rerun/restore_dec7/rv44_c/<tag>/, every file checked against that folder's MD5SUMS_rv44."""
    d = Path(c_dir) / tag
    lst = {}
    for line in open(d / "MD5SUMS_rv44"):
        x = line.split()
        if len(x) == 2:
            lst[x[1].lstrip("*")] = x[0]
    out = {}
    for sy in ("19", "25"):
        for side in ("A", "B"):
            f = d / f"{tag}__score_c_{sy}_{side}_{word}.json"
            need(f.name in lst and hashlib.md5(f.read_bytes()).hexdigest() == lst[f.name], f"{f}: md5 differs from MD5SUMS_rv44")
            rows = json.load(open(f))
            need(len(rows) == 180, f"{f}: {len(rows)} rows")
            out.update({r["qid"]: r["lp"] for r in rows})
    return out


def check_gate(t, g):
    """Units and ranges of one gates entry (review minor 6): positive_control is a count of 40, pilot_mass four means in [0, 1]."""
    need(set(g) >= {"measured", "wording", "positive_control", "pilot_mass", "gates_ok"}, f"{t}: gates keys {sorted(g)}")
    need(g["wording"] in ("main", "fb"), f"{t}: wording {g['wording']!r}")
    pc = g["positive_control"]
    need(pc is None or (isinstance(pc, int) and 0 <= pc <= 40), f"{t}: positive_control must be a count of 40, not {pc!r}")
    need(isinstance(g["pilot_mass"], list) and len(g["pilot_mass"]) in (0, 4) and all(0 <= m <= 1 for m in g["pilot_mass"]),
         f"{t}: pilot_mass {g['pilot_mass']!r}")


def enters_pool(t, g):
    return t in COUNTED and g["measured"] and g["gates_ok"] and (g["positive_control"] or 0) >= 20 and \
        len(g["pilot_mass"]) == 4 and min(g["pilot_mass"]) >= 0.5


def make_gates(logdir):
    """The gates file from the laptop copies of the cluster's logs/rv44 (job logs and wording_rv44.txt), never written by hand."""
    import glob
    import re
    L = Path(logdir)
    wf = L / "wording_rv44.txt"
    fb = {x.split()[0] for x in wf.read_text().splitlines() if x.strip()} if wf.exists() else set()
    out = {}
    for t in TAGS:
        w = "fb" if t in fb else "main"
        txt = lambda pat: "".join(open(f).read() for f in sorted(glob.glob(str(L / pat))))
        main, rec, batch = txt(f"pr-rv44-cpilot-{t}-*.out"), txt(f"pr-rv44-cpilot{'fb' if w == 'fb' else ''}-{t}-*.out"), txt(f"pr-rv44-cbatch-{t}-*.out")
        m = re.search(rf"^POSITIVE CONTROL \({t}\): top-1 is the home club on (\d+) of 40", main, re.M)
        mass = [float(x) for x in re.findall(rf"^MASS {t}__score_p_\d\d_[AB]_{w}\.json: mean candidate mass ([0-9.]+) over 20", rec, re.M)]
        pilot_ok = re.search(rf"^RV44 DONE .* TASK pilot TAG {t} WORDING {w}: PASS$", rec, re.M) is not None
        wording_ok = f"WORDING PASS ({t}, wording {w})" in rec
        batch_ok = re.search(rf"^RV44 DONE .* TASK batch TAG {t} WORDING {w}: PASS$", batch, re.M) is not None
        out[t] = {"measured": pilot_ok and wording_ok and batch_ok, "wording": w, "positive_control": int(m.group(1)) if m else None,
                  "pilot_mass": mass[-4:] if len(mass) >= 4 else [], "gates_ok": pilot_ok and batch_ok}
        check_gate(t, out[t])
    return out


def registered(E, cands, gates, c_dir):
    res = {"c": {}, "label": "registered (P-R); every other number descriptive"}
    per, pool = {}, []
    for t in TAGS:
        g = gates.get(t, {"measured": False, "wording": "main", "positive_control": None, "pilot_mass": [], "gates_ok": False})
        check_gate(t, g)
        res["c"][t] = dict(g)
        if not g.get("measured"):
            continue
        sc = load_scores(c_dir, t, g["wording"])
        per[t] = {s: c_model(E, cands, sc, s) for s in ("2019-20", "2025-26")}
        if enters_pool(t, g):
            pool.append(t)
    r = part_r(E, cands, per, pool)
    for t in per:
        res["c"][t].update(r.get(t, {}))
    res["pooled"] = {k: v for k, v in r.items() if k not in per}
    res["tests"] = {"R": {"verdict": r["reading"], "reason": r.get("reason", "")}}
    return res


def self_test(E, cands):
    bad = []
    need(hashlib.md5((HERE / "rv42_s.py").read_bytes()).hexdigest() == RV42S_MD5, "analysis/rv42_s.py is not the registered one")
    for s in ("2019-20", "2025-26"):
        m = season_matches(E, s)
        cnt = {}
        for _, h, a in m:
            cnt[h] = cnt.get(h, 0) + 1
            cnt[a] = cnt.get(a, 0) + 1
        if len(cnt) != 20 or sum(cnt.values()) != 360 or len({k for k, _, _ in m}) != 180:
            bad.append(f"{s}: clubs {len(cnt)}, appearances {sum(cnt.values())}")
    m19 = {k for k, _, _ in season_matches(E, "2019-20")}
    for t, n in KNOWN_180.items():
        got = sum(v for k, v in S.known_flags(t).items() if k in m19)
        if got != n:
            bad.append(f"known {t}: {got} of the 180, not {n}")
    ok, msgs = scenarios(E, cands)
    print("\n".join(msgs))
    if not ok:
        bad.append("a P-R stand-in scenario gave the wrong reading")
    # the gates file: written from stand-in job logs; a fraction for the control, or a missing mass, is refused
    tmp = Path(tempfile.mkdtemp(prefix="rv44_standin_"))
    lg = tmp / "logs"
    lg.mkdir()
    (lg / "wording_rv44.txt").write_text("l3b fallback stand-in\n")
    for t in TAGS:
        w = "fb" if t == "l3b" else "main"
        mains = "".join(f"MASS {t}__score_p_{s}_main.json: mean candidate mass 0.700 over 20 questions\n" for s in ("19_A", "19_B", "25_A", "25_B"))
        (lg / f"pr-rv44-cpilot-{t}-1.out").write_text(mains + f"WORDING {'PASS' if w == 'main' else 'SWITCH'} ({t}, wording main)\n"
            f"POSITIVE CONTROL ({t}): top-1 is the home club on {38 if t != 'q7b' else 19} of 40 (x): POOL ENTRY x\n"
            f"RV44 DONE 2026-12-11 04:00:00 EST TASK pilot TAG {t} WORDING main: PASS\n")
        if w == "fb":
            (lg / f"pr-rv44-cpilotfb-{t}-2.out").write_text("".join(f"MASS {t}__score_p_{s}_fb.json: mean candidate mass 0.650 over 20 questions\n"
                for s in ("19_A", "19_B", "25_A", "25_B")) + f"WORDING PASS ({t}, wording fb)\nRV44 DONE 2026-12-11 04:10:00 EST TASK pilot TAG {t} WORDING fb: PASS\n")
        (lg / f"pr-rv44-cbatch-{t}-3.out").write_text(f"RV44 DONE 2026-12-11 04:30:00 EST TASK batch TAG {t} WORDING {w}: PASS\n")
    gates = make_gates(lg)
    if gates["l3b"] != {"measured": True, "wording": "fb", "positive_control": 38, "pilot_mass": [0.65] * 4, "gates_ok": True} \
            or gates["q7b"]["positive_control"] != 19 or gates["mn"]["wording"] != "main":
        bad.append(f"make_gates: {gates}")
    for badg in ({**gates["mn"], "positive_control": 0.95}, {**gates["mn"], "pilot_mass": [0.7, 1.4, 0.7, 0.7]}):
        try:
            check_gate("mn", badg)
            bad.append(f"a gates entry with wrong units was not refused: {badg}")
        except Refused:
            pass
    # the registered analysis end to end on stand-in files in a temporary folder, md5-checked
    for j, t in enumerate(TAGS):
        w = gates[t]["wording"]
        (tmp / t).mkdir()
        lines = []
        for s in ("2019-20", "2025-26"):
            sc = fake(E, cands, s, 0.15, 0.15, seed=100 + j + (0 if s == "2019-20" else 50))
            sy = s[2:4] if s == "2019-20" else "25"
            for side in ("A", "B"):
                rows = [{"qid": f"{sy}{side}{i:03d}", "fixture_id": fid, "k": 400, "lp": sc[f"{sy}{side}{i:03d}"]}
                        for i, (fid, _, _) in enumerate(season_matches(E, s))]
                f = tmp / t / f"{t}__score_c_{sy}_{side}_{w}.json"
                f.write_text(json.dumps(rows))
                lines.append(f"{hashlib.md5(f.read_bytes()).hexdigest()}  {f.name}\n")
        (tmp / t / "MD5SUMS_rv44").write_text("".join(lines))
    r = registered(E, cands, gates, tmp)
    need_keys = ("Q19", "Q19_ordered", "swap_share_19", "soft_pair_19", "Q25", "G", "sensitivity_top1_2025_26", "R_reported", "pool",
                 "reading", "mn_own_bound_below_5")
    if any(k not in r["pooled"] for k in need_keys) or r["tests"]["R"]["verdict"] not in ("held", "failed", "inconclusive", "not tested"):
        bad.append(f"registered(): keys {sorted(r['pooled'])}, verdict {r['tests']['R']}")
    if any(k not in r["c"][t] for t in COUNTED for k in ("at_risk", "gap_pair", "gap_pair_unordered")) or "pair_unordered" not in r["c"]["mn"]["2019-20"]:
        bad.append("registered(): per-model keys missing")
    if r["pooled"]["pool"] != ["l31b", "l3b", "mn"]:
        bad.append(f"registered(): pool {r['pooled']['pool']}")
    print(f"registered() on stand-ins: pool {r['pooled']['pool']}, Q19 {r['pooled']['Q19']['point']:.2f}, reading {r['tests']['R']['verdict']}")
    f0 = tmp / "mn" / "mn__score_c_19_A_main.json"
    f0.write_text(f0.read_text().replace("400", "401", 1))
    try:
        registered(E, cands, gates, tmp)
        bad.append("a stand-in file changed after its md5 was listed was not refused")
    except Refused:
        pass
    if bad:
        raise SystemExit(f"rv44_s SELF-TEST FAILS: {bad}")
    print(f"rv44_s SELF-TEST PASSES (rv42_s.py {RV42S_MD5}; this file {hashlib.md5(Path(__file__).read_bytes()).hexdigest()}): 180 + 180 "
          f"matches, 20 clubs each; known on the 180: {KNOWN_180}; every P-R scenario gives its written reading and fails on the "
          "others' outputs; the gates file is written from logs and wrong units are refused; registered() runs end to end and refuses "
          "a changed file")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--c-dir")
    ap.add_argument("--gates")
    ap.add_argument("--make-gates")
    a = ap.parse_args()
    if a.make_gates:
        need(a.gates, "--gates OUT is required")
        g = make_gates(a.make_gates)
        Path(a.gates).write_text(json.dumps(g, indent=1))
        print(f"wrote {a.gates}: {json.dumps(g)}")
        return
    E = S.setup(a.repo)
    cands = json.load(open(HERE.parent / "rerun" / "rv44" / "data" / "prompts_rv44" / "c" / "candidates.json"))
    if a.self_test:
        self_test(E, cands)
        return
    need(a.json and a.c_dir and a.gates, "--json, --c-dir and --gates are required")
    res = registered(E, cands, json.load(open(a.gates)), a.c_dir)
    with open(a.json, "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {a.json}: P-R {res['tests']['R']}")


if __name__ == "__main__":
    main()
