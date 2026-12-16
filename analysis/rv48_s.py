"""Round rv48, rv46 with a 2,000-match training pool: the registered analysis (notes/predictions_rv48_skill_2000.md). CPU only, from saved
outputs; on the laptop with nice -n 10, once. New file: it runs rv46's registered analysis (analysis/rv46_s.py, md5
9ee7fb72ea90028cb79623e1242beaf4, unchanged: every measure, interval, test and reading rule) with these changes, and only these:
  1. the models: one knowing model, Mistral-Nemo (mn), and one control, Qwen2.5-7B (q7i). rv46's code then reads S, H1-H4 and Q5 on
     Mistral-Nemo's own cells (its "pooled" cell is that model's cell; Holm over H1 and H2 as in rv46), H2 net of Qwen's names gain, and
     Qwen as the only placebo; the regime label is rv46's "skilled: mn only (its own cells are the counted ones)" when S passes;
  2. the files: results_rv48/<tag>/probs/SR_s<seed>__<test>_dc.json (rv46's test files and names), md5-checked against the Drive backup's
     list (--rv48-md5, prefix results_rv48/); rv38's runs (the no-line twin, 192 matches) for Q5 and the reported twin values;
  3. Q5 compares with rv38's Mistral-Nemo, which differs in the line AND in the pool (192 against 2,000 known matches): it says whether
     the skilled forecaster has less score memory, never why (registration). The training anchor is rv46's (passed Dec 14), so Q5 is
     read as "PASS";
  4. reported, never counted: the swap check (rerun/rv48/swap_rv48.py; draft 2: the signed slope) from the gate's rows (--gate-root);
  5. not carried over: rv46's no-line stage (not in rv48) and --not-counted (if the gate does not count Mistral-Nemo, the round stops).

    python analysis/rv48_s.py --results R48 --rv38 R38 --rv38-md5 L --prompts P46 --prompts32 P32 --prompts48 P48 --runs RUNS --drops DROPS
        --rv48-md5 L48 --gate-root GATE [--odds DIR] --out analysis/rv48_s.json [--expect JSON]
    python analysis/rv48_s.py --soft-check (the same arguments)       every path on the final tree with outcomes masked, nothing printed
    python analysis/rv48_s.py --self-test --rv38 R38 --rv38-md5 L --prompts P46 --prompts32 P32
        rv46's own self-test unchanged (separate process), then planted scenarios with one knowing model and one control (readings
        written here before they ran), the not-completed paths, and the swap check's self-test.
Every guard raises explicitly (never assert).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if hashlib.md5((HERE / "rv46_s.py").read_bytes()).hexdigest() != "9ee7fb72ea90028cb79623e1242beaf4":
    raise SystemExit("analysis/rv46_s.py is not rv46's registered analysis (md5 9ee7fb72...)")
sys.path.insert(0, str(HERE))
import rv46_s as A  # noqa: E402
RV48 = HERE.parent / "rerun" / "rv48"
if hashlib.md5((RV48 / "swap_rv48.py").read_bytes()).hexdigest() != "2c835aa0ae5dc8c8d9c06ed55693d572":
    raise SystemExit("rerun/rv48/swap_rv48.py is not the registered file (md5 2c835aa0...)")
sys.path.insert(0, str(RV48))
import swap_rv48 as SW  # noqa: E402

A.KNOWING, A.CONTROLS = ("mn",), ("q7i",)   # change 1
A.TAGS = A.KNOWING + A.CONTROLS
STATUS = "registered: notes/predictions_rv48_skill_2000.md, before any GPU job of rv48 (rv46's rules, one knowing model, one control)"
need, Refuse = A.need, A.Refuse


def load(a, masked=False):
    truth = A.Truth(Path(a.prompts), Path(a.prompts32))
    if masked:
        truth = A.masked_truth(truth)
    pres = A.present_runs(a.runs)
    R48 = Path(a.results)
    found = {(t, int(p.name.split("_s")[1][:2])) for t in A.TAGS for p in (R48 / t / "probs").glob("SR_s*__test_all19_dc.json")} if R48.exists() else set()
    need(found == {(t, s) for t, ss in pres.items() for s in ss}, f"the files present differ from the run list: {sorted(found)} vs {pres}")
    need(a.rv48_md5, "--rv48-md5 (the md5 list of the results backed up to Drive) is required")
    R = A.Runs.from_files("rv48", R48, lambda s, t: f"SR_s{s}__{t}_dc.json", truth, pres, A.md5_list(a.rv48_md5, "results_rv48/"))
    drops = A.read_drops(a.drops)
    for (k, t), ms in R.mass.items():
        if min(ms) < 0.5:
            need((k, "hidden" if t.endswith("_mask") else "shown") in drops, f"{k} {t}: candidate mass {min(ms):.3f} < 0.5 but not in the drop list")
    R38 = A.Runs.from_files("rv38", Path(a.rv38), lambda s, t: f"SR_s{s}__{t}.json", truth, {k: list(A.SEEDS) for k in A.TAGS}, A.md5_list(a.rv38_md5))
    return truth, R, R38, drops


def run(a) -> dict:
    truth, R, R38, drops = load(a)
    res = A.analyse(R, truth, R38, drops, "PASS", None, frozenset(), A.read_odds(Path(a.odds), truth) if a.odds else None)
    res["status"] = STATUS
    res["q5_note"] = "rv38's Mistral-Nemo differs in the line and in the pool (192 against 2,000 known matches): Q5 says whether, never why"
    if a.gate_root:
        sw = SW.read_gate(Path("."), a.gate_root, "mn", a.prompts, a.prompts48)  # the gate's own rows (results_rv48_pilot)
        res["reported"]["swap_check"] = sw
    return res


def soft_check(a) -> int:
    truth, R, R38, drops = load(a, masked=True)
    res = A.analyse(R, truth, R38, drops, "PASS")
    keys = sorted(res["tests"])
    need(set(keys) >= {"S", "H1", "H2", "H3", "H4", "Q5"}, f"tests missing: {keys}")
    print(f"SOFT CHECK PASSES (outcomes masked; no value printed): tests present {keys}; counted models {res['counted_models']}")
    return 0


def scenarios48(truth, R38):
    """rv46's scenarios restricted to Mistral-Nemo and Qwen2.5-7B, with rv48's readings written here before they ran (rv46's readings
    with the other two models' entries removed; one control, so the fired placebo lists hold Qwen alone; no split scenario)."""
    sc = A.scenarios(truth, R38)
    keep = lambda spec: {k: v for k, v in spec.items() if k in A.TAGS}
    lab1 = "skilled: mn only (its own cells are the counted ones)"
    exp = {"a_skilled_memory": {"S.mn": True, "regime": lab1, "H1": "held", "H2": "held", "H3": "held", "H4": "held", "Q5": "not reduced"},
           "b_skilled_no_memory": {"S.mn": True, "H1": "failed", "H2": "failed", "H3": "held, nothing shown to remove", "H4": "held", "Q5": "reduced"},
           "c_hidden_offset": {"H3": "inconclusive: the reference moved", "H3_not": "held"},
           "d_dc_season_error": {"H3": ["inconclusive", "inconclusive: the reference moved"], "H3_not": "held", "H3_fired_rps": ["q7i"]},
           "e_copier": {"S.mn": True, "H3": "held, nothing shown to remove", "H4": "held", "NG_zero": True},
           "f_no_skill": {"S.mn": False, "regime": "forecaster without shown skill"},
           "h_leftover": {"H3": "failed", "H3_not": "held"},
           "i_wide_noise": {"H1_not": "held", "H2_not": "held", "H3_not": "held"},
           "k_placebo_fires_cleared": {"H3": "held, nothing shown to remove", "H3_fired_rps": ["q7i"]},
           "m_h4_near_bar": {"S.mn": True, "H4": "inconclusive", "H4_S_crossing": True}}
    return {k: (keep(sc[k][0]), sc[k][1], exp[k]) for k in exp}


def self_test(a):
    bad = []
    base = ["--rv38", a.rv38, "--rv38-md5", a.rv38_md5, "--prompts", a.prompts, "--prompts32", a.prompts32]
    r = subprocess.run([sys.executable, "-I", "-B", str(HERE / "rv46_s.py"), "--self-test", *base], capture_output=True, text=True)
    if r.returncode != 0 or "rv46_s SELF-TEST PASSES" not in r.stdout:
        bad.append(f"rv46_s's own self-test: {r.stdout[-400:]} {r.stderr[-400:]}")
    else:
        print(f"rv46_s's own self-test passes unchanged (separate process; {r.stdout.count('> as written')} scenarios as written, known answers "
              f"{'reproduced to 1e-9' if 'reproduced to 1e-9' in r.stdout else 'NOT SEEN'})")
    truth = A.Truth(Path(a.prompts), Path(a.prompts32))
    R38 = A.Runs.from_files("rv38", Path(a.rv38), lambda s, t: f"SR_s{s}__{t}.json", truth, {k: list(A.SEEDS) for k in A.TAGS}, A.md5_list(a.rv38_md5))
    outs = {}
    for name, (spec, dcv, exp) in scenarios48(truth, R38).items():
        tr = A.dc_variant(truth, dcv) if dcv else truth
        Rp = A.planted(truth, spec, seed0=A.stable(name) % 1000)
        res = A.analyse(Rp, tr, R38, frozenset(), "PASS")
        outs[name] = (res, exp)
        b = A.check_expect(res, exp)
        bad += [f"scenario {name}: {x}" for x in b]
        st = {h: (res["tests"][h].get("answer") or res["tests"][h]["status"]) for h in ("H1", "H2", "H3", "H4", "Q5") if h in res["tests"]}
        print(f"rv48 scenario {name}: S {res['tests']['S']}, {st} -> {'as written' if not b else 'NOT AS WRITTEN ' + str(b)}")
    for x, y in (("a_skilled_memory", "b_skilled_no_memory"), ("h_leftover", "a_skilled_memory")):
        if not A.check_expect(outs[y][0], outs[x][1]):
            bad.append(f"broken on purpose: {x}'s expectations passed on {y}'s outputs")
    # the not-completed paths with one knowing model and one control
    Rb = A.planted(truth, {t: (lambda fid, md, tt, s, rng: A.noisy(A.dc_grid(truth, fid), rng, 0.1)) for t in A.TAGS})
    one = A.Runs("rv48")
    for (k, m, t), v in Rb.V.items():
        one.V[(k, m, t)] = v if k == "q7i" else v[:1]
    for (k, t), s in Rb.seeds.items():
        one.seeds[(k, t)] = s if k == "q7i" else s[:1]
    r1 = A.analyse(one, truth, R38, frozenset(), "PASS")
    if any(r1["tests"][h]["status"] != "not completed" for h in ("H1", "H2", "H3", "H4", "Q5")):
        bad.append("Mistral-Nemo with one seed does not make every test 'not completed'")
    r2 = A.analyse(Rb, truth, R38, frozenset({("q7i", "shown")}), "PASS")
    if any(r2["tests"][h]["status"] != "not completed" for h in ("H1", "H2", "H3")):
        bad.append("Qwen unreadable does not make H1-H3 'not completed'")
    r3 = A.analyse(Rb, truth, None, frozenset(), "PASS")
    if r3["tests"]["Q5"]["status"] != "not completed":
        bad.append("without rv38's runs Q5 is not 'not completed'")
    print("not-completed paths checked (one knowing model, one control)")
    try:
        SW.self_test()
    except SystemExit as e:
        bad.append(f"swap check self-test: {e}")
    if bad:
        raise SystemExit(f"rv48_s SELF-TEST FAILS ({len(bad)}): {bad[:12]}")
    print("rv48_s SELF-TEST PASSES")


def main() -> int:
    ap = argparse.ArgumentParser()
    for k in ("--results", "--rv38", "--rv38-md5", "--prompts", "--prompts32", "--prompts48", "--runs", "--drops", "--out", "--expect",
              "--rv48-md5", "--gate-root", "--odds"):
        ap.add_argument(k)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--soft-check", action="store_true")
    a = ap.parse_args()
    try:
        if a.self_test:
            self_test(a)
            return 0
        if a.soft_check:
            return soft_check(a)
        res = run(a)
    except Refuse as e:
        print(f"REFUSED: {e}")
        return 3
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"regime": res["regime"], "tests": res["tests"], "swap_check": res["reported"].get("swap_check")}, indent=1, default=str))
    if a.expect:
        b = A.check_expect(res, json.loads(a.expect))
        print("EXPECT", "MATCHES" if not b else f"DIFFERS: {b}")
        return 0 if not b else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
