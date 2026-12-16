"""Round rv38, free dry run step 3 (notes/predictions_rv38_answerform.md): the real models on the CPU, through form_probs.py's own
building and scoring functions (imported, never copied), with the device as a parameter. One model per process.

    BASE_MODEL=<local model dir or hub id> [MERGE_SYSTEM=1] [COMPUTE_DTYPE=bfloat16] python cpu_real_rv38.py --tag TAG --pd32 DIR
        --w W --out F.json [--nf4-seconds S] [--prompts-per-test 2]

  A. Agreement (float32, the base model, no adapter): on 2 prompts of each of the four test files, every candidate of every form, the
     one-at-a-time and the batched log-probabilities of every line agree within 1e-4; on 2 prompts, 3 candidates per form (first,
     middle, last: form_probs.picks), both agree with a plain forward pass of the whole sequence within 1e-4.
  B. Trained adapters.
     (a) l3i and q7i: rv32's seed-42 form-L adapter (runs_rv32/<tag>/known_real_s42) on 3 prompts per test: the 3 candidates hold at
         least half of the probability on average, and the normalised probabilities differ from rv32's saved ones
         (results_rv32/<tag>/probs/known_real_s42__<test>.json) by a mean absolute difference of at most 0.03 with the same likeliest
         label on at least 90% of prompts, in the registered NF4 load on the CPU; if NF4 cannot load or score within --nf4-seconds,
         float32 with a mean absolute difference of at most 0.15 (and the output says which). On the same load, result_probs.py
         itself (its main(), unchanged, with torch's .cuda() kept on the CPU) scores the same 3 prompts per test, and its values
         must equal form_probs.py's form-L values within 1e-5 (the two sum the same float32 terms in float32 and in float64).
     (b) every model: its main-design reproduction adapter (the pilot's anchor) in "main-design line" mode (MD: the 108 rows
         "Prediction: r\\nScore: h-a\\n", cut before "Reasoning"), batched, on 1 prompt per test: the 108 rows hold at least half of the
         probability on average; for q7i, Spearman >= 0.9 against rv17's stored grid of the same adapter and prompt.
Exit 0 only if every check passes.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import form_probs as FP  # noqa: E402
from rv38_forms import FORMS, RESULTS, dist_result  # noqa: E402

TESTS = ("test_all19", "test_all19_mask", "test_all25", "test_all25_mask")
ANCHOR = {"l3i": "runs_r10s/l3i/known_real_s45", "q7i": "runs_r8h1/q7i/known_real_s42", "mn": "runs_rv22/mn/known_real_s42",
          "o7i": "runs_r22/o7i/known_real_s42"}
RV17 = {"test_all19": "test_known19", "test_all19_mask": "test_known19_mask", "test_all25": "test_known25",
        "test_all25_mask": "test_known25_mask"}


def rows_of(p):
    return [json.loads(line) for line in open(p, encoding="utf-8")]


def maxdiff(a, b):
    return max(abs(x - y) for u, v in zip(a, b) for x, y in zip(u, v))


def spearman(x, y):
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for k, i in enumerate(o):
            r[i] = k
        return r
    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return num / math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))


def rp_compare(tok, tests, adapter, out_dir):
    """result_probs.py itself (main(), unchanged) on 3 prompts per test, NF4 on the CPU (torch's .cuda() kept on the CPU), against
    form_probs.py's form-L values from a fresh NF4 load of the same adapter: the largest absolute difference in log-probability."""
    import torch
    rp = FP._rp()
    out_dir.mkdir(parents=True, exist_ok=True)
    old_cuda, old_argv = torch.Tensor.cuda, sys.argv
    torch.Tensor.cuda = lambda self, *a, **k: self
    try:
        sys.argv = ["result_probs.py", "--adapter", str(adapter), "--out-dir", str(out_dir), "--name", "rp", "--limit", "3",
                    "--prompts"] + [str(tests["__dir__"] / f"{t}.jsonl") for t in TESTS]
        rp.main()
    except Exception as e:  # recorded; the pilot's check task makes the same comparison on the card
        return {"error": f"{type(e).__name__}: {e}"[:400]}
    finally:
        torch.Tensor.cuda, sys.argv = old_cuda, old_argv
    m = FP.load(os.environ["BASE_MODEL"], str(adapter), "cpu", "nf4")
    worst, n = 0.0, 0
    for t in TESTS:
        saved = {x["fixture_id"]: x["lp"] for x in json.load(open(out_dir / f"rp__{t}.json"))}
        for r in tests[t][:3]:
            lp, _, _ = FP.score_rows(m, tok, r, "L", "cpu", "one")
            ref = saved[r["metadata"]["fixture_id"]]
            if [x[0] for x in ref] != [x[0] for x in lp]:
                return {"error": f"row order differs in {t}"}
            worst = max(worst, max(abs(float(x[1]) - float(y[1])) for x, y in zip(lp, ref)))
            n += 1
    del m
    return {"prompts": n, "max_abs_diff": worst}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=list(ANCHOR))
    ap.add_argument("--pd32", type=Path, required=True)
    ap.add_argument("--w", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--nf4-seconds", type=float, default=3600)
    ap.add_argument("--prompts-per-test", type=int, default=2)
    ap.add_argument("--skip-agreement", action="store_true")
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    mid = os.environ["BASE_MODEL"]
    tok = AutoTokenizer.from_pretrained(mid)
    rep, fails, t00 = {"tag": a.tag, "model": mid}, [], time.time()
    tests = {t: rows_of(a.pd32 / f"{t}.jsonl") for t in TESTS}
    tests["__dir__"] = a.pd32
    # A. agreement, float32, base model
    if not a.skip_agreement:
        m = FP.load(mid, None, "cpu", "float32")
        agree = {}
        for form in FORMS:
            worst_ob, worst_full, n = 0.0, 0.0, 0
            for ti, t in enumerate(TESTS):
                for r in tests[t][: a.prompts_per_test]:
                    pids, seqs = FP.build(tok, r, form)
                    one = FP.score_one(m, pids, seqs, "cpu")
                    bat = FP.score_batched(m, pids, seqs, "cpu", FP.BATCH.get(form, 3))
                    worst_ob = max(worst_ob, maxdiff(one, bat))
                    n += 1
                    if ti in (0, 3) and r is tests[t][0]:  # 2 prompts: the first of test_all19 and of test_all25_mask
                        pick = FP.picks(len(seqs))
                        full = FP.full_lps(m, pids, [seqs[i] for i in pick], "cpu")
                        worst_full = max(worst_full, maxdiff([one[i] for i in pick], full), maxdiff([bat[i] for i in pick], full))
            agree[form] = {"prompts": n, "max_one_vs_batched": worst_ob, "max_vs_full_pass": worst_full}
            print(f"A {a.tag} {form}: one vs batched {worst_ob:.2e}, vs full pass {worst_full:.2e} ({time.time() - t00:.0f}s)", flush=True)
            if worst_ob > 1e-4 or worst_full > 1e-4:
                fails.append(f"A {form}: one/batched/full differ by {max(worst_ob, worst_full):.2e} > 1e-4")
        rep["agreement_float32"] = agree
        del m
    # B(a). rv32's adapters, form L, against rv32's saved probabilities
    if a.tag in ("l3i", "q7i"):
        ad = a.w / f"runs_rv32/{a.tag}/known_real_s42"
        saved = {t: {x["fixture_id"]: x for x in json.load(open(a.w / f"results_rv32/{a.tag}/probs/known_real_s42__{t}.json"))} for t in TESTS}
        res = None
        for mode in ("nf4", "float32"):
            t0 = time.time()
            try:
                m = FP.load(mid, str(ad), "cpu", mode)
                diffs, same, mass, k = [], 0, [], 0
                for t in TESTS:
                    for r in tests[t][:3]:
                        lp, _, _ = FP.score_rows(m, tok, r, "L", "cpu", "one")
                        p, ms = dist_result(lp)
                        q, _ = dist_result(saved[t][r["metadata"]["fixture_id"]]["lp"])
                        diffs.append(sum(abs(x - y) for x, y in zip(p, q)) / 3)
                        same += max(range(3), key=lambda i: p[i]) == max(range(3), key=lambda i: q[i])
                        mass.append(ms)
                        k += 1
                        if time.time() - t0 > a.nf4_seconds and mode == "nf4":
                            raise TimeoutError(f"NF4 on the CPU past {a.nf4_seconds:.0f} s")
                res = {"load": mode, "prompts": k, "mean_abs_diff": sum(diffs) / k, "same_likeliest": same / k,
                       "mean_mass": sum(mass) / k, "seconds": time.time() - t0}
                del m
                if mode == "nf4":
                    res["result_probs_vs_form_L"] = rp_compare(tok, tests, ad, a.out.parent / f"rp_{a.tag}")
                break
            except Exception as e:  # NF4 on the CPU may be unsupported or too slow: recorded, then float32
                rep.setdefault("nf4_failed", f"{type(e).__name__}: {e}"[:400])
                print(f"B(a) {a.tag}: {mode} failed: {e}", flush=True)
                continue
        rep["rv32_adapter_form_L"] = res
        tol = 0.03 if res and res["load"] == "nf4" else 0.15
        if not res or res["mean_abs_diff"] > tol or res["same_likeliest"] < 0.9 or res["mean_mass"] < 0.5:
            fails.append(f"B(a) rv32 adapter: {res} (tolerance {tol})")
        rc = (res or {}).get("result_probs_vs_form_L")
        if rc is not None and (rc.get("error") or rc["max_abs_diff"] > 1e-5):
            fails.append(f"B(a) result_probs.py against form_probs.py form L: {rc}")
        print(f"B(a) {a.tag}: {res}", flush=True)
    # B(b). the main-design anchor in main-design line mode
    m = FP.load(mid, str(a.w / ANCHOR[a.tag]), "cpu", "float32")
    md, rhos = [], []
    for t in TESTS:
        r = tests[t][0]
        lp, pids, seqs = FP.score_rows(m, tok, r, "MD", "cpu", "batched")
        mass = sum(math.exp(x[3] + x[4]) for x in lp)
        md.append({"test": t, "fixture_id": r["metadata"]["fixture_id"], "mass108": mass})
        if a.tag == "q7i":
            g = {x["fixture_id"]: x for x in json.load(open(a.w / f"results_rv17/grid/q7i/grid_known_real_s42__{RV17[t]}.json"))}
            fid = r["metadata"]["fixture_id"]
            if fid in g:
                ref = {(x[0], x[1], x[2]): x[3] for x in g[fid]["lp"]}
                mine = [x[3] + x[4] for x in lp]
                theirs = [ref[(x[0], x[1], x[2])] for x in lp]
                rhos.append(spearman(mine, theirs))
        print(f"B(b) {a.tag} {t}: MD mass {mass:.3f} ({time.time() - t00:.0f}s)", flush=True)
    rep["anchor_main_design_lines"] = {"adapter": ANCHOR[a.tag], "per_test": md, "mean_mass": sum(x["mass108"] for x in md) / len(md),
                                       "spearman_vs_rv17": rhos}
    if rep["anchor_main_design_lines"]["mean_mass"] < 0.5:
        fails.append(f"B(b) anchor MD mass {rep['anchor_main_design_lines']['mean_mass']:.3f} < 0.5")
    if a.tag == "q7i" and (not rhos or min(rhos) < 0.9):
        fails.append(f"B(b) Spearman against rv17's grid {rhos}")
    rep["failures"], rep["seconds"] = fails, time.time() - t00
    a.out.write_text(json.dumps(rep, indent=1, default=str))
    print("CPU_REAL", a.tag, "PASSES" if not fails else f"FAILS: {fails}", flush=True)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
