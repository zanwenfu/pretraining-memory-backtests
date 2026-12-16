"""Round rv46, free dry run step 3 (notes/predictions_rv46_skill_forecaster.md, Free dry run): the real models on the CPU, through
form_probs_a1.py's own functions (imported, never copied), on rv46's prompts with the Dixon-Coles line. One model per process.
Built from rerun/rv38/cpu_real_rv38.py (md5 449b25c2f1b105b3a2082e4e3b846723): its part A (agreement of the three scoring paths) on
rv46's files, form SR only; its part B replaced by rv38's SR seed-42 adapter of the same model (no line in its training) on rv46's
prompts, which must hold at least half of the probability in its 108 rows (the line must not derail an SR forecaster), and on rv38's
own prompts, which must rank its 108 rows like rv38's stored GPU rows of the same adapter (Spearman >= 0.9; CPU float32 against the
card's TF32), so the template, the lead, MERGE_SYSTEM and the two-line cut go through a trained adapter before the stamp.

    BASE_MODEL=<local model dir or hub id> [MERGE_SYSTEM=1] [COMPUTE_DTYPE=bfloat16] python cpu_real_rv46.py --tag TAG --pd46 DIR
        --pd32 DIR --w W --out F.json
  A. Base model, float32, no adapter: on 2 prompts of each of the four rv46 test files and of the pilot file, every SR row's two
     log-probabilities agree one at a time against batched within 1e-4, and with a plain forward pass (3 rows) within 1e-4.
  B. runs_rv38/<tag>/SR_s42 on the CPU: 1 prompt of each rv46 test file, the 108 rows' mass >= 0.5 on average; 1 prompt of each of
     rv38's four tests, Spearman >= 0.9 against results_rv38/<tag>/probs/SR_s42__<test>.json's first row.
     Draft 3: Part B loads the adapter on the registered 4-bit NF4 base with float32 compute (form_probs_a1.load_for("SR"), the load
     that made rv38's stored rows), not on an unquantized float32 base. The Dec 14 cluster run (job 14230344) compared the unquantized
     float32 base with the NF4 base the adapter was trained on and scored on: Mistral-Nemo's Spearman was 0.865-0.932 while the 7-8B
     models gave 0.966-0.990; rv38 itself loosened its float32-against-NF4 tolerance five-fold (registration, step 3(a)). The bar 0.9
     stays; the comparison is now like for like. Reported beside it: the Spearman over the 36 score lines and the largest log-probability
     difference. --parts B reruns Part B alone (Part A passed in all four models on Dec 14).
Exit 0 only if every check passes.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import form_probs_a1 as FP  # noqa: E402
from rv38_forms import sr_dists  # noqa: E402

TESTS = ("test_all19", "test_all19_mask", "test_all25", "test_all25_mask")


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--pd46", type=Path, required=True)
    ap.add_argument("--pd32", type=Path, required=True)
    ap.add_argument("--w", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parts", default="A,B")
    a = ap.parse_args()
    parts = set(a.parts.split(","))
    from transformers import AutoTokenizer
    rp = FP._rp()
    tok = AutoTokenizer.from_pretrained(rp.MODEL_ID)
    rep, fails, t0 = {"tag": a.tag}, [], time.time()
    worst_ob, worst_full = 0.0, 0.0
    model = FP.load(rp.MODEL_ID, None, device="cpu", mode="float32") if "A" in parts else None
    for name in ([f"{t}_dc" for t in TESTS] + ["test_pilot_dc"]) if "A" in parts else []:
        for r in rows_of(a.pd46 / f"{name}.jsonl")[:2]:
            pids, seqs = FP.build(tok, r, "SR")
            one = FP.score_one(model, pids, seqs, "cpu")
            bat = FP.score_batched(model, pids, seqs, "cpu", FP.BATCH["SR"])
            worst_ob = max(worst_ob, maxdiff(one, bat))
            sel = [seqs[i] for i in FP.picks(len(seqs))]
            full = FP.full_lps(model, pids, sel, "cpu")
            worst_full = max(worst_full, maxdiff(full, [one[i] for i in FP.picks(len(seqs))]))
    if "A" in parts:
        rep["A"] = {"one_vs_batched": worst_ob, "full_vs_one": worst_full, "seconds": round(time.time() - t0)}
        if worst_ob > 1e-4 or worst_full > 1e-4:
            fails.append(f"A: paths disagree (one vs batched {worst_ob:.2e}, full vs one {worst_full:.2e}; limit 1e-4)")
        del model
    if "B" not in parts:
        rep["seconds"], rep["failures"] = round(time.time() - t0), fails
        a.out.write_text(json.dumps(rep, indent=1))
        print("CPU REAL", a.tag, "PASSES" if not fails else f"FAILS: {fails}")
        return 0 if not fails else 1
    adapter = a.w / "runs_rv38" / a.tag / "SR_s42"
    model = FP.load_for("SR", rp.MODEL_ID, str(adapter), device="cpu", mode="nf4")  # the registered SR load: nf4, float32 compute
    rep["B_load"] = "nf4 with float32 compute (form_probs_a1.load_for('SR'), on the CPU)"
    masses = []
    for t in TESTS:
        r = rows_of(a.pd46 / f"{t}_dc.jsonl")[0]
        lp, _, _ = FP.score_rows(model, tok, r, "SR", "cpu")
        d = sr_dists(lp)
        masses.append(d["mass36"] * d["result_mass"])
    rep["B_mass_rv46_prompts"] = masses
    if sum(masses) / len(masses) < 0.5:
        fails.append(f"B: rv38's adapter holds {sum(masses) / len(masses):.3f} of the probability on rv46's prompts (under 0.5)")
    sp, sp36, md = [], [], []
    for t in TESTS:
        r = rows_of(a.pd32 / f"{t}.jsonl")[0]
        lp, _, _ = FP.score_rows(model, tok, r, "SR", "cpu")
        stored = json.load(open(a.w / "results_rv38" / a.tag / "probs" / f"SR_s42__{t}.json"))[0]
        if stored["fixture_id"] != r["metadata"]["fixture_id"]:
            fails.append(f"B: rv38's stored first row of {t} is another match")
            continue
        sp.append(spearman([x[3] + x[4] for x in lp], [x[3] + x[4] for x in stored["lp"]]))
        sp36.append(spearman([x[3] for x in lp[:36]], [x[3] for x in stored["lp"][:36]]))
        md.append(max(abs((x[3] + x[4]) - (y[3] + y[4])) for x, y in zip(lp, stored["lp"])))
    rep["B_spearman_vs_rv38_gpu_rows"] = sp
    rep["B_spearman_36_score_lines_reported"] = sp36
    rep["B_max_abs_logprob_diff_reported"] = md
    if not sp or min(sp) < 0.9:
        fails.append(f"B: Spearman against rv38's stored rows {sp} (needs >= 0.9)")
    rep["seconds"], rep["failures"] = round(time.time() - t0), fails
    a.out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep)[:2000])
    print("CPU REAL", a.tag, "PASSES" if not fails else f"FAILS: {fails}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
