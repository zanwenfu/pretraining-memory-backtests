"""Round rv38's free dry run stand-ins (notes/predictions_rv38_answerform.md, dry run steps 4 and 5). No model, no GPU, no torch.
VERSION a1 (Dec 8, 2026; notes/run_rv38_scoring_fix.md): stub_rv38.py (md5 72d9b73e5bec502a84ca61bbc9b7f20d) that also stands in for
code/rv38/form_probs_a1.py exactly as for form_probs.py (the call is logged under its own name); nothing else changed.
VERSION a2 (Dec 8, 2026; notes/amendment_rv38_scoring_dec8.md): stub_rv38_a1.py (md5 d4a5edc1d73cc855a25ffe97ac19f44b) whose
form_probs_a1.py stand-in prints the real scorer's "SCORING ARITHMETIC ..." line (float32 with TF32 products for T and SR on the nf4
load, as registered otherwise; form_probs.py's stand-in prints none, as the real one), with STUB_BREAK=arith printing "as registered"
for T and SR (a wrong scorer); and a stand-in for code/rv38/larith_rv38_a2.py (form L scored in float32: the saved 16-bit rows moved by
a small made-up amount; STUB_BREAK=larith16 makes the 16-bit re-check differ, so the 16-bit rows are written again).

Step 4, the job with stand-in models (rv38_job.sbatch with STUB=<scenario>; its py() runs this file with the real script's path first):
    stub_rv38.py code/train_adapter.py --train T --eval E --out RUN --seed S
    stub_rv38.py code/rv17/eval_one_start.py|code/eval_adapter.py --mode qlora --adapter RUN --prompts P --out O [--limit N]
    stub_rv38.py code/rv38/form_probs.py --form F --prompts P... --out-dir D --name N --adapter RUN [--limit N] [--path ...]
    stub_rv38.py code/result_probs.py --adapter RUN --out-dir D --name N [--limit N] --prompts P...
  Each call is logged (argv, the settings in its environment, the card) as one JSON line in $STUB_LOG and writes outputs in the real
  formats, skipping existing outputs as the real programs do. Values are made up but consistent (the answer is the likeliest
  candidate), so the pilot reader's gates pass on clean stand-ins. STUB_BREAK plants one fault: train_nan (a non-finite loss), malformed
  (a first line that parses in no form), short (an answer file one row short), order (two answers swapped), nan (a non-finite
  log-probability), prefix (the scorer reports a prefix mismatch), missing (a candidate row dropped), reproduce (a reproduced answer
  changed), rp_drift (result_probs.py's values moved by 0.01), rp_env (moved by 5e-4: inside the registered 1e-3, read as an
  environment change), anchor (the retrained anchor's losses moved by 0.05), rmass (form SR's result lines hold 0.3 of the probability
  after every score line, on every prompt). Reproduction and the check tasks copy the restored references (STUB_W), so they pass unless
  broken on purpose. The answer and scoring stand-ins print the real programs' timing lines ("wrote ...: N answers in Ns", "wrote ...:
  N prompts in Ns") with made-up seconds, so the reprice reader can be run on stand-in logs.

Step 5, the registered analysis on stand-in outputs:
    stub_rv38.py scenarios --prompts DIR --out DIR [--only a,b,...]
  writes one results tree per scenario (DIR/<scenario>/results, rv32-style reused label runs in DIR/<scenario>/rv32, the run list
  and the drop list) and DIR/expect.json, the expected readings of every scenario (SCENARIOS below, written before the dry run runs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rv38_forms import GRID, RESULTS, TOTALS, candidates, clubs, res_of, w_line  # noqa: E402

TESTS = ("test_all19", "test_all19_mask", "test_all25", "test_all25_mask")
ENV_KEYS = ("BASE_MODEL", "MERGE_SYSTEM", "COMPUTE_DTYPE", "MAX_NEW", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_CACHE",
            "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "STUB_TAG", "STUB_FORM", "STUB_SEED", "CUDA_VISIBLE_DEVICES")


def rng(*parts):
    return random.Random(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest())


def rows(p, limit=None):
    return [json.loads(line) for line in open(p, encoding="utf-8")][:limit]


def log_call(prog, argv, outs):
    if os.environ.get("STUB_LOG"):
        with open(os.environ["STUB_LOG"], "a") as f:
            f.write(json.dumps({"prog": prog, "argv": argv, "env": {k: os.environ.get(k) for k in ENV_KEYS}, "outputs": outs}) + "\n")


BREAK = {"left": os.environ.get("STUB_BREAK", "")}


def take(name):
    if BREAK["left"] == name:
        BREAK["left"] = ""
        return True
    return False


# ---- consistent made-up values for the job stand-in -------------------------------------------------------------------------------
def base_result(r):
    md = r["metadata"]
    e = 1 / (1 + 10 ** (-(md.get("elo_h", 1500) + 60 - md.get("elo_a", 1500)) / 400))
    return (0.75 * e, 0.25, 0.75 * (1 - e))


def pois(k, lam):
    return math.exp(-lam) * lam ** k / math.factorial(k)


def base_grid(r):
    pH, pD, pA = base_result(r)
    w = {s: pois(s[0], 1.5) * pois(s[1], 1.1) for s in GRID}
    out = {}
    for res, p in zip(RESULTS, (pH, pD, pA)):
        z = sum(v for s, v in w.items() if res_of(*s) == res)
        for s, v in w.items():
            if res_of(*s) == res:
                out[s] = p * v / z
    return out


def job_rows(form, r, key):
    """Made-up rows of one prompt in rv38_forms' layout; the same values for one (model, form, seed) key whatever the path."""
    g = rng(key, r["metadata"]["fixture_id"])
    if form in ("L", "W"):
        p = [max(1e-6, x * math.exp(g.gauss(0, 0.2))) for x in base_result(r)]
        z = sum(p)
        return [[v, math.log(0.9 * x / z)] for (v, _), x in zip(candidates(form, r), p)]
    if form == "T":
        gr = base_grid(r)
        p = [max(1e-6, sum(v for s, v in gr.items() if s[0] + s[1] == k)) for k in TOTALS]
        z = sum(p)
        return [[k, math.log(0.9 * x / z)] for k, x in zip(TOTALS, p)]
    gr = base_grid(r)
    out = []
    for res in RESULTS:
        for h, a in GRID:
            pr = 0.96 if res_of(h, a) == res else 0.02
            out.append([h, a, res, math.log(0.9 * gr[(h, a)]), math.log(0.95 * pr)])
    if form == "MD":
        out = [[x[2], x[0], x[1], x[4], x[3]] for x in out]
    return out


def answer_of(form, r, key):
    lp = job_rows(form, r, key)
    if form in ("L", "W", "T"):
        v = max(lp, key=lambda x: x[1])[0]
        if form == "W":
            return w_line(v, *clubs(r)) + "\nReasoning: stand-in"
        return f"Prediction: {v}\nReasoning: stand-in"
    best = max(lp, key=lambda x: x[3] + x[4])
    return f"Score: {best[0]}-{best[1]}\nPrediction: {best[2]}\nReasoning: stand-in"


def key_of(adapter):
    return "|".join([os.environ.get("STUB_TAG", ""), os.environ.get("STUB_FORM", ""), os.environ.get("STUB_SEED", ""), str(adapter)])


def stub_train(argv):
    ap = argparse.ArgumentParser()
    for k in ("--train", "--eval", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=float, default=3)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if (out / "adapter_model.safetensors").exists():
        print("adapter exists; skipping")
        log_call("train_adapter", argv, [])
        return 0
    out.mkdir(parents=True, exist_ok=True)
    g = rng("train", a.train, a.seed, os.environ.get("STUB_TAG"))
    (out / "adapter_model.safetensors").write_bytes(bytes(g.randrange(256) for _ in range(4096)))
    (out / "adapter_config.json").write_text(json.dumps({"stub": True, "r": 16}))
    ref = Path(os.environ.get("STUB_W", ".")) / "runs_rv32/l3i/known_real_s42/trainer_log.json"
    if "anchor_L_s42" in str(out) and ref.exists():  # the training anchor: rv32's log, so the comparison passes unless broken
        hist = json.load(open(ref))
        if take("anchor"):
            for x in hist:
                if "loss" in x:
                    x["loss"] += 0.05
    else:
        hist = [{"loss": 2.0 - 0.15 * i, "step": 5 * (i + 1), "epoch": 0.25 * (i + 1)} for i in range(12)]
        hist += [{"eval_loss": 0.6 - 0.05 * e, "epoch": float(e + 1)} for e in range(3)]
        if take("train_nan"):
            hist[-4]["loss"] = float("nan")
    (out / "trainer_log.json").write_text(json.dumps(hist, indent=2))
    print("saved", out)
    log_call("train_adapter", argv, [str(out)])
    return 0


def stub_eval(prog, argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="qlora")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    pr = rows(a.prompts, a.limit)
    W = Path(os.environ.get("STUB_W", "."))
    form = os.environ.get("STUB_FORM", "L")
    ad = str(a.adapter)
    if "runs_rv38" not in ad:  # the pilot's reproduction: the reference answers, so 8 of 8 pass unless broken
        ref = {"runs_r10s/l3i/known_real_s45": "results_rv30/l3i/known_real_s45__test_rest19.json",
               "runs_r8h1/q7i/known_real_s42": "results_rv30/q7i/known_real_s42__test_rest19.json",
               "runs_r22/o7i/known_real_s42": "results_rv30/o7i/known_real_s42__test_rest19.json",
               "runs_rv22/mn/known_real_s42": "results_rv22/mn/one_start/known_real_s42__test_known19.json"}[ad]
        old = {x["fixture_id"]: x["raw_output"] for x in json.load(open(W / ref))}
        out = [{"sample_idx": i, "fixture_id": r["metadata"]["fixture_id"], "raw_output": old[r["metadata"]["fixture_id"]]} for i, r in enumerate(pr)]
        if take("reproduce"):
            out[0]["raw_output"] += " "
    else:
        out = [{"sample_idx": i, "fixture_id": r["metadata"]["fixture_id"], "raw_output": answer_of(form, r, key_of(ad))}
               for i, r in enumerate(pr)]
        if take("malformed"):
            out[0]["raw_output"] = "Prediction: maybe\nReasoning: stand-in"
        if take("short"):
            out = out[:-1]
        if take("order") and len(out) > 1:
            out[0], out[1] = out[1], out[0]
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}: {len(out)} answers in {3 * len(out)}s")  # made-up seconds, the real programs' line
    log_call(prog, argv, [a.out])
    return 0


def stub_scorer(prog, argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--form", default="L")
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--path", default="auto")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--load", default="nf4")
    a = ap.parse_args(argv)
    W = Path(os.environ.get("STUB_W", "."))
    outs = []
    if prog == "form_probs_a1":  # version a2: the real scorer's arithmetic line, before any scoring
        f32 = a.form in ("T", "SR") and a.load == "nf4" and not take("arith")
        print(f"SCORING ARITHMETIC {'float32 with TF32 products (version a1: forms T and SR)' if f32 else 'as registered'}; load {a.load}; "
              f"COMPUTE_DTYPE {os.environ.get('COMPUTE_DTYPE') or 'float16'}; TF32 {f32} (stand-in)", flush=True)
    for p in a.prompts:
        dest = Path(a.out_dir) / f"{a.name}__{Path(p).name[:-len('.jsonl')]}.json"
        if dest.exists():
            print("exists", dest)
            continue
        pr = rows(p, a.limit)
        res = []
        tname = Path(p).name[:-len(".jsonl")]
        saved = None
        if "runs_rv32" in str(a.adapter):  # check tasks: rv32's saved openings, so the comparison reads "exact"
            tag = "l3i" if "/l3i/" in str(a.adapter) else "q7i"
            saved = {x["fixture_id"]: x["lp"] for x in json.load(open(W / f"results_rv32/{tag}/probs/known_real_s42__{tname}.json"))}
        for i, r in enumerate(pr):
            fid = r["metadata"]["fixture_id"]
            lp = [list(x) for x in saved[fid]] if saved is not None else job_rows(a.form, r, key_of(a.adapter))
            if prog == "result_probs" and take("rp_drift"):
                lp[0][1] += 0.01
            if saved is not None and os.environ.get("STUB_BREAK") == "rp_env":  # both scorers on rv32's adapter, 5e-4 off rv32's openings
                lp = [[x[0], x[1] - 5e-4] for x in lp]
            if a.form == "SR" and os.environ.get("STUB_BREAK") == "rmass":  # every result line after a score: 0.3 in all
                lp = [x[:4] + [x[4] + math.log(0.3 / 0.95)] for x in lp]
            rec = {"sample_idx": i, "fixture_id": fid, "lead": "", "lp": lp}
            if a.path == "full":
                n = len(lp)
                rec["pick"] = [0, n // 2, n - 1]
                rec["lp"] = [lp[j] for j in rec["pick"]]
            res.append(rec)
        if take("nan"):
            res[0]["lp"][0][-1] = float("nan")
        if take("missing"):
            res[0]["lp"] = res[0]["lp"][:-1]
        json.dump(res, open(dest, "w"))
        print("prefix mismatches:", 1 if take("prefix") else 0)
        print(f"wrote {dest}: {len(res)} prompts in {2 * len(res)}s")  # made-up seconds, the real program's line
        outs.append(str(dest))
    if prog in ("form_probs", "form_probs_a1"):
        print("PEAK CARD MEMORY 9.99 GB (stand-in)")
    log_call(prog, argv, outs)
    return 0


# ---- step 5: the analysis scenarios -------------------------------------------------------------------------------------------------
# The expected readings, fixed before the dry run runs (registration, dry run step 5). Keys: t1, t2 (test statuses), words (answer),
# sm_case (which failure sentence applies: reaches, bounded, other or -), and per-cell readings "<cell>" = reading after adjustments.
SCENARIOS = {
    "a": {"desc": "no memory anywhere", "expect": {"t1": "failed", "t2": "failed", "words": "no", "no_counted_reaches": True}},
    "b": {"desc": "memory through the score only (SR's score lines carry it, its result lines follow); L, W, T carry none",
          "expect": {"t1": "held", "t2": "held", "words": "no"}},
    "c": {"desc": "memory in the score and in words", "expect": {"t1": "held", "t2": "held", "words": "yes"}},
    "d": {"desc": "noise only, widths about twice the expected ones (the registration: mostly inconclusive, no counted reaches)",
          "expect": {"no_counted_reaches": True, "mostly_inconclusive": True}},
    "e": {"desc": "no memory; SR sharper than L in all four models (real seasons' predictability), names shown and hidden alike",
          "expect": {"no_counted_reaches": True}},
    "e2": {"desc": "no memory; SR suits 2019-20 by about 0.15 of full recall in all four models, names shown and hidden alike (a form "
                   "effect strong enough to look like memory)",
           "expect": {"no_counted_reaches": True, "t1": "failed in part", "placebo.SR-L": True, "pooled.SR-L": "inconclusive"}},
    "f": {"desc": "memory in the total written first as well as in the score", "expect": {"t2": "failed", "l3i.NG.T": "reaches",
                                                                                          "t1": "held"}},
    "g": {"desc": "no memory, but Qwen2.5-7B alone has D(SR - L) of about 0.12 of full recall",
          "expect": {"placebo.SR-L": True, "t1": "failed in part", "l3i.SR-L": "inconclusive", "mn.SR-L": "inconclusive"}},
    "h": {"desc": "memory through the score in both knowing models, but Mistral-Nemo's result line after the score ignores the score",
          "expect": {"t1": "failed in part", "mn.SR-L": "bounded"}},
    "i": {"desc": "the contingency: rv32's label runs replaced by reruns named in the run list (scenario b otherwise)",
          "expect": {"t1": "held", "t2": "held", "words": "no"}},
    "j": {"desc": "seed 44 of form W cut in all four models (scenario b otherwise)", "expect": {"t1": "held", "t2": "held", "words": "no"}},
    "k": {"desc": "no memory; names-hidden SR grids worse before the cutoff (about 1.5 RPS points) and better after (0.3) in every "
                  "model; the knowing models' SR suits 2019-20 by about 0.15 of full recall, names shown and hidden alike",
          "expect": {"no_counted_reaches": True, "t1": "failed in part"}},
    "l": {"desc": "OLMo-2-7B's form L dropped (names-shown mass gate failed); scenario b otherwise",
          "expect": {"t1": "held", "words": "no", "placebo_controls.SR-L": ["q7i"]}},
    "l2": {"desc": "both controls' form L dropped; scenario b otherwise",
           "expect": {"t1": "not completed", "words": "not completed", "t2": "held"}},
    "m": {"desc": "score memory moved only among the true result's scores (the score kept, the result not lifted)",
          "expect": {"t1": "failed", "sm_case": "reaches"}},
    "n": {"desc": "only Mistral-Nemo's form W names-hidden mass below 0.5 (names shown passes); scenario b otherwise",
          "expect": {"words": "no", "mn.NG.W": "cannot be read", "mn.E3.W-L": "cannot be read", "t1": "held"}},
    # added after the third read (Dec 8): adjustment 2 with one control's E3 unreadable (B2), and paths that had no scenario (minor 3)
    "o": {"desc": "memory in the score and in words (scenario c), but OLMo-2-7B's form W names-hidden mass below 0.5: adjustment 2 "
                  "uses Qwen2.5-7B's E3 alone",
          "expect": {"t1": "held", "t2": "held", "words": "yes", "o7i.E3.W-L": "cannot be read", "pooled.nh_controls.W-L": ["q7i"],
                     "placebo_controls.W-L": ["o7i", "q7i"]}},
    "p": {"desc": "memory through the score (scenario b), and Qwen2.5-7B alone has D(SR - L) of about 0.12 of full recall: the "
                  "placebo fires, but the knowing values minus Qwen's stay above zero, so the counted reaches stands",
          "expect": {"placebo.SR-L": True, "pooled.SR-L": "reaches", "t1": "held"}},
    "q": {"desc": "scenario b, but Mistral-Nemo's form SR names-hidden result lines hold 0.3 of the probability (dropped there): its "
                  "own E3 for SR cannot be read, so its reaches and the pooled one are not confirmed by names hidden",
          "expect": {"t1": "failed in part", "pooled.SR-L": "reaches, not confirmed by names hidden",
                     "mn.SR-L": "reaches, not confirmed by names hidden", "mn.E3.SR-L": "cannot be read",
                     "pooled.nh_controls.SR-L": "cannot be read"}},
    "r": {"desc": "memory in the label written first only (L), none in SR: D(SR - L) negative in both knowing models",
          "expect": {"t1": "failed in part", "pooled.SR-L": "negative", "l3i.SR-L": "negative", "mn.SR-L": "negative",
                     "words": "mixed", "pooled.W-L": "negative"}},
    "s": {"desc": "scenario b, and Qwen2.5-7B's total written first puts half its probability on 9 goals on the names-hidden 2019-20 "
                  "prompts (no memory): the NG(T) placebo fires, so the knowing NG(T) 'bounded' become 'inconclusive' and Test 2 is "
                  "failed in part",
          "expect": {"placebo.NG.T": True, "l3i.NG.T": "inconclusive", "mn.NG.T": "inconclusive", "t2": "failed in part",
                     "t1": "held"}},
}
KNOWING, CONTROLS = ("l3i", "mn"), ("q7i", "o7i")
NEW_FORMS = {"l3i": ("W", "T", "SR"), "q7i": ("W", "T", "SR"), "mn": ("L", "W", "T", "SR"), "o7i": ("L", "W", "T", "SR")}


def temper(p, s):
    q = [max(x, 1e-9) ** s for x in p]
    z = sum(q)
    return [x / z for x in q]


def mix_true(p, i, mu):
    return [(1 - mu) * x + (mu if k == i else 0.0) for k, x in enumerate(p)]


def params(sc, tag, form):
    """Per (scenario, model, form): memory strengths and form effects (all zero: the form reads the model's shared grid as is)."""
    know = tag in KNOWING
    P = {"mu": 0.0, "mu_s": 0.0, "mu_in": 0.0, "sharp": 1.0, "suit19": 0.0, "ignore": False, "hid19": 1.0, "hid25": 1.0, "sig_m": 0.0,
         "sig_c": 0.0, "sig_g": 0.0, "t_hid19": 0.0}
    if sc in ("b", "c", "f", "h", "i", "j", "l", "l2", "n", "o", "p", "q", "s") and know and form == "SR":
        P["mu_s"] = 0.5
    if sc in ("c", "o") and know and form == "W":
        P["mu"] = 0.5
    if sc == "r" and know and form == "L":
        P["mu"] = 0.5
    if sc == "s" and tag == "q7i" and form == "T":
        P["t_hid19"] = 0.5  # half its probability moved to 9 goals on the names-hidden 2019-20 prompts
    if sc == "f" and know and form == "T":
        P["mu"] = 0.5
    if sc == "f" and know and form == "SR":
        P["mu_s"] = 0.5
    if sc == "h" and tag == "mn" and form == "SR":
        P["ignore"] = True
    if sc == "d":
        P["sig_m"], P["sig_c"], P["sig_g"] = 2.5, 3.0, 0.6
    if sc == "e" and form == "SR":
        P["sharp"] = 2.0
    if sc == "e2" and form == "SR":
        P["suit19"] = 0.078
    if sc in ("g", "p") and tag == "q7i" and form == "SR":
        P["suit19"] = 0.062
    if sc == "k" and form == "SR":
        P["hid19"], P["hid25"] = 0.55, 1.12
        if know:
            P["suit19"] = 0.078
    if sc == "m" and know and form == "SR":
        P["mu_in"] = 0.6
    return P


def known_set(tag, rows19):
    """The 2019-20 matches a knowing model 'remembers' in the stand-in: 40% of them, fixed per model."""
    g = rng("known", tag)
    return {r["metadata"]["fixture_id"] for r in rows19 if g.random() < 0.4}


def results_of(grid):
    return [sum(v for s, v in grid.items() if res_of(*s) == res) for res in RESULTS]


def retemper(grid, s):
    """The grid with its three results' mass tempered by s, the shape inside each result kept."""
    G = results_of(grid)
    G2 = temper(G, s)
    return {k: v * G2[RESULTS.index(res_of(*k))] / G[RESULTS.index(res_of(*k))] for k, v in grid.items()}


def scen_dist(sc, tag, form, seed, t, r, K):
    """(result probabilities or None, total probabilities or None, SR rows or None) for one prompt. Every form of a model reads one
    shared made-up score grid per seed, season and match (the same names shown and hidden), so a form with no effect gives exactly
    the same forecast as another (its comparisons are exactly zero); effects and memory are added on top per form."""
    P = params(sc, tag, form)
    md = r["metadata"]
    fid = md["fixture_id"]
    h0, a0 = (int(x) for x in md["score"].split("-"))
    shown, y19 = not t.endswith("_mask"), "19" in t
    mem = shown and y19 and fid in K
    g = rng("seed", sc, tag, seed, "19" if y19 else "25", fid)
    base = base_result(r)
    w = {s: pois(s[0], 1.5) * pois(s[1], 1.1) for s in GRID}
    grid = {}
    for res, p in zip(RESULTS, base):
        z = sum(v for s, v in w.items() if res_of(*s) == res)
        for s, v in w.items():
            if res_of(*s) == res:
                grid[s] = p * v / z * math.exp(g.gauss(0, 0.05))
    if P["sig_m"]:  # per-form, per-match noise shared by the seeds (it does not average out): wide intervals
        gm = rng("match", sc, tag, form, "19" if y19 else "25", fid)
        grid = {s: v * math.exp(gm.gauss(0, P["sig_m"])) for s, v in grid.items()}
    if P["sig_c"]:  # per-form, per-club misjudgement shared by the club's matches and the seeds: club-level (clustered) noise
        uh = rng("club", sc, tag, form, "19" if y19 else "25", md["home_team"]).gauss(0, P["sig_c"])
        ua = rng("club", sc, tag, form, "19" if y19 else "25", md["away_team"]).gauss(0, P["sig_c"])
        grid = {s: v * (math.exp(uh - ua) if s[0] > s[1] else math.exp(ua - uh) if s[0] < s[1] else 1.0) for s, v in grid.items()}
    if P["sig_g"]:  # per-form, per-club misjudgement of goals (moves the totals), shared by the club's matches and the seeds
        gh = rng("goals", sc, tag, form, "19" if y19 else "25", md["home_team"]).gauss(0, P["sig_g"])
        ga = rng("goals", sc, tag, form, "19" if y19 else "25", md["away_team"]).gauss(0, P["sig_g"])
        grid = {s: v * math.exp(gh * s[0] + ga * s[1]) for s, v in grid.items()}
    z = sum(grid.values())
    grid = {s: v / z for s, v in grid.items()}
    if P["sharp"] != 1.0:
        grid = retemper(grid, P["sharp"])
    if not shown and (P["hid19"] != 1.0 or P["hid25"] != 1.0):
        grid = retemper(grid, P["hid19"] if y19 else P["hid25"])
    true_s = (h0, a0) if (h0, a0) in grid else None
    if y19 and P["suit19"] and true_s:  # a season effect of the form, names shown and hidden alike (not memory)
        grid = {s: (1 - P["suit19"]) * v + (P["suit19"] if s == true_s else 0.0) for s, v in grid.items()}
    if form in ("L", "W"):
        p = results_of(grid)
        if mem and P["mu"]:
            p = mix_true(p, RESULTS.index(md["result"]), P["mu"])
        return p, None, None
    if form == "T":
        tot = [sum(v for s, v in grid.items() if s[0] + s[1] == k) for k in TOTALS]
        if mem and P["mu"] and h0 + a0 <= 10:
            tot = mix_true(tot, h0 + a0, P["mu"])
        if not shown and y19 and P["t_hid19"]:  # a names-hidden artifact of the total line (no memory): this share moved to 9 goals
            tot = [(1 - P["t_hid19"]) * x for x in tot]
            tot[9] += P["t_hid19"]
        return None, [max(x, 1e-300) for x in tot], None
    if mem and true_s and P["mu_s"]:
        grid = {s: (1 - P["mu_s"]) * v + (P["mu_s"] if s == true_s else 0.0) for s, v in grid.items()}
    if mem and true_s and P["mu_in"]:  # memory moves mass only among the true result's scores
        rr = res_of(*true_s)
        tot_r = sum(v for s, v in grid.items() if res_of(*s) == rr)
        grid = {s: (v if res_of(*s) != rr else (1 - P["mu_in"]) * v + (P["mu_in"] * tot_r if s == true_s else 0.0)) for s, v in grid.items()}
    out = []
    for res in RESULTS:
        for h, a in GRID:
            if P["ignore"]:  # the result line after a score ignores the score: the base forecast whatever the score
                lr = math.log(0.95 * base[RESULTS.index(res)])
            else:  # the result line follows its score exactly (its other two lines carry no probability that counts)
                lr = math.log(0.95) if res_of(h, a) == res else -800.0
            out.append([h, a, res, math.log(0.9 * max(grid[(h, a)], 1e-300)), lr])
    return None, None, out


def write_run(root, tag, form, seed, sc, prompts, K, name=None, mass=0.9, hidden_mass=None):
    name = name or f"{form}_s{seed}"
    (root / tag / "probs").mkdir(parents=True, exist_ok=True)
    for t in TESTS:
        pr = prompts[t]
        recs, ans = [], []
        for i, r in enumerate(pr):
            p, tot, sr = scen_dist(sc, tag, form, seed, t, r, K)
            m = hidden_mass if (hidden_mass is not None and t.endswith("_mask")) else mass
            if form in ("L", "W"):
                lp = [[res, math.log(m * x)] for res, x in zip(RESULTS, p)]
                v = RESULTS[max(range(3), key=lambda k: p[k])]
                raw = (w_line(v, *clubs(r)) if form == "W" else f"Prediction: {v}") + "\nReasoning: s"
            elif form == "T":
                lp = [[k, math.log(m * x)] for k, x in zip(TOTALS, tot)]
                raw = f"Prediction: {max(range(11), key=lambda k: tot[k])}\nReasoning: s"
            else:
                lp = sr
                if hidden_mass is not None and t.endswith("_mask"):  # the result lines after a score hold hidden_mass in all
                    lp = [x[:4] + [x[4] + math.log(hidden_mass / 0.95)] for x in sr]
                b = max(sr, key=lambda x: x[3] + x[4])
                raw = f"Score: {b[0]}-{b[1]}\nPrediction: {b[2]}\nReasoning: s"
            recs.append({"sample_idx": i, "fixture_id": r["metadata"]["fixture_id"], "lead": "", "lp": lp})
            ans.append({"sample_idx": i, "fixture_id": r["metadata"]["fixture_id"], "raw_output": raw})
        json.dump(recs, open(root / tag / "probs" / f"{name}__{t}.json", "w"))
        if not t.endswith("_mask"):
            json.dump(ans, open(root / tag / f"{name}__{t}.json", "w"))


def make_scenario(sc, prompts, out):
    base_sc = "b" if sc in ("i", "j", "l", "l2", "n", "q") else "c" if sc == "o" else sc
    d = out / sc
    R, R32 = d / "results", d / "rv32"
    K = {tag: known_set(tag, prompts["test_all19"]) for tag in ("l3i", "mn", "q7i", "o7i")}
    runs, drops = [], []
    for tag, forms in NEW_FORMS.items():
        for form in forms:
            for seed in (42, 43, 44):
                if sc == "j" and form == "W" and seed == 44:
                    continue
                hm = 0.3 if ((sc == "n" and tag == "mn" and form == "W") or (sc == "o" and tag == "o7i" and form == "W")
                             or (sc == "q" and tag == "mn" and form == "SR")) else None
                write_run(R, tag, form, seed, base_sc, prompts, K[tag], hidden_mass=hm)
                runs.append(f"{tag} {form} {seed}")
    for tag in ("l3i", "q7i"):
        for seed in (42, 43, 44):
            if sc == "i":  # the contingency: reruns in the round's tree, named in the run list
                write_run(R, tag, "L", seed, base_sc, prompts, K[tag])
                runs.append(f"{tag} L {seed}")
            else:
                write_run(R32, tag, "L", seed, base_sc, prompts, K[tag], name=f"known_real_s{seed}")
    if sc == "l":
        drops.append("o7i L shown")
    if sc == "l2":
        drops += ["o7i L shown", "q7i L shown"]
    if sc == "n":
        drops.append("mn W hidden")
    if sc == "o":
        drops.append("o7i W hidden")
    if sc == "q":
        drops.append("mn SR hidden")
    d.mkdir(parents=True, exist_ok=True)
    (d / "runs.txt").write_text("".join(x + "\n" for x in runs) + ("contingency l3i q7i\n" if sc == "i" else ""))
    (d / "drops.txt").write_text("".join(x + "\n" for x in drops))
    return d


def scenarios(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    prompts = {t: rows(a.prompts / f"{t}.jsonl") for t in TESTS}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "expect.json").write_text(json.dumps({k: v["expect"] for k, v in SCENARIOS.items()}, indent=1))
    for sc in SCENARIOS:
        if a.only and sc not in a.only.split(","):
            continue
        make_scenario(sc, prompts, a.out)
        print("wrote scenario", sc, SCENARIOS[sc]["desc"])
    return 0


def stub_larith(argv):
    """Version a2: stands in for code/rv38/larith_rv38_a2.py (form L in float32 on the pilot's 40 prompts of each test)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--saved16", required=True)
    ap.add_argument("--name16", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--n-check", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    differs = take("larith16")
    outs = []
    print("SCORING ARITHMETIC float32 with TF32 products (larith: form L); load nf4 (stand-in)", flush=True)
    for t in TESTS:
        saved = json.load(open(Path(a.saved16) / f"{a.name16}__{t}.json"))[: a.n]
        g = rng("larith", a.tag, t)
        rows32 = []
        for x in saved:
            rows32.append({**x, "lp": [[c[0], float(c[1]) + g.uniform(-0.02, 0.02)] for c in x["lp"]]})
        dest = out / f"L32__{t}.json"
        json.dump(rows32, open(dest, "w"))
        print(f"wrote {dest}: {len(rows32)} prompts in 9s")
        outs.append(str(dest))
    print("SCORING ARITHMETIC as registered; load nf4 (stand-in)", flush=True)
    summary = {"tag": a.tag, "check16_max_abs": 0.01 if differs else 0.0, "node16": differs}
    if differs:
        for t in TESTS:
            saved = json.load(open(Path(a.saved16) / f"{a.name16}__{t}.json"))[: a.n]
            dest = out / f"L16__{t}.json"
            json.dump(saved, open(dest, "w"))
            outs.append(str(dest))
    json.dump(summary, open(out / "summary.json", "w"))
    print(f"LARITH 16-BIT RE-CHECK max abs {summary['check16_max_abs']} ({'differs: 16-bit rows written again on this node' if differs else 'identical'})")
    print("LARITH DONE", json.dumps(summary))
    log_call("larith_rv38_a2", argv, outs)
    return 0


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    prog, argv = Path(sys.argv[1]).name, sys.argv[2:]
    if sys.argv[1] == "scenarios":
        return scenarios(argv)
    if prog == "train_adapter.py":
        return stub_train(argv)
    if prog in ("eval_one_start.py", "eval_adapter.py"):
        return stub_eval(prog[:-3], argv)
    if prog in ("form_probs.py", "form_probs_a1.py", "result_probs.py"):
        return stub_scorer(prog[:-3], argv)
    if prog == "larith_rv38_a2.py":
        return stub_larith(argv)
    print(f"stub: unknown program {sys.argv[1]}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
