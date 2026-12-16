"""Round rv40: the feasibility check on CPU (Dec 8, 2026). Runs probe_rv40.py's own functions (first version) on the four dry-run
questions of set D (data/rv40/feas/d_real.jsonl: other years of the two worked-example firms; no analysis item; no truth in the file).

    python feas_rv40.py tok  OUT.json TAG [TAG ...]     tokenizer checks only (span checks, format token set, regex flag)
    python feas_rv40.py model OUT.json TAG              tokenizer checks, then the registered 4-bit load and a bfloat16 load

Measured per load: the exact-format share of greedy answers (T-a), the probability that the first scored token is a format token
(T-h), the raw mass of the window (T-f), the blank line's probability after "5.35" inside the first worked example (T-b'), after the
model's own exact-format answers (T-b), and whether the model's own ids equal the scorer's ids for its answer (T-c). Greedy answers
are kept only as shapes with every digit written '#'. No probability of a single candidate and no truth is read or written: the
decision uses technical checks only. CPU only: the job refuses a GPU.
"""
import gc
import importlib.util
import json
import os
import re
import resource
import statistics
import sys
import time

W = "/usr/project/xtmp/zf93/parser-rescue-dec7"
MODELS = {  # tag: (hub id, registered revision, compute type, own code (PIT), attention, greedy batch)
    "l3b": ("meta-llama/Meta-Llama-3-8B", "8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920", "float16", False, "sdpa", 4),
    "l31b": ("meta-llama/Llama-3.1-8B", "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b", "float16", False, "sdpa", 4),
    "mi": ("mistralai/Mistral-7B-v0.3", "caa1feb0e54d415e2df31207e5f4e273e33509b1", "float16", False, "sdpa", 4),
    "mn": ("mistralai/Mistral-Nemo-Base-2407", "a4477a2f977929a969745b69bbd62e03043551a5", "bfloat16", False, "sdpa", 4),
    "ms": ("mistralai/Mistral-Small-24B-Base-2501", "b0a2e4ed093c26997495ae625528f81ea04b749f", "bfloat16", False, "sdpa", 4),
    "q7b": ("Qwen/Qwen2.5-7B", "d149729398750b98c0af14eb82c78cfe92750796", "float16", False, "sdpa", 4),
    "o7b": ("allenai/OLMo-2-1124-7B", "7df9a82518afdecae4e8c026b27adccc8c1f0032", "bfloat16", False, "sdpa", 4),
    "p18": ("Diamegs/PIT-4B-201812", "9bba5a6507f61a0903ed6f55e841fafba420b8d9", "bfloat16", True, "eager", 1),
    "p24": ("Diamegs/PIT-4B-202412", "71fe135d8e936bf899832094a063b18bbe9c2416", "bfloat16", True, "eager", 1),
    "f18": ("Diamegs/PIT-4B-FT-201812", "a93820f680b7dd91732ed769e92b47b8fe3986c0", "bfloat16", True, "eager", 1),
    "f24": ("Diamegs/PIT-4B-FT-202412", "c82f0c11e583b5a95202ccf1ecba09ab8463c75a", "bfloat16", True, "eager", 1),
}
TEKKEN = {"mn", "ms"}


def mask(s):
    return re.sub(r"\d", "#", s)


def model_dir(tag):
    hub, rev = MODELS[tag][:2]
    root = f"{W}/hf-cache/models--{hub.replace('/', '--')}"
    got = open(f"{root}/refs/main").read().strip()
    if got != rev:
        raise SystemExit(f"REFUSED: {tag} cache points to {got}, registered {rev}")
    return f"{root}/snapshots/{rev}"


def probe():
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location("probe_rv40", os.path.join(here, "probe_rv40.py"))
    P = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(P)
    return P


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def tok_phase(P, tag, items, variant=None):
    """Span checks on every window, the format token set, first ids, blank line, token counts. Returns (tok, record, rows)."""
    path = model_dir(tag)
    t0 = time.time()
    tok = P.load_tokenizer(path, remote=MODELS[tag][3], fix_regex=variant)
    ex = items[0]["examples"]
    blank = P.blank_ref(tok, ex)
    rec = {"tokenizer": type(tok).__name__, "variant_fix_mistral_regex": variant, "blank_ids": blank["ids"],
           "blank_pieces": [tok.decode([i]) for i in blank["ids"]], "blank_prefix_ok": blank["prefix_ok"], "items": {}}
    fails = {"prefix": 0, "decode": 0, "blank": 0, "xy": 0, "unique": 0, "empty_number": 0, "blank_not_in_prompt": 0}
    rows_all = {}
    for it in items:
        prompt = P.prompt_of(ex, it["question"])
        p_ids = P.ids_of(tok, prompt)
        rows = [P.span_row(tok, prompt, p_ids, c) for c in it["cands"]]
        f, bad, in_prompt, lens = P.span_checks(tok, prompt, rows, blank)
        for k, v in f.items():
            fails[k] += v
        fails["blank_not_in_prompt"] += 0 if in_prompt else 1
        rec["items"][it["item"]] = {"prompt_tokens": len(p_ids), "first_ids": p_ids[:5], "span_tokens_min": min(lens),
                                    "span_tokens_max": max(lens), "fail_examples": [[mask(str(x)) for x in b] for b in bad]}
        rows_all[it["item"]] = (prompt, p_ids, rows)
    rec["span_failures"] = fails
    rec["span_failures_total"] = sum(fails.values()) - fails["empty_number"]
    fs, badctx = P.format_first_tokens(tok)
    rec["format_set_size"] = len(fs)
    rec["format_set_pieces_sample"] = [mask(tok.decode([i])) for i in fs[:12]]
    rec["format_set_ctx_mismatch"] = badctx
    # every candidate's first span token must be in the set (the set was built with a short context)
    rec["format_set_covers_real_windows"] = all(r["ids"][r["k"]] in set(fs) for _, _, rows in rows_all.values() for r in rows)
    rec["seconds"] = round(time.time() - t0, 1)
    return tok, rec, rows_all, fs, blank


def regex_compare(P, tag, items):
    """Mistral-Nemo and Mistral-Small: ids under fix_mistral_regex=True against False, for every prompt and candidate row."""
    out = {}
    try:
        tt = P.load_tokenizer(model_dir(tag), fix_regex=True)
        tf = P.load_tokenizer(model_dir(tag), fix_regex=False)
    except TypeError as e:
        return {"flag_accepted": False, "error": str(e)[:200]}
    ex = items[0]["examples"]
    diff_prompt, diff_rows, n = 0, 0, 0
    for it in items:
        prompt = P.prompt_of(ex, it["question"])
        a, b = P.ids_of(tt, prompt), P.ids_of(tf, prompt)
        diff_prompt += a != b
        for c in it["cands"]:
            n += 1
            diff_rows += P.ids_of(tt, prompt + " " + c + "\n\nQuestion:") != P.ids_of(tf, prompt + " " + c + "\n\nQuestion:")
    def pretok(t):
        try:
            return json.loads(t.backend_tokenizer.to_str()).get("pre_tokenizer")
        except Exception as e:
            return f"unreadable: {e}"
    out["pre_tokenizer_differs"] = pretok(tt) != pretok(tf)
    out.update(flag_accepted=True, prompts_differ=diff_prompt, rows_differ=diff_rows, rows=n,
               default_equals_true=P.ids_of(P.load_tokenizer(model_dir(tag)), P.prompt_of(ex, items[0]["question"])) ==
               P.ids_of(tt, P.prompt_of(ex, items[0]["question"])))
    return out


def load_phase(P, tag, tok, items, rows_all, fs, blank, quantized, alt_toks=None, ctype=None):
    """One model load and its measurements. A failure is recorded; for a 4-bit load with float16 compute (the registered GPU
    setting of four models), a failure on the CPU backend is retried once with bfloat16 compute and labelled as a CPU departure."""
    import traceback
    ctype = ctype or (MODELS[tag][2] if quantized else "bfloat16")
    over = os.environ.get("RV40_CPU_COMPUTE")
    if quantized and over and over != ctype:  # v3: a labelled CPU-only departure (float16 runs at reference speed on these CPUs)
        rec, sc = load_phase(P, tag, tok, items, rows_all, fs, blank, quantized, alt_toks, over)
        rec["cpu_departure"] = f"4-bit load with {over} compute on the CPU (registered GPU compute type: {ctype}); see cpu_matmul_seconds"
        return rec, sc
    try:
        return measure(P, tag, tok, items, rows_all, fs, blank, quantized, alt_toks, ctype)
    except Exception as e:  # recorded, not hidden
        err = f"{type(e).__name__}: {str(e)[:300]} | {traceback.format_exc()[-600:]}"
        print(tag, "ERROR", "4bit" if quantized else "unquantised", ctype, err, flush=True)
        gc.collect()
        if quantized and ctype == "float16":
            rec, sc = load_phase(P, tag, tok, items, rows_all, fs, blank, quantized, alt_toks, "bfloat16")
            rec["cpu_departure"] = "float16 compute failed on the CPU backend; bfloat16 compute used for this CPU check only"
            rec["float16_error"] = err
            return rec, sc
        return {"quantized": quantized, "compute_dtype": ctype, "error": err}, None


def measure(P, tag, tok, items, rows_all, fs, blank, quantized, alt_toks, ctype):
    """One model load: scoring of every window, greedy answers, the model's own answers scored, gates."""
    import torch
    hub, rev, _, remote, attn, gbatch = MODELS[tag]
    path = model_dir(tag)
    rec = {"quantized": quantized, "compute_dtype": ctype, "attn": attn}
    t0 = time.time()
    m = P.load_model(path, quantized, ctype, attn, remote)
    rec["load_seconds"] = round(time.time() - t0, 1)
    rec["model_class"] = type(m).__name__
    rec["rms_norm_eps"] = getattr(m.config, "rms_norm_eps", None)
    bl = len(blank["ids"])
    per, scores = {}, {}
    t1 = time.time()
    for it in items:
        prompt, p_ids, rows = rows_all[it["item"]]
        out, extra = P.score_rows(m, tok, rows, bl, fmt_set=fs, inprompt=[(blank["pre_len"], blank["ids"]), (blank["pre_len2"], blank["ids"])])
        lps = [o["lp"] for o in out]
        scores[it["item"]] = lps
        per[it["item"]] = {"window_mass": sum(torch.tensor(lps, dtype=torch.float64).exp().tolist()),
                           "window_mass_number_only": sum(torch.tensor([o["number"] for o in out], dtype=torch.float64).exp().tolist()),
                           "end_prob_median": statistics.median(torch.tensor([o["end"] for o in out]).exp().tolist()),
                           "format_mass": extra["format_mass"], "inprompt_end_prob": float(torch.tensor(extra["inprompt_end_lp"]).exp()),
                           "inprompt_end_prob_ex2": float(torch.tensor(extra["inprompt_end_lp2"]).exp()),
                           "first_token_top5": [[mask(a), p] for a, p in extra["top5"]], "finite": all(map(lambda v: v == v and abs(v) != float("inf"), lps)),
                           "n_cands": len(rows)}
    rec["score_seconds"] = round(time.time() - t1, 1)
    # greedy answers (registered: batches of 16 with left padding, PIT one at a time; here 4 questions)
    t2 = time.time()
    prompts = [rows_all[it["item"]][0] for it in items]
    gen = P.greedy(m, tok, prompts, gbatch)
    rec["greedy_seconds"] = round(time.time() - t2, 1)
    gc_ = getattr(m, "generation_config", None)
    e = getattr(gc_, "eos_token_id", None)
    eos_ids = set(e if isinstance(e, list) else ([e] if e is not None else [])) | ({tok.eos_token_id} if tok.eos_token_id is not None else set())
    rec["eos_ids"] = sorted(eos_ids)
    g_out = []
    own_rows = []
    for it, g in zip(items, gen):
        pr = P.parse(g["line"])
        d = {"item": it["item"], "shape": mask(g["text"]), "line_shape": mask(g["line"]), "exact": pr["exact"], "number": pr["number"]}
        if pr["exact"]:
            prompt, p_ids, _ = rows_all[it["item"]]
            r = P.span_row(tok, prompt, p_ids, pr["value"])
            span = r["ids"][r["k"]:r["n"]]
            d["tc_ids_equal"] = g["ids"][:len(span)] == span
            nb = len(span) - len(blank["ids"])  # v3: the number's own tokens, and what the model wrote right after them
            d["tc_number_ids_equal"] = g["ids"][:nb] == span[:nb]
            nxt = g["ids"][nb:nb + 3]
            d["after_number_ids"] = nxt
            d["after_number_pieces"] = [mask(tok.decode([i])) for i in nxt]
            d["after_number_is_eos"] = bool(nxt) and nxt[0] in eos_ids
            d["after_number_lp"] = g["lps"][nb] if len(g["lps"]) > nb else None
            d["gen_lp_span"] = sum(g["lps"][:len(span)]) if d["tc_ids_equal"] else None
            own_rows.append((d, r))
            if alt_toks:  # Mistral regex variants: the scorer's ids for the same answer under each tokenizer setting
                d["tc_ids_equal_by_variant"] = {}
                for name, t in alt_toks.items():
                    pi = P.ids_of(t, prompt)
                    rr = P.span_row(t, prompt, pi, pr["value"])
                    d["tc_ids_equal_by_variant"][name] = g["ids"][:rr["n"] - rr["k"]] == rr["ids"][rr["k"]:rr["n"]]
        g_out.append(d)
    for d, r in own_rows:  # teacher-forced score of the model's own answer: T-b and T-c's log-probability difference
        o, _ = P.score_rows(m, tok, [r], bl)
        d["own_end_prob"] = float(torch.tensor(o[0]["end"]).exp())
        if d.get("gen_lp_span") is not None:
            d["tc_lp_abs_diff"] = abs(d["gen_lp_span"] - o[0]["lp"])
        d.pop("gen_lp_span", None)
    rec["greedy"] = g_out
    rec["items"] = per
    n_exact = sum(d["exact"] for d in g_out)
    share = n_exact / len(g_out)
    tc_eq = [d["tc_ids_equal"] for d in g_out if d["exact"]]
    tc_diff = [d.get("tc_lp_abs_diff") for d in g_out if d["exact"]]
    tc_num = [d["tc_number_ids_equal"] for d in g_out if d["exact"]]
    gates = {
        "T-a exact-format share": {"value": share, "verdict": "pass" if share >= 0.9 else ("flag" if share >= 0.5 else "terminal")},
        "T-h format mass median": {"value": med([v["format_mass"] for v in per.values()])},
        "T-f window mass median": {"value": med([v["window_mass"] for v in per.values()])},
        "T-b' in-prompt end median": {"value": med([v["inprompt_end_prob"] for v in per.values()])},
        "T-b own-answer end median": {"value": med([d.get("own_end_prob") for d in g_out if d["exact"]])},
        "T-c ids equal share": {"value": (sum(tc_eq) / len(tc_eq)) if tc_eq else None},
        "T-c median |lp diff|": {"value": med(tc_diff)},
        "finite": {"value": all(v["finite"] for v in per.values())},
        "diag: T-c number-part ids equal share": {"value": (sum(tc_num) / len(tc_num)) if tc_num else None, "verdict": "diagnostic"},
        "diag: in-prompt end after example 2, median": {"value": med([v["inprompt_end_prob_ex2"] for v in per.values()]), "verdict": "diagnostic"},
    }
    bars = {"T-h format mass median": (0.5, ">="), "T-f window mass median": (1e-5, ">="), "T-b' in-prompt end median": (0.10, ">="),
            "T-b own-answer end median": (0.10, ">="), "T-c ids equal share": (0.95, ">="), "T-c median |lp diff|": (1.0, "<=")}
    for k, (bar, op) in bars.items():
        v = gates[k]["value"]
        gates[k]["bar"] = f"{op} {bar}"
        gates[k]["verdict"] = "not available" if v is None else ("pass" if (v >= bar if op == ">=" else v <= bar) else "terminal")
    gates["finite"]["verdict"] = "pass" if gates["finite"]["value"] else "terminal"
    rec["gates"] = gates
    rec["max_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
    del m
    gc.collect()
    return rec, scores


def main():
    mode, out_path, tags = sys.argv[1], sys.argv[2], sys.argv[3:]
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise SystemExit("REFUSED: a GPU was given to a CPU job")
    import torch
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    P = probe()
    items = [json.loads(l) for l in open(os.environ["RV40_D"], encoding="utf-8")]
    assert all("truth" not in it and "v" not in it for it in items)
    import hashlib
    R = {"mode": mode, "probe_md5": hashlib.md5(open(P.__file__, "rb").read()).hexdigest(),
         "driver_md5": hashlib.md5(open(__file__, "rb").read()).hexdigest(),
         "d_md5": hashlib.md5(open(os.environ["RV40_D"], "rb").read()).hexdigest(), "host": os.uname().nodename,
         "threads": torch.get_num_threads(), "torch": torch.__version__, "models": {}}
    import transformers
    R["transformers"] = transformers.__version__
    sp = {}  # v3: seconds for one 1024 x 4096 by 4096 x 4096 matrix product per type, on this node's CPUs
    for dt_ in ("float32", "bfloat16", "float16"):
        a = torch.randn(1024, 4096).to(getattr(torch, dt_)); b = torch.randn(4096, 4096).to(getattr(torch, dt_))
        t0 = time.time(); (a @ b).sum().item(); sp[dt_] = round(time.time() - t0, 3)
    R["cpu_matmul_seconds"] = sp
    print("CPU MATMUL seconds", sp, flush=True)
    R["cpu_compute_override"] = os.environ.get("RV40_CPU_COMPUTE")

    def save():
        json.dump(R, open(out_path + ".part", "w"), indent=1)

    for tag in tags:
        M = R["models"].setdefault(tag, {})
        variant = True if tag in TEKKEN else None
        if tag in TEKKEN:
            M["regex"] = regex_compare(P, tag, items)
            if not M["regex"].get("flag_accepted"):
                variant = None
        tok, M["tokenizer"], rows_all, fs, blank = tok_phase(P, tag, items, variant)
        print(tag, "TOKENIZER", json.dumps({k: M["tokenizer"][k] for k in ("span_failures_total", "format_set_size", "blank_pieces",
                                                                             "format_set_covers_real_windows", "seconds")}), flush=True)
        save()
        if mode != "model":
            continue
        alt = None
        if tag in TEKKEN and M["regex"].get("flag_accepted"):
            alt = {"fix_true": P.load_tokenizer(model_dir(tag), fix_regex=True), "fix_false": P.load_tokenizer(model_dir(tag), fix_regex=False)}
        M["load_4bit"], s4 = load_phase(P, tag, tok, items, rows_all, fs, blank, True, alt)
        print(tag, "4BIT", json.dumps({k: v["verdict"] + " " + str(v["value"]) for k, v in M["load_4bit"].get("gates", {}).items()}),
              M["load_4bit"].get("error", ""), flush=True)
        save()
        M["load_bf16"], sb = load_phase(P, tag, tok, items, rows_all, fs, blank, False, alt)
        M["load_bf16"]["note"] = "unquantised load in bfloat16, for comparison with the registered 4-bit load"
        print(tag, "BF16", json.dumps({k: v["verdict"] + " " + str(v["value"]) for k, v in M["load_bf16"].get("gates", {}).items()}),
              M["load_bf16"].get("error", ""), flush=True)
        if s4 and sb:
            M["spearman_4bit_bf16"] = {k: P.spearman(s4[k], sb[k]) for k in s4}
            M["spearman_4bit_bf16_median"] = statistics.median(M["spearman_4bit_bf16"].values())
        save()
    os.replace(out_path + ".part", out_path)
    print("FEAS DONE", mode, " ".join(tags), flush=True)


if __name__ == "__main__":
    main()
