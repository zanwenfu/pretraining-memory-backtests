"""Round rv40 free dry run: the tokenizer checks (registration, Free dry run, "Tokenizer checks"). Cluster CPU job, no model, Hub offline.

    python tokcheck_rv40.py PROMPTS_DIR OUT_JSON FORMAT_SETS_JSON [TAG ...]       (default: all nine)

For each tokenizer and every prompt and candidate of every set (B, M, A, D; real, fictional and shuffled versions), through
probe_rv40.py's own functions: the five span checks (prompt is a prefix; prompt plus span decodes to prompt + " " + c + "\\n\\n"; the span
ends in the blank line written inside the first worked example; X and Y share every token before "Question"/"Answer"; no two candidates
of a window share a span), with 0 failures allowed; span token counts per window; the format token set (frozen into FORMAT_SETS_JSON,
which the jobs check) and that it holds every candidate's first span token; for Mistral-Nemo and Mistral-Small, every prompt and
candidate row whose ids differ between fix_mistral_regex=True and False; the first five ids of a prompt; the longest row.
Broken on purpose: scoring "\\n\\n" at the end of the string must fail the blank-line check for PIT's tokenizer, and a candidate scored
without its leading space must fail the decode check for at least the Llama tokenizer. Exit 0 only if every check passes and both
planted faults are caught.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("RV40_DEVICE", "cpu")
import probe_rv40 as P  # noqa: E402

SETS = ("B", "M", "A", "D")


def planted(tok, it, blank):
    """The two broken-on-purpose spans: (1) the blank line at the end of the string (rv39's fault); (2) no leading space."""
    prompt = P.prompt_of(it["examples"], it["q"]["real"])
    p_ids = P.ids_of(tok, prompt)
    c = it["cands"][0]
    x1 = P.ids_of(tok, prompt + " " + c + "\n\n")
    r1 = {"c": c, "ids": x1, "k": len(p_ids), "n": len(x1), "prefix_ok": x1[:len(p_ids)] == p_ids,
          "tail_x": P.ids_of(tok, "Question:")[-2:], "tail_y": P.ids_of(tok, "Answer:")[-2:]}
    f1, _, _, _ = P.span_checks(tok, prompt, [r1], blank)
    x2 = P.ids_of(tok, prompt + c + "\n\nQuestion:")
    y2 = P.ids_of(tok, prompt + c + "\n\nAnswer:")
    d2 = P.first_diff(x2, y2)
    r2 = {"c": c, "ids": x2[:d2], "k": len(p_ids), "n": d2, "prefix_ok": x2[:len(p_ids)] == p_ids, "tail_x": x2[d2:], "tail_y": y2[d2:]}
    f2, _, _, _ = P.span_checks(tok, prompt, [r2], blank)
    return {"end_of_string_blank_fails": f1["blank"] > 0, "no_space_fails": (f2["decode"] + f2["prefix"]) > 0}


def main():
    prompts, out, fmt_path = sys.argv[1:4]
    tags = sys.argv[4:] or list(P.MODELS)
    items = {s: P.read_set(prompts, s) for s in SETS if os.path.exists(os.path.join(prompts, f"{s.lower()}_real.jsonl"))}
    R = {"prompts_md5sums": open(os.path.join(prompts, "MD5SUMS")).read(), "probe_md5": __import__("hashlib").md5(open(P.__file__, "rb").read()).hexdigest(),
         "tags": {}}
    fmt_sets = json.load(open(fmt_path)) if os.path.exists(fmt_path) else {}
    ok_all = True
    for tag in tags:
        t0 = time.time()
        hub, rev, _, remote = P.MODELS[tag][:4]
        tok = P.load_tokenizer(P.model_dir(tag), remote=remote, fix_regex=P.FIX_REGEX.get(tag))
        anyit = next(iter(items.values()))[0]
        blank = P.blank_ref(tok, anyit["examples"])
        fs, fbad = P.format_first_tokens(tok)
        fset = set(fs)
        rec = {"blank_ids": blank["ids"], "blank_pieces": [tok.decode([i]) for i in blank["ids"]], "format_set_size": len(fs),
               "format_set_ctx_mismatch": fbad, "first_ids": P.ids_of(tok, P.prompt_of(anyit["examples"], anyit["q"]["real"]))[:5], "sets": {}}
        fails, not_in_fmt, longest = 0, 0, (0, None)
        for s, its in items.items():
            lens, nwin, f_s = {}, 0, 0
            for it in its:
                log = []
                rows = P.rows_of(tok, it, blank, log)
                nwin += len(log)
                f_s += sum(x["fails"] for x in log)
                for r in rows:
                    if r["ids"][r["k"]] not in fset:
                        not_in_fmt += 1
                    if len(r["ids"]) > longest[0]:
                        longest = (len(r["ids"]), it["item"])
                for ver in P.VERSIONS:
                    L = sorted({r["n"] - r["k"] for r in rows if r["ver"] == ver})
                    lens[tuple(L)] = lens.get(tuple(L), 0) + 1
            fails += f_s
            rec["sets"][s] = {"windows": nwin, "span_failures": f_s, "span_token_counts": {",".join(map(str, k)): v for k, v in sorted(lens.items())}}
        rec["span_failures_total"] = fails
        rec["candidates_first_token_not_in_format_set"] = not_in_fmt
        rec["longest_row_tokens"], rec["longest_row_item"] = longest
        if tag in P.FIX_REGEX:
            tt = P.load_tokenizer(P.model_dir(tag), fix_regex=True)
            tf = P.load_tokenizer(P.model_dir(tag), fix_regex=False)
            dp = dr = n = 0
            for s, its in items.items():
                for it in its:
                    for ver in P.VERSIONS:
                        pr = P.prompt_of(it["examples"], it["q"][ver])
                        dp += P.ids_of(tt, pr) != P.ids_of(tf, pr)
                        for c in it["cands"]:
                            n += 1
                            dr += P.ids_of(tt, pr + " " + c + "\n\nQuestion:") != P.ids_of(tf, pr + " " + c + "\n\nQuestion:")
            rec["regex"] = {"prompts_differ": dp, "rows_differ": dr, "rows": n}
        rec["planted"] = planted(tok, anyit, blank)
        if tag in fmt_sets and fmt_sets[tag] != fs:
            rec["format_set_differs_from_frozen"] = True
            ok_all = False
        fmt_sets.setdefault(tag, fs)
        rec["seconds"] = round(time.time() - t0, 1)
        ok = fails == 0 and not_in_fmt == 0 and fbad == 0
        ok_all &= ok
        print(f"TOKCHECK {tag}: span failures {fails}, first tokens outside the format set {not_in_fmt}, blank {rec['blank_pieces']}, "
              f"format set {len(fs)}, longest row {longest[0]} ({longest[1]}), planted {rec['planted']}, regex {rec.get('regex')}: "
              f"{'PASS' if ok else 'FAIL'} ({rec['seconds']} s)", flush=True)
        R["tags"][tag] = rec
    pit = [t for t in R["tags"] if t in ("f18", "f24")]
    lla = [t for t in R["tags"] if t in ("l3b", "l31b")]
    R["planted_end_of_string_caught_for_pit"] = bool(pit) and all(R["tags"][t]["planted"]["end_of_string_blank_fails"] for t in pit)
    R["planted_no_space_caught_for_llama"] = bool(lla) and any(R["tags"][t]["planted"]["no_space_fails"] for t in lla)
    if len(tags) == len(P.MODELS):
        ok_all &= R["planted_end_of_string_caught_for_pit"] and R["planted_no_space_caught_for_llama"]
    R["verdict"] = "PASS" if ok_all else "FAIL"
    json.dump(R, open(out, "w"), indent=1)
    if not os.path.exists(fmt_path):
        json.dump(fmt_sets, open(fmt_path, "w"))
        print("FROZE", fmt_path, flush=True)
    print("TOKCHECK", R["verdict"], "planted PIT end-of-string caught:", R["planted_end_of_string_caught_for_pit"],
          "planted no-space caught (Llama):", R["planted_no_space_caught_for_llama"], flush=True)
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
