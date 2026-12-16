"""Round rv42's reader (notes/predictions_rv42_names_hidden.md, "Checks and stop rules"): the gates the job enforces, without torch.
Runs with the analysis environment (numpy not needed). Every check raises or exits non-zero explicitly (never assert).

Part B
  answers FILE PROMPTS N              N answers, in the prompts' order (sample_idx 0..N-1, the same fixture ids), every raw_output a string
  reproduce NEW REF K                 the first K raw answers equal REF's character for character ("REPRODUCE same raw output on k of K")
  samehead A B K                      the first K raw answers of A and B are equal (batch 1 against the pilot; a flag)
  parse [--flag F] [--terminal T] [--season-gap G] FILES   the share of answers the paper's parser reads as a result and a score, per file
                                      and per season; exit 1 below T% overall, or if the two seasons differ by more than G points
  losses TRAINER_LOG                  finite training and evaluation losses, the training loss falling
  dist-b DIR [--json F]               per answer file: the most written score and result against the true ones; flags: one score for more
                                      than 60% of a file's answers, or one result for more than 85%
Part C (DIR = the task's output folder; PR = data/prompts_rv42)
  cfiles DIR TAG TASK WORD PR         every expected output exists, complete, in the question files' order, with one finite value per
                                      candidate answer of its season
  same DIR TAG                        the pilot's two scoring checks: cached against plain (same scoring) and cached against one at a time
                                      (batching): every candidate's log-probability within 0.10, every normalised club probability within
                                      0.02, and (batching) no top-1 change where the lead exceeds 0.02
  mass DIR TAG WORD [--batch]         the candidate-mass rule: every pilot file's mean mass at least 0.5 ("WORDING PASS", else exit 1)
  pc DIR TAG                          the positive control's top-1 accuracy (home club) at least 0.5 ("POOL ENTRY yes", else exit 1)
  greedy DIR TAG PR                   greedy format: at least 80% of answers a listed variant, and at least 80% of those equal to the top-1
  dist-c DIR TAG PR [--json F]        per score file: top-1 clubs against the true clubs; flag: one club top-1 for more than 25% of a file
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


class Refused(Exception):
    pass


def need(ok, msg):
    if not ok:
        raise Refused(msg)


def jl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def parse_answer(raw):
    from parsing import parse_output  # the study's src/parsing.py, unchanged (code/rv42/parsing.py)
    p = parse_output(raw.replace("\\_", "_").replace("**", ""))
    res = p.text_label.value if p.text_label else None
    score = (p.home_goals, p.away_goals) if p.home_goals is not None else None
    return res, score


# ------------------------------------------------------------------------------------------------------------------------- Part B
def cmd_answers(f, prompts, n):
    a, pr = load(f), jl(prompts)
    n = int(n)
    need(isinstance(a, list) and len(a) == n, f"{f}: {len(a) if isinstance(a, list) else 'not a list'} answers, not {n}")
    for i, (x, r) in enumerate(zip(a, pr)):
        need(x.get("sample_idx", i) == i, f"{f}: row {i} has sample_idx {x.get('sample_idx')}")
        need(x.get("fixture_id") == r["metadata"]["fixture_id"], f"{f}: row {i} fixture {x.get('fixture_id')} is not {r['metadata']['fixture_id']}")
        need(isinstance(x.get("raw_output"), str), f"{f}: row {i} has no raw_output")
    print(f"ANSWERS OK {os.path.basename(f)}: {n} rows in order")
    return 0


def cmd_reproduce(new, ref, k):
    a, b = load(new), load(ref)
    k = int(k)
    need(len(a) >= k and len(b) >= k, f"reproduce: {len(a)} new and {len(b)} stored answers, need {k}")
    same = sum(x["raw_output"] == y["raw_output"] and x.get("fixture_id") == y.get("fixture_id") for x, y in zip(a[:k], b[:k]))
    print(f"REPRODUCE same raw output on {same} of {k} ({os.path.basename(new)} against {ref})")
    return 0 if same == k else 1


def cmd_samehead(a, b, k):
    x, y = load(a), load(b)
    k = int(k)
    same = sum(p["raw_output"] == q["raw_output"] for p, q in zip(x[:k], y[:k]))
    print(f"SAMEHEAD {os.path.basename(a)}: {same} of {k} equal to the pilot's")
    return 0 if same == k and len(x) >= k and len(y) >= k else 1


def season_of(name):
    m = re.search(r"test_(?:known|rest)(19|25)_mask", name)
    need(m is not None, f"no season in {name}")
    return m.group(1)


def cmd_parse(args):
    flag, term, gap, files = 95.0, 80.0, None, []
    i = 0
    while i < len(args):
        if args[i] in ("--flag", "--terminal", "--season-gap"):
            v = float(args[i + 1])
            flag, term, gap = (v, term, gap) if args[i] == "--flag" else (flag, v, gap) if args[i] == "--terminal" else (flag, term, v)
            i += 2
        else:
            files.append(args[i])
            i += 1
    need(files, "parse: no files")
    tot, ok, by = 0, 0, {"19": [0, 0], "25": [0, 0]}
    for f in files:
        a = load(f)
        k = sum(all(v is not None for v in parse_answer(x["raw_output"])) for x in a)
        s = season_of(os.path.basename(f))
        by[s][0] += k
        by[s][1] += len(a)
        tot += len(a)
        ok += k
        print(f"PARSE {os.path.basename(f)}: {k} of {len(a)} ({100 * k / max(1, len(a)):.1f}%)")
    rate = 100 * ok / tot
    rs = {s: 100 * v[0] / v[1] for s, v in by.items() if v[1]}
    bad = rate < term or (gap is not None and len(rs) == 2 and abs(rs["19"] - rs["25"]) > gap)
    print(f"PARSE ALL {ok} of {tot} ({rate:.1f}%); by season {', '.join(f'{s}: {v:.1f}%' for s, v in rs.items())}"
          f"{'; FLAG under ' + str(flag) + '%' if rate < flag else ''}: {'TERMINAL' if bad else 'PASS'}")
    return 1 if bad else 0


def cmd_losses(log):
    h = load(log)
    tr = [x["loss"] for x in h if "loss" in x]
    ev = [x["eval_loss"] for x in h if "eval_loss" in x]
    ok = bool(tr) and bool(ev) and all(math.isfinite(float(v)) for v in tr + ev) and float(tr[-1]) < float(tr[0])
    print(f"LOSSES {log}: training {tr[0] if tr else None} -> {tr[-1] if tr else None} ({len(tr)} logged), evaluation {ev}: "
          f"{'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def cmd_dist_b(d, out=None):
    rep, flag = {}, False
    for f in sorted(Path(d).glob("*__test_*_mask.json")):
        a = load(f)
        name = f.name.split("__", 1)[1][:-len(".json")]
        prompts = Path(os.environ.get("RV42_PR", "data/prompts_rv42")) / "b" / f"{name}.jsonl"
        truth = {r["metadata"]["fixture_id"]: r["metadata"] for r in jl(prompts)}
        res, sc = Counter(), Counter()
        tres, tsc = Counter(), Counter()
        for x in a:
            r, s = parse_answer(x["raw_output"])
            res[r] += 1
            sc[s] += 1
            md = truth[x["fixture_id"]]
            tres[md["result"]] += 1
            tsc[tuple(int(v) for v in md["score"].split("-"))] += 1
        n = len(a)
        top_s, top_r = sc.most_common(1)[0], res.most_common(1)[0]
        fl = top_s[1] > 0.6 * n or top_r[1] > 0.85 * n
        flag |= fl
        rep[f.name] = {"n": n, "top_score": [str(top_s[0]), top_s[1]], "top_result": [str(top_r[0]), top_r[1]],
                       "results": {str(k): v for k, v in res.items()}, "true_results": dict(tres),
                       "true_top_score": [str(tsc.most_common(1)[0][0]), tsc.most_common(1)[0][1]], "flag": fl}
        print(f"DIST {f.name}: n {n}; most written score {top_s[0]} x{top_s[1]}; results {dict(res)}; true results {dict(tres)}"
              f"{'; FLAG' if fl else ''}")
    if out:
        with open(out, "w") as fh:
            json.dump(rep, fh, indent=1)
    return 1 if flag else 0


# ------------------------------------------------------------------------------------------------------------------------- Part C
def cands_of(pr):
    return load(os.path.join(pr, "c", "candidates.json"))


def flat(cands):
    return [(i, v) for i, (_, vs) in enumerate(cands) for v in vs]


def norm(lp, cands):
    p = [0.0] * len(cands)
    for (ci, _), v in zip(flat(cands), lp):
        p[ci] += math.exp(v)
    m = sum(p)
    return [x / m for x in p], m


def expected(tag, task, word, pr):
    """[(output name, question file, n)] for the task (rv42_job.sbatch's plan)."""
    files = [f"c_{s}_{w}_{word}" for s in ("19", "25") for w in ("A", "B")]
    if task == "batch":
        return [(f"{tag}__score_{f}.json", f"{pr}/c/{f}.jsonl", 380) for f in files]
    out = [(f"{tag}__score_{f}.json", f"{pr}/c/{f}.jsonl", 20) for f in files] + [(f"{tag}__score_c_pc.json", f"{pr}/c/c_pc.jsonl", 40)]
    out += [(f"{tag}__check_{f}.json", f"{pr}/c/{f}.jsonl", 2) for f in files]
    out += [(f"{tag}__gen_{f}.json", f"{pr}/c/{f}.jsonl", 20) for f in files] + [(f"{tag}__gen_c_pc.json", f"{pr}/c/c_pc.jsonl", 40)]
    return out


def cmd_cfiles(d, tag, task, word, pr):
    cands = cands_of(pr)
    for name, qf, n in expected(tag, task, word, pr):
        f = os.path.join(d, name)
        need(os.path.exists(f), f"missing output {name}")
        rows, qs = load(f), jl(qf)[:n]
        need(len(rows) == n, f"{name}: {len(rows)} rows, not {n}")
        for r, q in zip(rows, qs):
            need(r["qid"] == q["qid"] and r["fixture_id"] == q["fixture_id"], f"{name}: row {r['qid']} out of order")
            nc = len(flat(cands[q["season"]]))
            for key in ("lp", "cached", "one", "plain"):
                if key in r:
                    need(len(r[key]) == nc and all(math.isfinite(v) for v in r[key]), f"{name} {r['qid']}: {key} has {len(r[key])} values or a non-finite one")
            if "/gen_" in name or "__gen_" in name:
                need(isinstance(r.get("raw"), str), f"{name} {r['qid']}: no greedy text")
    print(f"CFILES OK {tag} {task}: {len(expected(tag, task, word, pr))} outputs complete and in order")
    return 0


def cmd_same(d, tag):
    pr = os.environ.get("RV42_PR", "data/prompts_rv42")
    cands = cands_of(pr)
    worst = {"same_lp": 0.0, "same_p": 0.0, "batch_lp": 0.0, "batch_p": 0.0}
    top_change = 0
    for f in sorted(Path(d).glob(f"{tag}__check_*.json")):
        season = "2019-20" if "_19_" in f.name else "2025-26"
        for r in load(f):
            c = cands[season]
            pc, _ = norm(r["cached"], c)
            pp, _ = norm(r["plain"], c)
            po, _ = norm(r["one"], c)
            worst["same_lp"] = max(worst["same_lp"], max(abs(x - y) for x, y in zip(r["cached"], r["plain"])))
            worst["same_p"] = max(worst["same_p"], max(abs(x - y) for x, y in zip(pc, pp)))
            worst["batch_lp"] = max(worst["batch_lp"], max(abs(x - y) for x, y in zip(r["cached"], r["one"])))
            worst["batch_p"] = max(worst["batch_p"], max(abs(x - y) for x, y in zip(pc, po)))
            sc = sorted(pc, reverse=True)
            if max(range(len(pc)), key=pc.__getitem__) != max(range(len(po)), key=po.__getitem__) and sc[0] - sc[1] > 0.02:
                top_change += 1
    same_ok = worst["same_lp"] <= 0.10 and worst["same_p"] <= 0.02
    batch_ok = worst["batch_lp"] <= 0.10 and worst["batch_p"] <= 0.02 and top_change == 0
    print(f"SAME SCORING {'PASS' if same_ok else 'FAIL'} ({tag}): cached against plain, largest log-probability difference "
          f"{worst['same_lp']:.4f} (limit 0.10), largest club-probability difference {worst['same_p']:.4f} (limit 0.02)")
    print(f"BATCHING {'PASS' if batch_ok else 'FAIL'} ({tag}): cached against one at a time, {worst['batch_lp']:.4f} and {worst['batch_p']:.4f}; "
          f"top-1 changes with a lead above 0.02: {top_change}")
    return 0 if same_ok and batch_ok else 1


def cmd_mass(d, tag, word, batch=False):
    pr = os.environ.get("RV42_PR", "data/prompts_rv42")
    cands = cands_of(pr)
    low = []
    for s in ("19", "25"):
        for w in ("A", "B"):
            f = Path(d) / f"{tag}__score_c_{s}_{w}_{word}.json"
            ms = [norm(r["lp"], cands["2019-20" if s == "19" else "2025-26"])[1] for r in load(f)]
            m = sum(ms) / len(ms)
            print(f"MASS {f.name}: mean candidate mass {m:.3f} over {len(ms)} questions")
            if m < 0.5:
                low.append(f"{f.name} {m:.3f}")
    if batch:
        print(f"MASS (batch) {'FLAG ' + str(low) if low else 'every file at least 0.5'}")
    else:
        print(f"WORDING {'PASS' if not low else 'SWITCH'} ({tag}, wording {word}){': ' + '; '.join(low) if low else ''}")
    return 1 if low else 0


def cmd_pc(d, tag):
    pr = os.environ.get("RV42_PR", "data/prompts_rv42")
    cands, qs = cands_of(pr)["2019-20"], {q["qid"]: q for q in jl(os.path.join(pr, "c", "c_pc.jsonl"))}
    names = [c for c, _ in cands]
    rows = load(Path(d) / f"{tag}__score_c_pc.json")
    hit = sum(names[max(range(20), key=norm(r["lp"], cands)[0].__getitem__)] == qs[r["qid"]]["truth"] for r in rows)
    acc = hit / len(rows)
    print(f"POSITIVE CONTROL ({tag}): top-1 is the home club on {hit} of {len(rows)} ({acc:.3f}; required 0.5): POOL ENTRY {'yes' if acc >= 0.5 else 'no'}")
    return 0 if acc >= 0.5 else 1


def cmd_greedy(d, tag, pr):
    cands = cands_of(pr)
    inl = agree = tot = 0
    for f in sorted(Path(d).glob(f"{tag}__gen_*.json")):
        sf = Path(d) / f.name.replace("__gen_", "__score_")
        top = {}
        for r in load(sf):
            season = "2019-20" if ("_19_" in sf.name or "c_pc" in sf.name) else "2025-26"
            p, _ = norm(r["lp"], cands[season])
            top[r["qid"]] = max(range(20), key=p.__getitem__)
        for r in load(f):
            season = "2019-20" if ("_19_" in f.name or "c_pc" in f.name) else "2025-26"
            t = r["raw"].split("\n", 1)[0].strip()
            t = t[:-1].strip() if t.endswith(".") else t
            ci = next((i for i, v in flat(cands[season]) if v == t), None)
            tot += 1
            if ci is not None:
                inl += 1
                agree += ci == top.get(r["qid"])
    a, b = inl / max(1, tot), agree / max(1, inl)
    ok = a >= 0.8 and b >= 0.8
    print(f"GREEDY FORMAT ({tag}): {inl} of {tot} in the list ({a:.2f}), {agree} of those equal to the top-1 ({b:.2f}): {'PASS' if ok else 'FLAG'}")
    return 0 if ok else 1


def cmd_dist_c(d, tag, pr, out=None):
    cands = cands_of(pr)
    rep, flag = {}, False
    for f in sorted(Path(d).glob(f"{tag}__score_*.json")):
        season = "2019-20" if ("_19_" in f.name or "c_pc" in f.name) else "2025-26"
        names = [c for c, _ in cands[season]]
        qf = f.name.split("__score_", 1)[1][:-len(".json")]
        truth = {q["qid"]: q["truth"] for q in jl(os.path.join(pr, "c", qf + ".jsonl"))}
        tops = Counter()
        hits = 0
        rows = load(f)
        for r in rows:
            p, _ = norm(r["lp"], cands[season])
            t = names[max(range(20), key=p.__getitem__)]
            tops[t] += 1
            hits += t == truth[r["qid"]]
        n = len(rows)
        fl = tops.most_common(1)[0][1] > 0.25 * n
        flag |= fl
        rep[f.name] = {"n": n, "top1_counts": dict(tops), "top1_correct": hits, "flag": fl}
        print(f"DIST {f.name}: n {n}; top-1 clubs {tops.most_common(4)}; top-1 correct {hits}{'; FLAG' if fl else ''}")
    if out:
        with open(out, "w") as fh:
            json.dump(rep, fh, indent=1)
    return 1 if flag else 0


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    js = None
    if "--json" in rest:
        i = rest.index("--json")
        js = rest[i + 1]
        rest = rest[:i] + rest[i + 2:]
    try:
        if cmd == "answers":
            return cmd_answers(*rest[:3])
        if cmd == "reproduce":
            return cmd_reproduce(*rest[:3])
        if cmd == "samehead":
            return cmd_samehead(*rest[:3])
        if cmd == "parse":
            return cmd_parse(rest)
        if cmd == "losses":
            return cmd_losses(rest[0])
        if cmd == "dist-b":
            return cmd_dist_b(rest[0], js)
        if cmd == "cfiles":
            return cmd_cfiles(*rest[:5])
        if cmd == "same":
            return cmd_same(*rest[:2])
        if cmd == "mass":
            return cmd_mass(rest[0], rest[1], rest[2], "--batch" in rest)
        if cmd == "pc":
            return cmd_pc(*rest[:2])
        if cmd == "greedy":
            return cmd_greedy(*rest[:3])
        if cmd == "dist-c":
            return cmd_dist_c(rest[0], rest[1], rest[2], js)
    except (Refused, OSError, KeyError, ValueError, json.JSONDecodeError) as e:
        print(f"READ FAILED ({cmd}): {type(e).__name__}: {e}")
        return 1
    print(f"unknown command {cmd}")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
