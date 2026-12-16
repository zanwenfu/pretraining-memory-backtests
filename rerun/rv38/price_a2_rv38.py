"""Round rv38, amendment of Dec 8, 2026 (notes/amendment_rv38_scoring_dec8.md, items 5, 7 and 8): the rescore's time and limits, the
form-L arithmetic measurement's time, and the release rule before batch 1 at a cap of 32 and of 36. CPU arithmetic only (laptop,
nice -n 10). Forecasts only: the binding numbers come from the registered re-price (read_rv38_a2.py reprice --stage pilot --first-logs)
on the rescore's own logs, after it runs.

Inputs (read only): the first pilot's 14 training-task logs (cluster logs/rv38, laptop copy rerun/restore_dec7/rv38_pilot/logs/rv38),
their sacct elapsed times (notes/run_rv38_pilot.md, Jobs), their scoring-check logs (results_rv38_pilot/<tag>/probs_check/*.log), and
the Dec 8 confirmation's timing files (scorefix_rv38/confirm/<tag>/timing.json; laptop copy rerun/restore_dec7/rv38_scorefix/timing).

The batch forecast uses the registered machinery unchanged: read_rv38.py's cmd_reprice (--elapsed-from-log) on copies of the pilot's
logs in which only the T and SR scorer loops are scaled, and budget_rv38.py's release(), as the scoring fix's what-if tool did
(scorefix_rv38/code/reprice_whatif_rv38fix.py, md5 810304026b410e915b8c2f74214878f1; its synth() is repeated here). With every ratio 1
it must give the registered pilot re-price (B1 4.942, B2 6.159, B3 6.159, held 10.433; 24.90 RELEASE ALL), checked first.

    python price_a2_rv38.py --code-dir rerun/rv38 --logs rerun/restore_dec7/rv38_pilot/logs/rv38 \\
        --pilot-root rerun/restore_dec7/rv38_pilot/results_rv38_pilot --timing rerun/restore_dec7/rv38_scorefix/timing --out F.json
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import re
import sys
import tempfile
from pathlib import Path

TAGS = ("l3i", "q7i", "o7i", "mn")
ELAPSED = {"14151135_0": 505, "14151135_1": 554, "14151135_2": 1390, "14151139_0": 473, "14151139_1": 494, "14151139_2": 1254,
           "14151140_0": 497, "14151140_1": 467, "14151140_2": 538, "14151140_3": 1521, "14151141_0": 645, "14151141_1": 630,
           "14151141_2": 685, "14151141_3": 1709}  # sacct ElapsedRaw (notes/run_rv38_pilot.md, Jobs)
USED_NOW = 5.593  # rv38 GPU-hours used (sacct, 3:43 pm ET Dec 8: pilot 3.365 + fix tests and confirmation 2.228)
RV37, RV39 = 6.881, 1.073


def limit_seconds(r):
    return max(1200, math.ceil((1.3 * r + 600) / 60) * 60)


def hms(x):
    x = int(x)
    return f"{x // 3600}:{x % 3600 // 60:02d}:{x % 60:02d}"


def loops(logtext):
    """{test: seconds} of a scorer log's 'wrote ...__<test>.json: N prompts in Ns' lines."""
    return {m.group(1): int(m.group(2)) for m in re.finditer(r"__(test_all\d\d(?:_mask)?)\.json: \d+ prompts in (\d+)s", logtext)}


def section(x):
    P = x["probs_s"]
    A = [x["answer_s"][t] for t in ("test_all19", "test_all25")]
    return P + max(A) if x["slots"] == 1 else max(P, *A)


def synth(R, src_dir, out_dir, ratio_of, alone=()):
    """reprice_whatif_rv38fix.py's synth(): copies of the pilot's logs with the T and SR scorer loops scaled by ratio_of(tag, form)."""
    info = {}
    for f in sorted(Path(src_dir).glob("pr-rv38-pilot-*.out")):
        text = f.read_text(errors="replace")
        x = R.parse_task_log(text)
        if x is None:
            continue
        el = ELAPSED[x["job"]]
        r = ratio_of(x["tag"], x["form"])
        if r is None:
            new_text, el_new = text, el
        else:
            got = {}

            def scale_loop(m):
                n = round(int(m.group(3)) * r)
                got[m.group(2)] = n
                return f"{m.group(1)}{m.group(2)}.json: 40 prompts in {n}s"
            new_text = re.sub(r"^(wrote \S*/probs/\S*__)(test_all\d\d(?:_mask)?)\.json: 40 prompts in (\d+)s", scale_loop, text, flags=re.M)
            if set(got) != set(x["probs_loop"]):
                raise SystemExit(f"{f.name}: scaled loops differ from the parsed ones")
            P_new = x["probs_s"] - sum(x["probs_loop"].values()) + sum(got.values())
            new_text = re.sub(r"^PROBS SECONDS \d+", f"PROBS SECONDS {P_new}", new_text, flags=re.M)
            y = dict(x, probs_s=P_new)
            if (x["tag"], x["form"]) in alone and x["slots"] != 1:
                y["slots"] = 1
                new_text, k = re.subn(r"; SLOTS \d+;", "; SLOTS 1;", new_text)
                if k != 1:
                    raise SystemExit(f"{f.name}: {k} SLOTS fields")
            el_new = el - section(x) + section(y)
        new_text, n = re.subn(r"^JOB SECONDS \d+", f"JOB SECONDS {el_new}", new_text, flags=re.M)
        if n != 1:
            raise SystemExit(f"{f.name}: {n} JOB SECONDS lines")
        (Path(out_dir) / f.name).write_text(new_text)
        info[(x["tag"], x["form"])] = (el, el_new)
    return info


def forecast(R, src, ratio_of, alone=()):
    with tempfile.TemporaryDirectory() as d:
        synth(R, src, d, ratio_of, alone)
        with contextlib.redirect_stdout(io.StringIO()):
            rep = R.cmd_reprice(".", "pilot", d, str(Path(d) / "limits.tsv"), from_log=True, cut_file=str(Path(d) / "none"),
                                cont_file=str(Path(d) / "none"))
    m = re.search(r"--left (\S+) --last-tasks (\d+) --w44 (\S+) --w44-tasks (\d+) --t44 (\S+) --t44-tasks (\d+) --last-held (\S+) "
                  r"--w44-held (\S+) --t44-held (\S+)", rep["release_command"])
    return {"left": [float(v) for v in m.group(1).split(",")], "last_tasks": int(m.group(2)), "w44": float(m.group(3)),
            "w44_tasks": int(m.group(4)), "t44": float(m.group(5)), "t44_tasks": int(m.group(6)),
            "held": [float(m.group(7)), float(m.group(8)), float(m.group(9))], "limits": rep["limits"]}


def release(Bm, fc, used, cap):
    t = Bm.B.tally([f"1|pr-rv37-b2|COMPLETED|{round(RV37 * 3600)}|gres/gpu=1|2026-12-07T13:00:00",
                    f"2|pr-rv39-g0|COMPLETED|{round(RV39 * 3600)}|gres/gpu=1|2026-12-07T15:00:00",
                    f"3|pr-rv38-pilot|COMPLETED|{round(used * 3600)}|gres/gpu=1|2026-12-08T09:00:00"], [], {})
    old = Bm.CAP
    try:
        Bm.CAP = cap
        return Bm.release(t, fc["left"], fc["last_tasks"], fc["w44"], fc["w44_tasks"], fc["t44"], fc["t44_tasks"], tuple(fc["held"]))
    finally:
        Bm.CAP = old


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-dir", required=True)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--pilot-root", required=True)
    ap.add_argument("--timing", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.code_dir).resolve()))
    import read_rv38 as R
    import budget_rv38 as Bm
    out = {}
    tm = {t: json.load(open(Path(a.timing) / f"timing_{t}.json")) for t in TAGS}
    first = {}
    for f in sorted(Path(a.logs).glob("pr-rv38-pilot-*.out")):
        x = R.parse_task_log(f.read_text(errors="replace"))
        if x and x["form"] in ("T", "SR"):
            first[(x["tag"], x["form"])] = x
    # ---- 1. the rescore of the pilot's T and SR tasks, per task: fallback (one-at-a-time computed) and reuse ------------------------
    resc = {}
    for tag in TAGS:
        for form in ("T", "SR"):
            x = first[(tag, form)]
            el = ELAPSED[x["job"]]
            one_log = (Path(a.pilot_root) / tag / "probs_check" / f"one_{form}.log").read_text()
            full_log = (Path(a.pilot_root) / tag / "probs_check" / f"full_{form}.log").read_text()
            one_first, full_first = sum(loops(one_log).values()), sum(loops(full_log).values())
            pc_first = x["pilotcheck_s"]
            proc_over = (pc_first - one_first - full_first) / 2  # each check process's start, tokenizer and model load
            one_a1 = tm[tag][f"{form} one test_all19 seconds"] + tm[tag][f"{form} one test_all25_mask seconds"]
            full_a1 = tm[tag][f"{form} full test_all19 seconds"] + tm[tag][f"{form} full test_all25_mask seconds"]
            auto_a1 = sum(tm[tag][f"{form} auto {t} seconds"] for t in R.TESTS)
            P_over = x["probs_s"] - sum(x["probs_loop"].values())  # the scorer process's start, tokenizer and load
            A = max(x["answer_s"].values())
            other = el - (x["stage_s"] or 0) - x["train_s"] - section(x) - pc_first  # the job's own steps (md5 checks, reader calls)
            if form == "SR":  # the scorer alone (measured alone at the confirmation), the answers kept (checked only)
                P_new = P_over + auto_a1
                sec_new = P_new + 10
            else:  # the scorer beside two answer processes: the confirmation's alone time scaled by the pilot's contention
                contention = sum(x["probs_loop"].values()) / (tm[tag]["T registered16 batched test_all19_mask seconds_per_prompt (10)"] * 160)
                P_new = P_over + auto_a1 * max(1.0, contention)
                sec_new = max(P_new, A)
            pc_fallback = 2 * proc_over + one_a1 + full_a1
            pc_reuse = proc_over + full_a1 + 5  # the full pass only, plus the reuse check
            base = (x["stage_s"] or 0) + other + sec_new
            resc[f"{tag} {form}"] = {"fallback_s": round(base + pc_fallback), "reuse_s": round(base + pc_reuse),
                                     "parts": {"stage": x["stage_s"], "other": other, "scoring_and_answers": round(sec_new),
                                               "check_fallback": round(pc_fallback), "check_reuse": round(pc_reuse)}}
    out["rescore"] = resc
    out["rescore_hours"] = {"fallback": sum(v["fallback_s"] for v in resc.values()) / 3600,
                            "reuse": sum(v["reuse_s"] for v in resc.values()) / 3600,
                            "reuse_saves": sum(v["fallback_s"] - v["reuse_s"] for v in resc.values()) / 3600}
    out["sr_limits"] = {tag: hms(limit_seconds(resc[f"{tag} SR"]["fallback_s"])) for tag in TAGS}
    out["sr_limit_margin_s"] = {tag: limit_seconds(resc[f"{tag} SR"]["fallback_s"]) - resc[f"{tag} SR"]["fallback_s"] for tag in TAGS}
    out["rescore_held_hours"] = (3 * 1800 + 2400 + sum(limit_seconds(resc[f"{t} SR"]["fallback_s"]) for t in TAGS)) / 3600
    # ---- 2. the form-L arithmetic measurement (larith): per task ---------------------------------------------------------------
    la = {}
    for tag in TAGS:
        per_cand = (tm[tag]["T one test_all19 seconds"] + tm[tag]["T one test_all25_mask seconds"]) / (80 * 11)  # one at a time, a1
        load = tm[tag]["T load_seconds"]
        stage = max(first[(tag, f)]["stage_s"] for f in ("T", "SR"))
        s = stage + 30 + 2 * load + 160 * 3 * per_cand + 20 * 3 * per_cand / 1.5 + 20  # 2 python starts; L32 160 prompts; 16-bit 20
        la[tag] = {"estimate_s": round(s), "if_16bit_rescored_s": round(s + 160 * 3 * per_cand / 1.5)}
    out["larith"] = la
    out["larith_hours"] = sum(v["estimate_s"] for v in la.values()) / 3600
    out["larith_hours_worst"] = sum(v["if_16bit_rescored_s"] for v in la.values()) / 3600
    # ---- 3. the batches, re-priced (registered machinery), and the release rule at 32 and 36 -----------------------------------------
    with contextlib.redirect_stdout(io.StringIO()):
        base = forecast(R, a.logs, lambda t, f: None)
    ok = ([round(v, 3) for v in base["left"]] == [4.942, 6.159, 6.159] and abs(base["held"][0] - 10.433) < 1e-3)
    lab, nd = release(Bm, base, 3.365, 32.0)
    ok = ok and lab == "RELEASE ALL" and abs(nd - 24.899) < 0.005
    print(f"KNOWN ANSWER (every ratio 1, 3.365 used): left {base['left']}, held {base['held'][0]}, {lab} {nd:.2f}: {'PASS' if ok else 'FAIL'}")
    if not ok:
        return 1
    reg16 = lambda t, f: tm[t][f"{f} registered16 batched test_all19_mask seconds_per_prompt (10)"]
    a1pp = lambda t, f: tm[t][f"{f} auto test_all19_mask seconds"] / 40
    pil = lambda t, f: first[(t, f)]["probs_loop"]["test_all19_mask"] / 40
    meas = {}
    caut = {}
    for t in TAGS:
        meas[(t, "T")] = caut[(t, "T")] = a1pp(t, "T") / reg16(t, "T")  # same card, same prompts
        meas[(t, "SR")] = a1pp(t, "SR") / (reg16(t, "SR") if t == "mn" else pil(t, "SR"))  # alone at a1 against the pilot's loop
        caut[(t, "SR")] = a1pp(t, "SR") / reg16(t, "SR")  # the same-card ratio applied to the pilot's slower shared-card loops
    alone = {(t, "SR") for t in ("l3i", "q7i", "o7i")}
    fc = {"measured": forecast(R, a.logs, lambda t, f: meas.get((t, f)), alone),
          "cautious": forecast(R, a.logs, lambda t, f: caut.get((t, f)), alone)}
    out["ratios"] = {"measured": {f"{k[0]} {k[1]}": round(v, 3) for k, v in meas.items()},
                     "cautious": {f"{k[0]} {k[1]}": round(v, 3) for k, v in caut.items()}}
    out["forecasts"] = {k: {kk: vv for kk, vv in v.items() if kk != "limits"} for k, v in fc.items()}
    out["batch1_limits"] = {k: v["limits"] for k, v in fc.items()}
    scen = {"reuse": USED_NOW + out["rescore_hours"]["reuse"] + out["larith_hours"],
            "fallback": USED_NOW + out["rescore_hours"]["fallback"] + out["larith_hours"],
            "reuse, larith worst": USED_NOW + out["rescore_hours"]["reuse"] + out["larith_hours_worst"]}
    out["used_before_b1"] = scen
    rel = {}
    for fname, f in fc.items():
        for sname, used in scen.items():
            for cap in (32.0, 36.0):
                lab, nd = release(Bm, f, used, cap)
                rel[f"{fname} | {sname} ({used:.2f} used) | cap {cap:.0f}"] = f"{lab}, {nd:.2f}"
        # the used-before-batch-1 thresholds of each label, at each cap
        for cap in (32.0, 36.0):
            th = {}
            for lab_want in ("RELEASE ALL", "RELEASE WITHOUT W SEED 44"):
                lo, hi = 0.0, 32.0
                for _ in range(60):
                    mid = (lo + hi) / 2
                    lab, _ = release(Bm, f, mid, cap)
                    order = ["RELEASE ALL", "RELEASE WITHOUT W SEED 44", "RELEASE WITHOUT W AND T SEED 44", "NOT RELEASED FOR BUDGET"]
                    if order.index(lab) <= order.index(lab_want):
                        lo = mid
                    else:
                        hi = mid
                th[lab_want] = round(lo, 3)
            rel[f"{fname} | cap {cap:.0f} | largest use before batch 1 that still gives"] = th
    out["release"] = rel
    for k, v in out.items():
        print(k, json.dumps(v, indent=None, default=str)[:1500])
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
