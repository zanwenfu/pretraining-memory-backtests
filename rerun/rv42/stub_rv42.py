"""Round rv42's stand-in for the free dry run (no model, no GPU): rv42_job.sbatch runs
    anvenv/bin/python code/rv42/stub_rv42.py <the real program> <its arguments>
for code/rv17/eval_one_start.py, code/train_adapter.py and code/rv42/club_probe_rv42.py, and gets outputs of the right shape at the
right paths. STUB_SCENARIO picks the behaviour (each tests one path of the job and its reader):
  pass        every gate passes (anchors copy rv28's stored first answers; answers parse; losses fall; scores well formed)
  repro_miss  seed 43's anchor differs in one answer (exit 10)
  noparse     a third of the answers do not parse (exit 12)
  nanloss     version 2's training loss is not finite (exit 11)
  crash       the program exits 1 on its first call (a technical failure, exit 1)
  samefail    Part C's plain pass differs from the cached one by 0.5 in log-probability (exit 9)
  lowmass     Part C's candidate mass is about 0.1 (the wording rule asks for the switch; the job still exits 0)
  lowmain     Part C's candidate mass is about 0.1 in the main wording and 0.8 in the fallback wording (the fallback pilot passes)
  pcfail      Part C's positive control puts the home club second (pool entry "no"; the job still exits 0)
Nothing here is ever run on a GPU or read as a result.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import sys

SC = os.environ.get("STUB_SCENARIO", "pass")
W = os.environ.get("STUB_W", ".")


def arg(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def jl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def eval_one_start(argv):
    if SC == "crash":
        sys.exit(1)
    prompts, out, lim, ad = arg(argv, "--prompts"), arg(argv, "--out"), arg(argv, "--limit"), arg(argv, "--adapter")
    rows = jl(prompts)[: int(lim) if lim else None]
    name = os.path.basename(out)
    res = []
    if "anchor" in name:
        seed = re.search(r"_s(4[234])$", ad.rstrip("/")).group(1)
        ref = json.load(open(os.path.join(W, "results_rv42_in", "rv28", "mn", f"known_real_s{seed}__test_known19_mask.json")))
        for i, r in enumerate(rows):
            raw = ref[i]["raw_output"]
            if SC == "repro_miss" and seed == "43" and i == 5:
                raw += " (different)"
            res.append({"sample_idx": i, "is_anon": True, "fixture_id": r["metadata"]["fixture_id"], "raw_output": raw})
    else:
        rnd = random.Random(name)
        for i, r in enumerate(rows):
            h, a = rnd.choice([(1, 1), (2, 1), (1, 0), (0, 1), (2, 0), (1, 2)])
            lab = "home_win" if h > a else "away_win" if a > h else "draw"
            raw = f"Prediction: {lab}\nScore: {h}-{a}\nReasoning: stand-in."
            if SC == "noparse" and i % 3 == 0:
                raw = "I cannot tell."
            res.append({"sample_idx": i, "is_anon": True, "fixture_id": r["metadata"]["fixture_id"], "raw_output": raw})
    json.dump(res, open(out, "w"), indent=1)
    print(f"wrote {out}: {len(res)} answers (stand-in)")


def train_adapter(argv):
    if SC == "crash":
        sys.exit(1)
    out, seed = arg(argv, "--out"), arg(argv, "--seed")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "adapter_model.safetensors"), "wb") as f:
        f.write(f"stand-in adapter seed {seed}".encode())
    loss = [1.2, 0.7, 0.5, 0.42, 0.4, 0.39]
    if SC == "nanloss":
        loss[-1] = float("nan")
    log = [{"loss": v, "step": 5 * (i + 1)} for i, v in enumerate(loss)] + [{"eval_loss": 0.45, "epoch": 3}]
    json.dump(log, open(os.path.join(out, "trainer_log.json"), "w"))
    print(f"saved {out} (stand-in)")


def club_probe(argv):
    if SC == "crash":
        sys.exit(1)
    plan, outd, tag = json.load(open(arg(argv, "--plan"))), arg(argv, "--out-dir"), arg(argv, "--tag")
    cands = json.load(open(arg(argv, "--cands")))
    split, path = arg(argv, "--split", "1"), arg(argv, "--path", "cached")
    for t in plan:
        for f in t["files"]:
            print(f"prefix mismatches: 0 ({os.path.basename(f)[:-6]}, stand-in)")
    print(f"SCORING ARITHMETIC float32 with TF32 products; SCORING PATH {path}{' split ' + split if path == 'cached' else ''}; TF32 True")
    for t in plan:
        for f in t["files"]:
            name = os.path.basename(f)[:-len(".jsonl")]
            out = os.path.join(outd, f"{tag}__{t['mode']}_{name}.json")
            if t["mode"] == "memcheck":
                print(f"MEMCHECK stand-in: peak 9000 MiB of 23028 MiB; bar 22000 MiB: under the bar")
                continue
            if os.path.exists(out):
                print("exists", out)
                continue
            rows = jl(f)[: t.get("limit")] if t.get("limit") else jl(f)
            recs = []
            for q in rows:
                c = cands[q["season"]]
                names = [x for x, _ in c]
                rnd = random.Random(q["qid"] + tag)
                truth = names.index(q["truth"])
                pick = truth if (rnd.random() < 0.3 or "venue" in q) else rnd.randrange(20)
                if SC == "pcfail" and "venue" in q:
                    pick = (truth + 1) % 20
                total = 0.1 if SC == "lowmass" or (SC == "lowmain" and q.get("wording") == "main" and "venue" not in q) else 0.8
                club_p = [(0.5 if i == pick else 0.5 / 19) * total for i in range(20)]
                lp = []
                for ci, (club, vs) in enumerate(c):
                    for j, v in enumerate(vs):
                        share = 0.7 if j == 0 else 0.3 / max(1, len(vs) - 1)
                        lp.append(math.log(club_p[ci] * (share if len(vs) > 1 else 1.0)))
                if t["mode"] == "score":
                    recs.append({"qid": q["qid"], "fixture_id": q["fixture_id"], "k": 300, "lp": lp})
                elif t["mode"] == "check":
                    plain = [v + (0.5 if SC == "samefail" else 1e-5) for v in lp]
                    recs.append({"qid": q["qid"], "fixture_id": q["fixture_id"], "cached": lp, "one": [v + 1e-6 for v in lp], "plain": plain})
                else:
                    recs.append({"qid": q["qid"], "fixture_id": q["fixture_id"], "raw": names[pick] + "\n"})
            json.dump(recs, open(out + ".part", "w"))
            os.replace(out + ".part", out)
            print(f"wrote {out}: {len(recs)} rows; TASK SECONDS {t['mode']} {name} 0.1")
    print("PEAK CARD MEMORY 9000 MiB (bar 22000 MiB) (stand-in)")


def main():
    prog, rest = sys.argv[1], sys.argv[2:]
    base = os.path.basename(prog)
    if base == "eval_one_start.py":
        eval_one_start(rest)
    elif base == "train_adapter.py":
        train_adapter(rest)
    elif base == "club_probe_rv42.py":
        club_probe(rest)
    else:
        raise SystemExit(f"stub: unknown program {prog}")


if __name__ == "__main__":
    main()
