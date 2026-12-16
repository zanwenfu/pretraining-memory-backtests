"""Round rv46's GPU-hour guard (notes/predictions_rv46_skill_forecaster.md, "Budget, guard and release rule"; owner's yes of Sun Dec 13,
2026, read at 10:09 pm ET: rv46 up to 20 GPU-hours from the football 80, free cluster). A copy of rerun/rv43/budget_rv43.py (md5
e4e85439f65cc557d3fed7c08d5c5116) with only what must change, each marked "rv46 change":
  1. the round "pr-rv46-", its cap 20;
  2. the football sum holds rv45's football share, 0.953 GPU-hours (rv45 finished: 6.119 used, finance's 5.166 first; its jobs were
     named "fin-rv45-", so sacct's "pr-" rows never show them), and nothing for rv44 (finished; its "pr-rv44-" jobs are in sacct);
  3. the inflation-forecaster round rv47 has its own finance allotment: its jobs ("fin-rv47-") are never counted here (review M2);
     the self-test proves it, and also that the shared guard's round_of() returns None for them;
  4. rv38's release rule (review M1): before a batch, used + held + the batches left at their restated prices, the LAST of them counted
     at the larger of its restated limits and 1.3 x its price + 0:10:00 per task, must fit both sums; else cut OLMo-2-7B's seed 44,
     then Qwen2.5-7B's seed 44 (each a task of batch 3); the knowing models' seeds are never cut; if still over, NOT RELEASED FOR
     BUDGET and the owner gets one report;
  5. --status prints the used GPU-hours by kind (the registration takes "football used" from this printout at the stamp, review M2);
  6. (draft 2, second review B2) --check-retry FILE STAGE TAG TASK: the retry file logs/rv46/retry_rv46.tsv holds well-formed lines
     "<stage> <tag> <task> <hh:mm:ss>", at most one per task; prints the task's retry limit in hours (or "none"), refuses otherwise.
It imports the shared guard code/budget_dec7.py (md5 d47a47cc5426f024797e85148a68f34f, checked, never changed) for its time and
GPU-count functions and its reservation tally. It reads the cluster in the safe order (squeue FIRST, then sacct): a job that ends
between the two reads is counted twice, never missed. An unreadable row is refused, never skipped.

Before every submission, both sums:
  round:     rv46 used + rv46 held at full limits + the new jobs' full limits <= 20
  football:  every "pr-" GPU job used + held (any round) + the shared ledger's reservations + 0.953 (rv45) + the new jobs <= 80
CPU jobs (no GPU), every name holding "stub", and any name not starting "pr-" (fin-rv40-, fin-rv45-, fin-rv47-, other projects)
count zero.

    python budget_rv46.py --new-hours H                 exit 0 if both sums fit, 1 if not
    python budget_rv46.py --status                      used and held by kind (the printout of record at the stamp)
    python budget_rv46.py --release PRICES.tsv          the release rule: RELEASE ALL, RELEASE WITHOUT <cuts>, or NOT RELEASED FOR
                                                        BUDGET (exit 0, 0, 1); refuses (exit 3) while squeue lists any pr-rv46- job
    python budget_rv46.py --check-retry FILE STAGE TAG TASK   the retry line of one task (exit 0 with its hours or "none", 1 if refused)
    python budget_rv46.py --self-test                   made-up rows with cases that must refuse; raises on any failure
PRICES.tsv (written by read_rv46.py reprice): one line per task of the batches LEFT, "<stage> <tag> <price hours> <limit hh:mm:ss>",
for example "b3 o7i 1.08 1:25:00". The last stage in the file is the one counted at its held limits.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = "/usr/project/xtmp/zf93/parser-rescue-dec7"
BASE_MD5 = "d47a47cc5426f024797e85148a68f34f"
CAP, FOOTBALL = 20.0, 80.0                        # rv46 change 1
RV45_FOOTBALL_SHARE = 0.953                       # rv46 change 2 (RUN_STATE.md, Dec 13: rv45 6.119 = finance 5.166 + football 0.953)
HELD_FOR_OTHERS = RV45_FOOTBALL_SHARE
ROUND = "pr-rv46-"
STAGES = ("b1", "b2", "b3", "noline")
CUT_ORDER = [("b3", "o7i"), ("b3", "q7i")]        # rv46 change 4
NEVER_CUT_TAGS = ("l3i", "mn")
LAST_FACTOR, STAGING_H = 1.3, 10 / 60


class Refused(Exception):
    pass


def need(ok, msg):
    if not ok:
        raise Refused(msg)


def base():
    for cand in (HERE.parent / "budget_dec7.py", HERE.parent.parent / "budget_dec7.py", Path(W) / "code" / "budget_dec7.py"):
        if cand.exists():
            need(hashlib.md5(cand.read_bytes()).hexdigest() == BASE_MD5, f"{cand} is not the shared guard (md5 {BASE_MD5})")
            sys.path.insert(0, str(cand.parent))
            import budget_dec7 as B
            return B
    raise Refused("budget_dec7.py not found")


B = base()


def kind(name):
    name = name.strip()
    if not name.startswith("pr-") or "stub" in name:   # fin-rv47-, fin-rv45-, fin-rv40- and other projects: never football
        return None
    return "rv46" if name.startswith(ROUND) else "other"


def tally(sq_rows, sa_rows, ledger):
    """squeue rows 'id|name|state|limit|tres|submit' (read first) and sacct rows 'id|name|state|elapsed|alloctres|submit'."""
    used = {"rv46": 0.0, "other": 0.0}
    held = {"rv46": 0.0, "other": 0.0}
    for x in sq_rows:
        if not x.strip():
            continue
        p = x.split("|")
        need(len(p) >= 6 and p[1].strip(), f"squeue row not understood: {x!r}")
        k = kind(p[1])
        if k:
            held[k] += B.hours(p[3]) * B.gpus_req(p[4])
    for x in sa_rows:
        if not x.strip():
            continue
        p = x.split("|")
        need(len(p) >= 6 and p[1].strip(), f"sacct row not understood: {x!r}")
        k = kind(p[1])
        if k is None or p[2].split()[0] in ("PENDING", "RUNNING", "REQUEUED", "SUSPENDED", "REQUEUE_HOLD", "RESIZING"):
            continue
        need(p[3].strip().isdigit(), f"sacct row without elapsed seconds: {x!r}")
        used[k] += int(p[3]) * B.gpus_alloc(p[4]) / 3600
    res = B.tally(sa_rows, sq_rows, ledger)["reservation_left"]  # rounds rv37-rv39 (shared ledger); rv46 holds none
    return {"used": used, "held": held, "reserved_others": float(sum(res.values()))}


def sums(t, new):
    own = t["used"]["rv46"] + t["held"]["rv46"] + new
    foot = sum(t["used"].values()) + sum(t["held"].values()) + t["reserved_others"] + HELD_FOR_OTHERS + new
    return {"round_sum": own, "cap": CAP, "football_sum": foot, "fits": own <= CAP + 1e-9 and foot <= FOOTBALL + 1e-9}


def hms_h(s):
    return B.hours(s)


def read_prices(path):
    """[(stage, tag, price_h, limit_h)], stages in file order; the last stage is counted at its held limits."""
    out = []
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        p = line.split()
        need(len(p) == 4 and p[0] in STAGES and p[1] in ("l3i", "mn", "q7i", "o7i"), f"prices line not understood: {line!r}")
        pr = float(p[2])
        need(math.isfinite(pr) and pr > 0, f"price not understood: {line!r}")
        out.append((p[0], p[1], pr, hms_h(p[3])))
    need(out, "no prices")
    stages = []
    for s, *_ in out:
        if s not in stages:
            stages.append(s)
    need(stages == sorted(stages, key=STAGES.index), "stages out of order")
    need(len({(s, g) for s, g, _, _ in out}) == len(out), "a task twice")
    return out


def need_hours(rows):
    """The batches left: every stage but the last at its restated prices; the last at max(its restated limits, 1.3 x price + 0:10:00
    per task)."""
    stages = []
    for s, *_ in rows:
        if s not in stages:
            stages.append(s)
    last = stages[-1]
    early = sum(pr for s, _, pr, _ in rows if s != last)
    lr = [(pr, lim) for s, _, pr, lim in rows if s == last]
    held = max(sum(lim for _, lim in lr), LAST_FACTOR * sum(pr for pr, _ in lr) + STAGING_H * len(lr))
    return early + held, early, held


def release(t, rows):
    """(label, cuts, need, sums): cut in the registered order until both sums fit."""
    keep = list(rows)
    cuts = []
    for c in [None] + CUT_ORDER:
        if c is not None:
            if not any((s, g) == c for s, g, _, _ in keep):
                continue
            keep = [x for x in keep if (x[0], x[1]) != c]
            cuts.append(c)
        n, _, _ = need_hours(keep)
        s = sums(t, n)
        if s["fits"]:
            lab = "RELEASE ALL" if not cuts else "RELEASE WITHOUT " + " AND ".join(f"{g} {st}" for st, g in cuts)
            return lab, cuts, n, s
    need(all(g not in NEVER_CUT_TAGS for _, g in cuts), "a knowing model's seed was cut")
    n, _, _ = need_hours(keep)
    return "NOT RELEASED FOR BUDGET", cuts, n, sums(t, n)


RETRY_RE = r"^(pilot|b1|b2|b3|noline) (l3i|mn|q7i|o7i) (train|scoreanchor|trainanchor|noline) [0-9]+:[0-9]{2}:[0-9]{2}$"


def retry_limit(path, stage, tag, task):
    """The one retry line of a task in the retry file (hours), or None; refuses a malformed line or two lines for one task."""
    import re
    lines = [x for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []
    seen = {}
    for x in lines:
        need(re.match(RETRY_RE, x) is not None, f"retry line not understood: {x!r}")
        k = tuple(x.split()[:3])
        need(k not in seen, f"two retry lines for {' '.join(k)}")
        seen[k] = B.hours(x.split()[3])
    return seen.get((stage, tag, task))


def round_jobs_listed(rows):
    out = []
    for x in rows:
        if not x.strip():
            continue
        p = x.split("|")
        need(len(p) >= 3 and p[1].strip(), f"squeue row not understood: {x!r}")
        if p[1].strip().startswith(ROUND):
            out.append(x)
    return out


def read_cluster():
    sq = subprocess.run(["squeue", "-u", "zf93", "-r", "-h", "-o", "%i|%j|%T|%l|%b|%V"], capture_output=True, text=True, check=True).stdout.splitlines()
    sa = subprocess.run(["sacct", "-u", "zf93", "-n", "-P", "-X", "-S", B.SINCE, "-o", "JobID,JobName%80,State,ElapsedRaw,AllocTRES%120,Submit"],
                        capture_output=True, text=True, check=True).stdout.splitlines()
    return sq, sa


def self_test():
    bad = []

    def refuses(f, name):
        try:
            f()
            bad.append(f"not refused: {name}")
        except Refused:
            pass

    # football used so far by kind; fin-rv45-, fin-rv47-, fin-rv40-, stub, CPU-only and other projects' jobs count zero
    sa = ["1|pr-rv37-b2|COMPLETED|24772|gres/gpu=1|2026-12-07T13:00:00", "2|pr-rv38-b1|COMPLETED|104987|gres/gpu=1|2026-12-08T19:00:00",
          "3|pr-rv43-b1a|COMPLETED|3600|gres/gpu=1|2026-12-11T09:00:00", "4|pr-rv44-p|COMPLETED|1800|gres/gpu=1|2026-12-11T09:00:00",
          "5|fin-rv45-b1-mn|COMPLETED|36000|gres/gpu=1|2026-12-13T01:00:00", "6|fin-rv47-pilot-l3b|COMPLETED|36000|gres/gpu=1|2026-12-14T01:00:00",
          "7|fin-rv40-pilot-mn|COMPLETED|36000|gres/gpu=1|2026-12-08T23:00:00", "8|oc-s2-hr|COMPLETED|36000|gres/gpu=1|2026-12-11T01:00:00",
          "9|pr-rv46stub-dry|COMPLETED|99999|cpu=4,mem=16G|2026-12-14T01:00:00", "10|pr-rv46-cpu|COMPLETED|9999|cpu=8,mem=8G|2026-12-14T01:00:00",
          "11|pr-rv46-pilot-l3i|COMPLETED|3600|gres/gpu=1|2026-12-14T02:00:00"]
    t = tally([], sa, {})
    other = (24772 + 104987 + 3600 + 1800) / 3600
    if abs(t["used"]["rv46"] - 1.0) > 1e-9 or abs(t["used"]["other"] - other) > 1e-9:
        bad.append(f"used: {t['used']} (rv46 1.0; others {other:.3f}; fin-rv45-, fin-rv47-, fin-rv40-, stub, CPU-only, other projects zero)")
    # rv47 (fin-rv47-) and rv45 (fin-rv45-) never count, here or in the shared guard
    if kind("fin-rv47-pilot-l3b") is not None or B.round_of("fin-rv47-pilot-l3b") is not None or B.round_of("fin-rv45-b1-mn") is not None:
        bad.append("an rv47 or rv45 job is counted as football")
    t47 = tally(["20|fin-rv47-b1|RUNNING|5:00:00|gres/gpu:a5000:1|2026-12-14T03:00:00"],
                sa + ["21|fin-rv47-b2|COMPLETED|72000|gres/gpu=1|2026-12-14T03:00:00"], {})
    if abs(sums(t47, 0)["football_sum"] - sums(t, 0)["football_sum"]) > 1e-12:
        bad.append("rv47 rows changed the football sum")
    # 1. the round cap 20: 1.0 used; a new 19.0 fits, 19.01 does not
    if not sums(t, 19.0)["fits"] or sums(t, 19.01)["fits"]:
        bad.append(f"round cap: {sums(t, 19.0)} / {sums(t, 19.01)}")
    # 2. the football 80, with rv45's 0.953 held: a round that fits its own cap is refused through others' use
    f0 = sums(t, 0.0)["football_sum"]
    if abs(f0 - (other + 1.0 + 0.953)) > 1e-9:
        bad.append(f"football sum {f0:.3f}, not {other + 1.953:.3f}")
    big = tally([], sa + ["12|pr-rv43-b2|COMPLETED|126000|gres/gpu=1|2026-12-12T10:00:00"], {})  # +35 GPU-hours elsewhere
    s = sums(big, 6.0)
    if s["fits"] or s["round_sum"] > CAP:
        bad.append(f"football 80 through others' use: {s}")
    if not (s["football_sum"] - HELD_FOR_OTHERS <= FOOTBALL < s["football_sum"]):
        bad.append("the 0.953 held for rv45 is not what makes the football case refuse")
    room = FOOTBALL - sums(big, 0.0)["football_sum"]  # the football room left in the big case, under the round's own room
    if not (0 < room < 19.0) or not sums(big, room - 1e-6)["fits"] or sums(big, room + 1e-6)["fits"]:
        bad.append(f"the football edge: room {room:.3f}")
    # 3. a job ending between the reads is counted twice (held at its full limit and used)
    sq = ["13|pr-rv46-b1-l3i|RUNNING|1:14:00|gres/gpu:a5000:1|2026-12-14T11:00:00"]
    t4 = tally(sq, sa + ["13|pr-rv46-b1-l3i|COMPLETED|1200|gres/gpu=1|2026-12-14T11:00:00"], {})
    if abs(t4["used"]["rv46"] + t4["held"]["rv46"] - (1.0 + 1200 / 3600 + 74 / 60)) > 1e-9:
        bad.append(f"a job between the reads: {t4['used']['rv46']} + {t4['held']['rv46']}")
    # 4. unreadable rows are refused, never skipped
    refuses(lambda: tally(["12 pr-rv46-b1 RUNNING"], [], {}), "an squeue row without its fields")
    refuses(lambda: tally([], ["13|pr-rv46-b1|COMPLETED|abc|gres/gpu=1|x"], {}), "an sacct row without elapsed seconds")
    # 5. the release rule (review M1): the design's numbers. Pilot used 1.17; B1 4.00 (4 tasks), B2 4.53, B3 4.53 at 1.1 x rv38's
    #    times. rv38's rule: 1.17 + 4.00 + 4.53 + max(limits, 1.3 x 4.53 + 4 x 0:10:00 = 6.556) = 16.26 <= 20: RELEASE ALL. The rule
    #    as the design first wrote it (every batch at full limits: 5.94 + 6.62 + 6.62) gives 20.35 and would cut a control seed.
    import tempfile
    d = Path(tempfile.mkdtemp())
    per = {"l3i": 0.92, "q7i": 0.91, "o7i": 0.95, "mn": 1.25}  # rv38 b1 times x 1.1, hours (sum 4.03)
    per2 = {"l3i": 1.05, "q7i": 1.03, "o7i": 1.06, "mn": 1.39}  # rv38 b2 times x 1.1 (sum 4.53)
    lim = lambda h: f"{int(h)}:{int(round((h - int(h)) * 60)):02d}:00"
    lines = [f"b1 {g} {per[g]} {lim(1.3 * per[g] + 1 / 6 + 0.01)}" for g in per] + \
            [f"b2 {g} {per2[g]} {lim(1.3 * per2[g] + 1 / 6 + 0.01)}" for g in per2] + \
            [f"b3 {g} {per2[g]} {lim(1.3 * per2[g] + 1 / 6 + 0.01)}" for g in per2]
    (d / "p.tsv").write_text("\n".join(lines) + "\n")
    rows = read_prices(d / "p.tsv")
    tp = tally([], ["30|pr-rv46-pilot|COMPLETED|4212|gres/gpu=1|2026-12-14T03:00:00"], {})  # 1.17 used
    lab, cuts, n, s = release(tp, rows)
    if lab != "RELEASE ALL" or not 15.5 < s["round_sum"] < 17.0:
        bad.append(f"release before batch 1: {lab} {s['round_sum']:.2f}")
    full = 1.17 + sum(h for *_, h in rows)
    if full <= CAP:
        bad.append(f"every batch at full limits should exceed the cap here ({full:.2f})")
    # an over-run pilot (a re-pilot): each cut's boundary, worked out from need_hours() and checked on both sides of it
    n_all = need_hours(rows)[0]
    n_o = need_hours([x for x in rows if (x[0], x[1]) != ("b3", "o7i")])[0]
    n_oq = need_hours([x for x in rows if (x[0], x[1]) not in (("b3", "o7i"), ("b3", "q7i"))])[0]
    if not (n_oq < n_o < n_all):
        bad.append(f"cuts do not lower the need: {n_all:.3f} {n_o:.3f} {n_oq:.3f}")
    for used_h, want in ((CAP - n_all - 0.01, "RELEASE ALL"), (CAP - n_all + 0.01, "RELEASE WITHOUT o7i b3"),
                         (CAP - n_o + 0.01, "RELEASE WITHOUT o7i b3 AND q7i b3"), (CAP - n_oq + 0.01, "NOT RELEASED FOR BUDGET")):
        tu = tally([], [f"30|pr-rv46-pilot|COMPLETED|{round(used_h * 3600)}|gres/gpu=1|2026-12-14T03:00:00"], {})
        lab, cuts, n, s = release(tu, rows)
        if lab != want or any(g in NEVER_CUT_TAGS for _, g in cuts):
            bad.append(f"release after {used_h:.2f} used: {lab} (want {want}) {s['round_sum']:.2f}")

    def bad_file(text):
        (d / "x.tsv").write_text(text)
        return read_prices(d / "x.tsv")
    refuses(lambda: bad_file("b4 l3i 1.0 1:00:00\n"), "a prices line of another stage")
    refuses(lambda: bad_file("b2 l3i 1.0 1:00:00\nb1 l3i 1.0 1:00:00\n"), "stages out of order")
    refuses(lambda: bad_file("b1 l3i 1.0 1:00:00\nb1 l3i 1.0 1:00:00\n"), "a task twice")
    refuses(lambda: bad_file("b1 xx 1.0 1:00:00\n"), "an unknown model")
    # 6. the release waits while a round job is listed (stub and other rounds' jobs do not block)
    rws = ["1_0|pr-rv46-b2-mn|PENDING|1:48:00", "2|pr-rv46stub-dry|RUNNING", "3|fin-rv47-x|RUNNING", "4|pr-rv43-p|RUNNING"]
    if round_jobs_listed(rws) != ["1_0|pr-rv46-b2-mn|PENDING|1:48:00"]:
        bad.append(f"round jobs listed: {round_jobs_listed(rws)}")
    # 6b. the retry file (draft 2, B2): one line per task, well formed; a second line for a task, or a malformed one, refused
    (d / "r.tsv").write_text("b2 mn train 2:35:00\npilot o7i train 1:05:00\n")
    if abs(retry_limit(d / "r.tsv", "b2", "mn", "train") - (2 + 35 / 60)) > 1e-9 or retry_limit(d / "r.tsv", "b2", "l3i", "train") is not None:
        bad.append("retry limit not read")
    if retry_limit(d / "none.tsv", "b2", "mn", "train") is not None:
        bad.append("an absent retry file should give no limit")
    for txt, name in (("b2 mn train 2:35:00\nb2 mn train 3:00:00\n", "two lines for one task"), ("b2 mn train 2:35\n", "a limit without seconds"),
                      ("b2 mn retry 2:35:00\n", "an unknown task"), ("b5 mn train 2:35:00\n", "an unknown stage")):
        (d / "r2.tsv").write_text(txt)
        refuses(lambda: retry_limit(d / "r2.tsv", "b2", "mn", "train"), name)
    # 7. the reads: squeue before sacct, sacct with -X and -S at the shared start (2026-12-07)
    src = Path(__file__).read_text()
    body = src[src.index("def read_cluster"):src.index("def self_test")]
    if not (body.index('"squeue"') < body.index('"sacct"') and '"-X"' in body and '"-S", B.SINCE' in body and B.SINCE.startswith("2026-12-07")):
        bad.append("read order or sacct options")
    if bad:
        raise SystemExit(f"budget_rv46 SELF-TEST FAILS: {bad}")
    print(f"budget_rv46 SELF-TEST PASSES (budget_dec7.py {BASE_MD5}; this file {hashlib.md5(Path(__file__).read_bytes()).hexdigest()}): "
          "used by kind (fin-rv45-, fin-rv47-, fin-rv40-, stub, CPU-only and other projects' jobs zero; rv47 rows leave the football sum "
          "unchanged; the shared guard's round_of() is None for them); cap 20 (19.0 fits, 19.01 refused); the football 80 refused through "
          "others' use with rv45's 0.953 held; a job between the reads counted twice; unreadable rows refused; the release rule (rv38's: "
          "the last batch at its held limits) releases all at the design's prices where full limits everywhere would pass 20, cuts o7i "
          "then q7i seed 44 after an over-run pilot, never a knowing seed, and refuses past both cuts; bad price files refused; the "
          "release waits while a pr-rv46- job is listed; the retry file (one line per task; malformed or doubled lines refused); squeue read "
          "before sacct")


def main():
    argv = sys.argv[1:]
    if "--self-test" in argv:
        self_test()
        return 0
    if "--check-retry" in argv:
        try:
            i = argv.index("--check-retry")
            h = retry_limit(argv[i + 1], argv[i + 2], argv[i + 3], argv[i + 4])
            print("none" if h is None else f"{h:.6f}")
            return 0
        except (Refused, IndexError, ValueError) as e:
            print(f"REFUSED: {e}")
            return 1
    try:
        ledger_p = os.path.join(W, "budget_dec7_ledger.json")
        ledger = json.load(open(ledger_p)) if os.path.exists(ledger_p) else {"reservations": {}}
        sq, sa = read_cluster()
        if "--release" in argv:
            listed = round_jobs_listed(sq)
            if listed:
                print(f"REFUSED: the release waits until squeue lists no {ROUND}* job ({len(listed)} listed, e.g. {listed[0]})")
                return 3
            t = tally(sq, sa, ledger)
            lab, cuts, n, s = release(t, read_prices(argv[argv.index("--release") + 1]))
            print(f"used {json.dumps({k: round(v, 3) for k, v in t['used'].items()})}, held {json.dumps({k: round(v, 3) for k, v in t['held'].items()})}; "
                  f"batches left {n:.2f}; {lab}: round {s['round_sum']:.2f} of 20, football {s['football_sum']:.2f} of 80")
            return 1 if lab.startswith("NOT") else 0
        t = tally(sq, sa, ledger)
        if "--status" in argv:
            s = sums(t, 0.0)
            print(f"STATUS used {json.dumps({k: round(v, 3) for k, v in t['used'].items()})}, held {json.dumps({k: round(v, 3) for k, v in t['held'].items()})}, "
                  f"others' reservations {t['reserved_others']:.3f}, rv45's football share {RV45_FOOTBALL_SHARE}; rv46 {s['round_sum']:.3f} of 20; "
                  f"football {s['football_sum']:.3f} of 80")
            return 0
        new = float(argv[argv.index("--new-hours") + 1])
        s = sums(t, new)
        print(f"GPU-hours used {json.dumps({k: round(v, 3) for k, v in t['used'].items()})}, held {json.dumps({k: round(v, 3) for k, v in t['held'].items()})}; "
              f"rv46: {s['round_sum']:.2f} of 20; football: {s['football_sum']:.2f} of 80 (rv45's 0.953 held, others' reservations "
              f"{t['reserved_others']:.2f}): {'FITS' if s['fits'] else 'REFUSED'}")
        return 0 if s["fits"] else 1
    except (Refused, subprocess.CalledProcessError, OSError, ValueError, IndexError) as e:
        print(f"REFUSED: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
