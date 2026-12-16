"""Round rv43's GPU-hour guard (notes/predictions_rv43_names_hidden_repeat.md, "The guard"). A copy of rerun/rv42/budget_rv42.py (md5
7e6fd9b5e68ae94fadb97343d2e5a06d); changed only what must change: the round ("pr-rv43-"), its cap (4,
the owner's Dec 11 yes), its tasks and cut order, and the football sum (rv38's allotment and the earnings stage's 20 are no longer held:
RUN_STATE.md, Dec 10; rv44's 2 and rv45's football share of 4.834 are held instead, the owner's Dec 11 caps). It imports the shared guard
code/budget_dec7.py (md5 d47a47cc5426f024797e85148a68f34f, checked before use, never changed) for its time and GPU-count functions and
its reservation tally.

Before every submission, from the cluster's own accounting, read in the safe order (squeue FIRST, then sacct, so a job that ends
between the two reads is counted twice, never missed):
  1. the round: rv43 used + rv43 held at full limits + the new jobs' full limits <= 4;
  2. the football 80: every "pr-" GPU job used + held (any round) + every reservation in the shared ledger + 6.834 held for rv44 (2)
     and rv45's football share (4.834) + the new jobs <= 80.
Round jobs are named "pr-rv43-*"; CPU jobs ("pr-rv43stub-*", every name holding "stub", and any job without a GPU) count zero.

    python budget_rv43.py --new-hours H        exit 0 if both sums fit, 1 if not
    python budget_rv43.py --release LIMITS.tsv the release rule before a batch: RELEASE ALL, RELEASE WITHOUT <cuts>, or NOT RELEASED FOR
                                               BUDGET (exit 0, 0, 1); refuses (exit 3) while squeue lists any "pr-rv43-" job
    python budget_rv43.py --self-test          made-up rows with cases that must refuse; raises on any failure
LIMITS.tsv: one line per task of the batch to release, "B <batch> <job> <hh:mm:ss> [raised-counted]" (logs/rv43/limits_rv43.tsv), for
example "B b3 s44 0:25:00". Cut order (registration, "Release rule"): B b3 s44. Never cut: B b1 (both jobs), B b2 (both jobs), B b3 s42
and s43. Every check raises explicitly (never assert).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = "/usr/project/xtmp/zf93/parser-rescue-dec7"
BASE_MD5 = "d47a47cc5426f024797e85148a68f34f"
CAP, FOOTBALL, HELD_FOR_OTHERS = 4.0, 80.0, 2.0 + 4.834
ROUND = "pr-rv43-"
CUT_ORDER = [("B", "b3", "s44")]
NEVER_CUT = {("B", "b1", "a"), ("B", "b1", "b"), ("B", "b2", "a"), ("B", "b2", "b"), ("B", "b3", "s42"), ("B", "b3", "s43")}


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
    if not name.startswith("pr-") or "stub" in name:
        return None
    return "rv43" if name.startswith(ROUND) else "other"


def tally(sq_rows, sa_rows, ledger):
    """squeue rows 'id|name|state|limit|tres|submit' (read first) and sacct rows 'id|name|state|elapsed|alloctres|submit'."""
    used = {"rv43": 0.0, "other": 0.0}
    held = {"rv43": 0.0, "other": 0.0}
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
    res = B.tally(sa_rows, sq_rows, ledger)["reservation_left"]  # rounds rv37-rv39 (shared ledger); rv43 holds none
    return {"used": used, "held": held, "reserved_others": float(sum(res.values()))}


def sums(t, new):
    own = t["used"]["rv43"] + t["held"]["rv43"] + new
    foot = sum(t["used"].values()) + sum(t["held"].values()) + t["reserved_others"] + HELD_FOR_OTHERS + new
    return {"round_sum": own, "cap": CAP, "football_sum": foot, "fits": own <= CAP + 1e-9 and foot <= FOOTBALL + 1e-9}


def read_limits(path):
    out = []
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        p = line.split()
        need(len(p) in (4, 5) and p[0] == "B" and p[1] in ("b1", "b2", "b3"), f"limits line not understood: {line!r}")
        need(len(p) == 4 or p[4] == "raised-counted", f"limits line not understood: {line!r}")
        need(len(p) == 4 or (p[0], p[1], p[2]) in NEVER_CUT, f"raised-counted on a task that is not counted: {line!r}")
        out.append(((p[0], p[1], p[2]), B.hours(p[3])))
    return out


def release(t, tasks):
    """(label, cuts, sum) for the batch's tasks at their full limits, cutting in the registered order until both sums fit."""
    keep = dict(tasks)
    cuts = []
    for c in [None] + CUT_ORDER:
        if c is not None:
            if c not in keep:
                continue
            del keep[c]
            cuts.append(c)
        s = sums(t, sum(keep.values()))
        if s["fits"]:
            lab = "RELEASE ALL" if not cuts else "RELEASE WITHOUT " + ", ".join(" ".join(x) for x in cuts)
            return lab, cuts, s
    need(all(k in keep for k in NEVER_CUT if k in dict(tasks)), "a never-cut task was cut")
    return "NOT RELEASED FOR BUDGET", cuts, sums(t, sum(keep.values()))


def round_jobs_listed(rows):
    out = []
    for x in rows:
        if not x.strip():
            continue
        p = x.split("|")
        need(len(p) >= 3 and p[1].strip(), f"squeue row not understood: {x!r}")
        if p[1].startswith(ROUND):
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

    # football so far: rv37 6.881 + rv38 29.163 + rv39 1.073 + rv42 4.330 = 41.447 (RUN_STATE.md); plus one rv43 pilot hour
    sa = ["1|pr-rv37-b2|COMPLETED|24772|gres/gpu=1|2026-12-07T13:00:00", "2|pr-rv39-g0|COMPLETED|3863|gres/gpu=1|2026-12-07T15:00:00",
          "3|pr-rv38-b1|COMPLETED|104987|gres/gpu=1|2026-12-08T19:00:00", "4|pr-rv42-b2|COMPLETED|15588|gres/gpu=1|2026-12-09T23:00:00",
          "5|pr-rv43-p1|COMPLETED|3600|gres/gpu=1|2026-12-11T09:00:00", "6|pr-rv43stub-dry|COMPLETED|99999|cpu=4,mem=16G|2026-12-11T01:00:00",
          "7|fin-rv40-pilot-mn|COMPLETED|36000|gres/gpu=1|2026-12-08T23:00:00", "8|oc-s2-hr|COMPLETED|36000|gres/gpu=1|2026-12-11T01:00:00",
          "9|pr-rv43-fetch|COMPLETED|9999|cpu=8,mem=8G|2026-12-11T01:00:00"]
    t = tally([], sa, {})
    if abs(t["used"]["rv43"] - 1.0) > 1e-9 or abs(t["used"]["other"] - (24772 + 3863 + 104987 + 15588) / 3600) > 1e-9:
        bad.append(f"used: {t['used']} (rv43 1.0; others 41.447; stub, CPU-only, fin-rv40 and other projects' jobs count zero)")
    # 1. the round cap: 1.0 used; a new 3.0 fits, 3.01 does not
    if not sums(t, 3.0)["fits"] or sums(t, 3.01)["fits"]:
        bad.append(f"round cap: {sums(t, 3.0)} / {sums(t, 3.01)}")
    # 2. the football 80: 41.447 + 1 + 6.834 = 49.28; others' use of 30 more makes a new 1.0 refuse (80.28) though the round sum is 2.0
    f0 = sums(t, 0.0)["football_sum"]
    if abs(f0 - (41.447 + 1 + 6.834)) > 0.01:
        bad.append(f"football sum {f0:.3f}, not 49.28")
    t2 = tally([], sa + ["10|pr-rv45-b1|COMPLETED|108000|gres/gpu=1|2026-12-12T10:00:00"], {})
    if sums(t2, 1.0)["fits"] or sums(t2, 1.0)["round_sum"] > CAP:
        bad.append(f"football 80 through others' use: {sums(t2, 1.0)}")
    if not (sums(t2, 1.0)["football_sum"] - HELD_FOR_OTHERS <= FOOTBALL):
        bad.append("the 6.834 held for rv44 and rv45 is not what makes the football case refuse")
    # 3. a job ending between the reads is counted twice (held at its full limit and used)
    sq = ["11|pr-rv43-b1a|RUNNING|0:27:00|gres/gpu:rtx_pro_6000:1|2026-12-11T11:00:00"]
    t4 = tally(sq, sa + ["11|pr-rv43-b1a|COMPLETED|1200|gres/gpu=1|2026-12-11T11:00:00"], {})
    if abs(t4["used"]["rv43"] + t4["held"]["rv43"] - (1.0 + 1200 / 3600 + 27 / 60)) > 1e-9:
        bad.append(f"a job between the reads: {t4['used']['rv43']} + {t4['held']['rv43']}")
    # 4. an unreadable row is refused, never skipped
    refuses(lambda: tally(["12 pr-rv43-b1a RUNNING"], [], {}), "an squeue row without its fields")
    refuses(lambda: tally([], ["13|pr-rv43-b1a|COMPLETED|abc|gres/gpu=1|x"], {}), "an sacct row without elapsed seconds")
    # 5. the limits file
    import tempfile
    d = Path(tempfile.mkdtemp())
    (d / "ok.tsv").write_text("B b3 s42 0:25:00\nB b3 s44 0:25:00\nB b2 a 1:10:00 raised-counted\n")
    if [k for k, _ in read_limits(d / "ok.tsv")] != [("B", "b3", "s42"), ("B", "b3", "s44"), ("B", "b2", "a")]:
        bad.append("limits file not read")
    (d / "bad1.tsv").write_text("C batch mn - 0:25:00\n")
    refuses(lambda: read_limits(d / "bad1.tsv"), "a limits line of another round")
    (d / "bad2.tsv").write_text("B b3 s44 0:40:00 raised-counted\n")
    refuses(lambda: read_limits(d / "bad2.tsv"), "raised-counted on the one task that can be cut")
    # 6. the release rule: pilots used 0.65; B1 + B2 at full limits (2 x 0:27 + 2 x 0:59) = 2.87 -> 3.52 fits; then B3 at 3 x 0:25 = 1.25
    #    after B1 + B2 used 1.94: 0.65 + 1.94 + 1.25 = 3.84 fits; with B2 used 2.3 (over its expected): 4.2 -> seed 44 is cut (3.78)
    tu = tally([], ["5|pr-rv43-p|COMPLETED|2340|gres/gpu=1|2026-12-11T09:00:00"], {})
    b12 = [(("B", "b1", "a"), 27 / 60), (("B", "b1", "b"), 27 / 60), (("B", "b2", "a"), 59 / 60), (("B", "b2", "b"), 59 / 60)]
    lab, _, s = release(tu, b12)
    if lab != "RELEASE ALL" or abs(s["round_sum"] - (0.65 + 2 * 27 / 60 + 2 * 59 / 60)) > 1e-6:
        bad.append(f"release of B1 + B2: {lab} {s}")
    b3 = [(("B", "b3", f"s{x}"), 25 / 60) for x in (42, 43, 44)]
    t5 = tally([], ["5|pr-rv43-p|COMPLETED|2340|gres/gpu=1|2026-12-11T09:00:00", "6|pr-rv43-b|COMPLETED|6984|gres/gpu=1|2026-12-11T10:00:00"], {})
    lab2, _, _ = release(t5, b3)
    t6 = tally([], ["5|pr-rv43-p|COMPLETED|2340|gres/gpu=1|2026-12-11T09:00:00", "6|pr-rv43-b|COMPLETED|8280|gres/gpu=1|2026-12-11T10:00:00"], {})
    lab3, cuts3, s3 = release(t6, b3)
    if lab2 != "RELEASE ALL" or lab3 != "RELEASE WITHOUT B b3 s44" or not s3["fits"]:
        bad.append(f"release of B3: {lab2} / {lab3} {s3}")
    lab4, cuts4, _ = release(t6, [(k, v * 3) for k, v in b3])
    if lab4 != "NOT RELEASED FOR BUDGET" or any(c in NEVER_CUT for c in cuts4):
        bad.append(f"release beyond the cap: {lab4} {cuts4}")
    # 7. the release waits while a round job is listed
    rows = ["1_0|pr-rv43-b2a|PENDING|0:59:00", "2|pr-rv43stub-dry|RUNNING", "3|fin-rv40-x|RUNNING", "4|pr-rv44-p|RUNNING"]
    if round_jobs_listed(rows) != ["1_0|pr-rv43-b2a|PENDING|0:59:00"]:
        bad.append(f"round jobs listed: {round_jobs_listed(rows)}")
    if bad:
        raise SystemExit(f"budget_rv43 SELF-TEST FAILS: {bad}")
    print(f"budget_rv43 SELF-TEST PASSES (budget_dec7.py {BASE_MD5}; this file {hashlib.md5(Path(__file__).read_bytes()).hexdigest()}): "
          "used by kind (stub, CPU-only, fin-rv40 and other projects' jobs zero); round cap 4 (3.0 fits, 3.01 refused); the football 80 "
          "refused through others' use and the 6.834 held for rv44 and rv45; a job between the reads counted twice; unreadable rows refused; "
          "limits lines of another round and raised-counted on a cuttable task refused; B1 + B2 released at full limits; B3 released, or "
          "without seed 44 when B2 ran over; never a counted task cut; the release waits while a pr-rv43- job is listed")


def main():
    argv = sys.argv[1:]
    if "--self-test" in argv:
        self_test()
        return 0
    try:
        ledger_p = os.path.join(W, "budget_dec7_ledger.json")
        ledger = json.load(open(ledger_p)) if os.path.exists(ledger_p) else {"reservations": {}}
        if "--release" in argv:
            lim = argv[argv.index("--release") + 1]
            sq, sa = read_cluster()
            listed = round_jobs_listed(sq)
            if listed:
                print(f"REFUSED: the release waits until squeue lists no {ROUND}* job ({len(listed)} listed, e.g. {listed[0]})")
                return 3
            t = tally(sq, sa, ledger)
            lab, cuts, s = release(t, read_limits(lim))
            print(f"used {t['used']}, held {t['held']}; {lab}: round {s['round_sum']:.2f} of 4, football {s['football_sum']:.2f} of 80")
            return 1 if lab.startswith("NOT") else 0
        new = float(argv[argv.index("--new-hours") + 1])
        sq, sa = read_cluster()
        t = tally(sq, sa, ledger)
        s = sums(t, new)
        print(f"GPU-hours used {json.dumps({k: round(v, 3) for k, v in t['used'].items()})}, held {json.dumps({k: round(v, 3) for k, v in t['held'].items()})}; "
              f"rv43: {s['round_sum']:.2f} of 4; football: {s['football_sum']:.2f} of 80 (6.834 held for rv44 and rv45, others' reservations "
              f"{t['reserved_others']:.2f}): {'FITS' if s['fits'] else 'REFUSED'}")
        return 0 if s["fits"] else 1
    except (Refused, subprocess.CalledProcessError, OSError, ValueError, IndexError) as e:
        print(f"REFUSED: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
