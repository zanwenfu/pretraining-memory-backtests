"""Round rv42's GPU-hour guard (notes/predictions_rv42_names_hidden.md, "The guard"). It imports the shared guard code/budget_dec7.py
(md5 d47a47cc5426f024797e85148a68f34f, checked before use, never changed) for its time and GPU-count functions and its reservation
tally, and sums this round's jobs itself (the shared guard knows only rounds rv37-rv39; review minor 6).

Before every submission, from the cluster's own accounting, read in the safe order (squeue FIRST, then sacct, so a job that ends
between the two reads is counted twice, never missed):
  1. the round: rv42 used + rv42 held at full limits + the new jobs' full limits <= 10 (the owner's cap, Dec 8, 10:27 pm ET);
  2. the football 80: every "pr-" job used + held (any round), + every reservation another round holds in the shared ledger,
     + rv38's unspent allotment (its cap, read from logs/rv38/cap_rv38.txt and refused unless it is 36, minus rv38's used and held,
     at least 0), + the earnings form stage's 20 (held, as rv38's guard holds it), + the new jobs <= 80.
Round jobs are named "pr-rv42-*"; the CPU dry runs "pr-rv42stub-*" count zero (as every name holding "stub"); the finance probe's
"fin-rv40-*" jobs are not "pr-" jobs and count only against their own 20.

    python budget_rv42.py --new-hours H                  exit 0 if both sums fit, 1 if not
    python budget_rv42.py --release LIMITS.tsv           the release rule after both pilots are read: prints RELEASE ALL,
                                                         RELEASE WITHOUT <cuts>, or NOT RELEASED FOR BUDGET (exit 0, 0, 1); refuses
                                                         (exit 3) while squeue lists any "pr-rv42-" job
    python budget_rv42.py --self-test                    made-up rows with cases that must refuse; raises on any failure
LIMITS.tsv: one line per remaining batch task, "<part> <task> <tag> <seed|-> <hh:mm:ss> [raised-counted]" (logs/rv42/limits_rv42.tsv).
Cut order (registration, Release rule): C batch ms; C batch mi; B b2 seed 44; B b2 seed 43; C batch o7b. Never cut: B b1 (all three
seeds), C batch l31b, l3b, mn and q7b. Every check raises explicitly (never assert).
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
CAP, FOOTBALL, EARNINGS, RV38_CAP = 10.0, 80.0, 20.0, 36.0
ROUND = "pr-rv42-"
CUT_ORDER = [("C", "batch", "ms", "-"), ("C", "batch", "mi", "-"), ("B", "b2", "mni", "44"), ("B", "b2", "mni", "43"), ("C", "batch", "o7b", "-")]
NEVER_CUT = {("B", "b1", "mni", s) for s in ("42", "43", "44")} | {("C", "batch", t, "-") for t in ("l31b", "l3b", "mn", "q7b")}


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
    if name.startswith(ROUND):
        return "rv42"
    if name.startswith("pr-rv38-"):
        return "rv38"
    return "other"


def rv38_cap(path):
    p = Path(path)
    need(p.exists(), f"{p} does not exist (rv38's cap file; the owner's 36 of Dec 8)")
    lines = [x for x in p.read_text().splitlines() if x.strip()]
    need(len(lines) == 1, f"{p}: {len(lines)} lines")
    v = lines[0].split("\t")[0].strip()
    need(v in ("36", "36.0"), f"{p}: rv38's cap is {v!r}, not the owner's 36; refused until the registration is updated")
    return RV38_CAP


def tally(sq_rows, sa_rows, ledger, cap38=RV38_CAP):
    """squeue rows 'id|name|state|limit|tres|submit' (read first) and sacct rows 'id|name|state|elapsed|alloctres|submit'."""
    used = {"rv42": 0.0, "rv38": 0.0, "other": 0.0}
    held = {"rv42": 0.0, "rv38": 0.0, "other": 0.0}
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
    res = B.tally(sa_rows, sq_rows, ledger)["reservation_left"]  # rounds rv37-rv39 (shared ledger); rv42 holds none
    return {"used": used, "held": held, "reserved_others": float(sum(res.values())), "rv38_cap": cap38}


def sums(t, new):
    own = t["used"]["rv42"] + t["held"]["rv42"] + new
    rv38_left = max(0.0, t["rv38_cap"] - t["used"]["rv38"] - t["held"]["rv38"])
    foot = sum(t["used"].values()) + sum(t["held"].values()) + t["reserved_others"] + rv38_left + EARNINGS + new
    return {"round_sum": own, "cap": CAP, "football_sum": foot, "rv38_unspent": rv38_left, "fits": own <= CAP + 1e-9 and foot <= FOOTBALL + 1e-9}


def read_limits(path):
    out = []
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        p = line.split()
        need(len(p) in (5, 6) and p[0] in ("B", "C"), f"limits line not understood: {line!r}")
        out.append(((p[0], p[1], p[2], p[3]), B.hours(p[4])))
    return out


def release(t, tasks):
    """(label, cuts, sum) for the remaining batch tasks at their full limits, cutting in the registered order until both sums fit."""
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

    sa = ["1|pr-rv37-b2|COMPLETED|24772|gres/gpu=1|2026-12-07T13:00:00", "2|pr-rv39-g0|COMPLETED|3863|gres/gpu=1|2026-12-07T15:00:00",
          "3|pr-rv38-b1|COMPLETED|72000|gres/gpu=1|2026-12-08T19:00:00", "4|pr-rv42-p1|COMPLETED|3600|gres/gpu=1|2026-12-09T09:00:00",
          "5|pr-rv42stub-dry|COMPLETED|99999|cpu=4,mem=16G|2026-12-09T01:00:00", "6|fin-rv40-pilot-mn|COMPLETED|36000|gres/gpu=1|2026-12-08T23:00:00"]
    t = tally([], sa, {})
    if abs(t["used"]["rv42"] - 1.0) > 1e-9 or abs(t["used"]["rv38"] - 20.0) > 1e-9 or abs(t["used"]["other"] - (24772 + 3863) / 3600) > 1e-9:
        bad.append(f"used: {t['used']} (rv42 1.0; rv38 20.0; others 7.954; the stub dry run and fin-rv40 count zero)")
    # 1. the round cap: 1.0 used; a new 9.0 fits, 9.01 does not
    if not sums(t, 9.0)["fits"] or sums(t, 9.01)["fits"]:
        bad.append(f"round cap: {sums(t, 9.0)} / {sums(t, 9.01)}")
    # another round's jobs never enter rv42's round sum
    if abs(sums(t, 0.0)["round_sum"] - 1.0) > 1e-9:
        bad.append("another round's job entered rv42's round sum")
    # 2. the football 80: 7.954 + 20 (rv38 used) + 1 (rv42) + 16 (rv38's unspent of 36) + 20 (earnings) = 64.95; others' use of 15 more
    #    makes a new 1.0 refuse (80.95) although the round sum is 2.0
    f0 = sums(t, 0.0)["football_sum"]
    if abs(f0 - (7.954 + 20 + 1 + 16 + 20)) > 0.01:
        bad.append(f"football sum {f0:.3f}, not 64.95")
    t2 = tally([], sa + ["9|pr-later-round|COMPLETED|54000|gres/gpu=1|2026-12-09T10:00:00"], {})
    if sums(t2, 1.0)["fits"] or sums(t2, 1.0)["round_sum"] > CAP:
        bad.append(f"football 80 through others' use: {sums(t2, 1.0)}")
    # rv38's allotment binds: rv38 used 20 of 36 holds 16 more; with rv38 at 40 used, nothing is added (at least 0)
    t3 = tally([], sa + ["10|pr-rv38-b3|COMPLETED|72000|gres/gpu=1|2026-12-09T03:00:00"], {})
    if sums(t3, 0.0)["rv38_unspent"] != 0.0:
        bad.append("rv38's unspent allotment must not go below 0")
    # the earnings 20 binds: without it the same case fits
    if not (sums(t2, 1.0)["football_sum"] - EARNINGS <= FOOTBALL):
        bad.append("the earnings 20 is not what makes the football case refuse")
    # 3. a job ending between the reads is counted twice (held at its full limit and used)
    sq = ["11|pr-rv42-b1|RUNNING|0:26:00|gres/gpu:a5000:1|2026-12-09T11:00:00"]
    t4 = tally(sq, sa + ["11|pr-rv42-b1|COMPLETED|1200|gres/gpu=1|2026-12-09T11:00:00"], {})
    if abs(t4["used"]["rv42"] + t4["held"]["rv42"] - (1.0 + 1200 / 3600 + 26 / 60)) > 1e-9:
        bad.append(f"a job between the reads: {t4['used']['rv42']} + {t4['held']['rv42']}")
    # 4. an unreadable row is refused, never skipped
    refuses(lambda: tally(["12 pr-rv42-b1 RUNNING"], [], {}), "an squeue row without its fields")
    refuses(lambda: tally([], ["13|pr-rv42-b1|COMPLETED|abc|gres/gpu=1|x"], {}), "an sacct row without elapsed seconds")
    # 5. rv38's cap file
    import tempfile
    d = Path(tempfile.mkdtemp())
    (d / "ok.txt").write_text("36\t2026-12-08 10:27 pm ET\tyes to all\n")
    if rv38_cap(d / "ok.txt") != 36.0:
        bad.append("a cap file of 36 must read 36")
    (d / "bad.txt").write_text("40\t2026-12-08 10:27 pm ET\tyes\n")
    refuses(lambda: rv38_cap(d / "bad.txt"), "an rv38 cap other than 36")
    refuses(lambda: rv38_cap(d / "none.txt"), "a missing rv38 cap file")
    # 6. the release rule and the cut order: pilots used 1.2 of rv42; batches at full limits
    tu = tally([], sa[:3] + ["4|pr-rv42-p1|COMPLETED|4320|gres/gpu=1|2026-12-09T09:00:00"], {})
    tasks = [(("B", "b1", "mni", s), 26 / 60) for s in ("42", "43", "44")] + \
            [(("C", "batch", g, "-"), B.hours(h)) for g, h in (("l31b", "0:40:00"), ("l3b", "0:40:00"), ("mi", "0:38:00"), ("q7b", "0:39:00"),
                                                                ("o7b", "0:42:00"), ("mn", "1:00:00"), ("ms", "1:39:00"))] + \
            [(("B", "b2", "mni", "42"), 50 / 60), (("B", "b2", "mni", "43"), 59 / 60), (("B", "b2", "mni", "44"), 59 / 60)]
    lab, cuts, s = release(tu, tasks)  # 1.2 + 1.3 + 6.3 + 2.8 = 11.6 > 10: Mistral-Small (1.65) is cut first -> 9.95
    if lab != "RELEASE WITHOUT C batch ms -" or not s["fits"]:
        bad.append(f"release at full limits: {lab} {s}")
    lab2, _, _ = release(tu, [x for x in tasks if x[0] not in (("C", "batch", "ms", "-"),)])
    if lab2 != "RELEASE ALL":
        bad.append(f"release without ms in the list: {lab2}")
    big = [(k, v * 3) for k, v in tasks]
    lab3, cuts3, _ = release(tu, big)
    if lab3 != "NOT RELEASED FOR BUDGET" or any(c in NEVER_CUT for c in cuts3):
        bad.append(f"release beyond the cap: {lab3} {cuts3}")
    # 7. the release waits while a round job is listed
    rows = ["1_0|pr-rv42-c-mn|PENDING|0:25:00", "2|pr-rv42stub-dry|RUNNING", "3|fin-rv40-x|RUNNING", "4|pr-rv38-b2|RUNNING"]
    if round_jobs_listed(rows) != ["1_0|pr-rv42-c-mn|PENDING|0:25:00"]:
        bad.append(f"round jobs listed: {round_jobs_listed(rows)}")
    if bad:
        raise SystemExit(f"budget_rv42 SELF-TEST FAILS: {bad}")
    print(f"budget_rv42 SELF-TEST PASSES (budget_dec7.py {BASE_MD5}; this file {hashlib.md5(Path(__file__).read_bytes()).hexdigest()}): "
          "used by kind (stub and fin-rv40 zero); round cap 10 (9.0 fits, 9.01 refused); the football 80 refused through others' use, "
          "rv38's unspent allotment and the earnings 20; rv38's allotment never below 0; a job between the reads counted twice; "
          "unreadable rows refused; rv38's cap file 36 only; release at full limits cuts Mistral-Small first, never a counted task; "
          f"the release waits while a pr-rv42- job is listed. Release case: {lab}, {s['round_sum']:.2f} of 10")


def main():
    argv = sys.argv[1:]
    if "--self-test" in argv:
        self_test()
        return 0
    try:
        cap38 = rv38_cap(os.path.join(W, "logs", "rv38", "cap_rv38.txt"))
        ledger_p = os.path.join(W, "budget_dec7_ledger.json")
        ledger = json.load(open(ledger_p)) if os.path.exists(ledger_p) else {"reservations": {}}
        if "--release" in argv:
            lim = argv[argv.index("--release") + 1]
            sq, sa = read_cluster()
            listed = round_jobs_listed([x for x in sq])
            if listed:
                print(f"REFUSED: the release waits until squeue lists no {ROUND}* job ({len(listed)} listed, e.g. {listed[0]})")
                return 3
            t = tally(sq, sa, ledger, cap38)
            lab, cuts, s = release(t, read_limits(lim))
            print(f"used {t['used']}, held {t['held']}; {lab}: round {s['round_sum']:.2f} of 10, football {s['football_sum']:.2f} of 80")
            return 1 if lab.startswith("NOT") else 0
        new = float(argv[argv.index("--new-hours") + 1])
        sq, sa = read_cluster()
        t = tally(sq, sa, ledger, cap38)
        s = sums(t, new)
        print(f"GPU-hours used {json.dumps({k: round(v, 3) for k, v in t['used'].items()})}, held {json.dumps({k: round(v, 3) for k, v in t['held'].items()})}; "
              f"rv42: {s['round_sum']:.2f} of 10; football: {s['football_sum']:.2f} of 80 (rv38 unspent {s['rv38_unspent']:.2f}, earnings 20, "
              f"others' reservations {t['reserved_others']:.2f}): {'FITS' if s['fits'] else 'REFUSED'}")
        return 0 if s["fits"] else 1
    except (Refused, subprocess.CalledProcessError, OSError, ValueError, IndexError) as e:
        print(f"REFUSED: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
