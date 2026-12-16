"""Round rv45's own GPU-hour guard (notes/predictions_rv45_cpi_probe.md, Budget; owner's Dec 11 approval: cap 10 GPU-hours, finance's
remaining 5.166 first, then up to 4.834 of the football hours). rv40's guard with rv45's cap, prefix and first day.

Before every GPU submission it adds, from the cluster's own accounting, only jobs whose name starts with "fin-rv45-":
  - held: the full time limit times GPUs of every pending or running job (squeue -r, read FIRST);
  - used: elapsed seconds times GPUs of every finished job since the round's first day (sacct -X -S 2026-12-11T00:00:00; without -S,
    sacct covers only the current day), skipping jobs still pending or running (they are held);
  - the new submission's full limit;
and refuses (exit 1) past 10. A job that ends between the two reads is counted twice (held and used), never missed. CPU jobs (no GPU)
count zero. Football jobs ("pr-" names) are never counted here, and the shared football guard (rerun/budget_dec7.py, md5
d47a47cc5426f024797e85148a68f34f, read only) never counts a "fin-rv45-" job: its round_of() returns None for any name that does not
start with "pr-" (checked in the self-test).

    python budget_rv45.py --new-hours H        the sum for a new submission (exit 0 fits, 1 refused)
    python budget_rv45.py --status             used and held so far
    python budget_rv45.py --self-test          made-up rows, with cases that must refuse
"""
from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

CAP = 10.0
SINCE = "2026-12-11T00:00:00"  # the round's first day (its CPU jobs, Dec 11; no GPU job before the stamp)
PREFIX = "fin-rv45-"
SHARED_MD5 = "d47a47cc5426f024797e85148a68f34f"
PENDING = ("PENDING", "RUNNING", "REQUEUED", "SUSPENDED", "REQUEUE_HOLD", "RESIZING", "CONFIGURING", "COMPLETING")


def gpus_alloc(tres: str) -> int:
    m = re.search(r"gres/gpu(?::[a-zA-Z0-9_]+)?=(\d+)", tres or "")
    return int(m.group(1)) if m else 0


def gpus_req(tres: str) -> int:
    m = re.search(r"gpu(?::[a-zA-Z0-9_]+)?:(\d+)", tres or "")
    return int(m.group(1)) if m else 0


def hours(limit: str) -> float:
    d = 0
    if "-" in limit:
        d, limit = limit.split("-")
    parts = [int(x) for x in limit.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    return int(d) * 24 + parts[0] + parts[1] / 60 + parts[2] / 3600


def read_cluster():
    """squeue first, then sacct (a job ending in between is counted twice, the safe error)."""
    sq = subprocess.run(["squeue", "-u", "zf93", "-r", "-h", "-o", "%i|%j|%T|%l|%b|%V"], capture_output=True, text=True, check=True).stdout.splitlines()
    sa = subprocess.run(["sacct", "-u", "zf93", "-n", "-P", "-X", "-S", SINCE, "-o", "JobID,JobName%80,State,ElapsedRaw,AllocTRES%120,Submit"],
                        capture_output=True, text=True, check=True).stdout.splitlines()
    return sa, sq


def tally(sa, sq):
    used = held = 0.0
    jobs = []
    for line in sa:
        p = line.split("|")
        if len(p) < 6 or not p[1].strip().startswith(PREFIX):
            continue
        if p[2].split()[0] in PENDING:
            continue
        h = int(p[3] or 0) * gpus_alloc(p[4]) / 3600
        used += h
        jobs.append(("used", p[0], p[1].strip(), round(h, 4)))
    for line in sq:
        p = line.split("|")
        if len(p) < 6 or not p[1].strip().startswith(PREFIX):
            continue
        h = hours(p[3]) * gpus_req(p[4])
        held += h
        jobs.append(("held", p[0], p[1].strip(), round(h, 4)))
    return {"used": used, "held": held, "jobs": jobs}


def check(t, new):
    s = t["used"] + t["held"] + new
    return {"sum": s, "cap": CAP, "fits": s <= CAP + 1e-9}


def self_test():
    # the arithmetic and the refusals
    sa = ["1|fin-rv45-pilot-l3b|COMPLETED|3600|billing=4,cpu=4,gres/gpu=1,mem=48G,node=1|2026-12-08T10:00:00",
          "2|fin-rv45-feas-l31b|COMPLETED|9000|billing=16,cpu=16,mem=48G,node=1|2026-12-08T02:23:00",   # CPU job: 0
          "3|pr-rv38-b1-mn|COMPLETED|36000|billing=4,cpu=4,gres/gpu=1,mem=48G,node=1|2026-12-08T09:00:00",  # football: not counted
          "4|fin-rv45-b1-ms|RUNNING|600|billing=4,cpu=4,gres/gpu=1,mem=48G,node=1|2026-12-08T11:00:00"]   # running: held, not used
    sq = ["4|fin-rv45-b1-ms|RUNNING|2:00:00|gres/gpu:a5000:1|2026-12-08T11:00:00",
          "5|fin-rv45-b1-mn|PENDING|1-00:00:00|gres/gpu:a5000:1|2026-12-08T11:00:00",
          "6|pr-rv39-b1|PENDING|5:00:00|gres/gpu:a5000:1|2026-12-08T11:00:00"]
    t = tally(sa, sq)
    assert abs(t["used"] - 1.0) < 1e-9 and abs(t["held"] - 26.0) < 1e-9, t
    assert not check(t, 0.1)["fits"]
    t2 = tally(sa, sq[:1])  # used 1 + held 2
    assert check(t2, 7.0)["fits"] and not check(t2, 7.01)["fits"]
    # a finished job from an earlier day of the round is counted (sacct -S at the round's first day); past 10 refused
    early = ["9|fin-rv45-pilot-ms|COMPLETED|32400|billing=4,cpu=4,gres/gpu=1,mem=48G,node=1|2026-12-11T03:00:00"]  # 9 GPU-hours
    t3 = tally(early, [])
    assert abs(t3["used"] - 9.0) < 1e-9 and check(t3, 1.0)["fits"] and not check(t3, 1.01)["fits"]
    # rv40's finance jobs are never counted here
    assert tally(["7|fin-rv40-b1-ms|COMPLETED|36000|billing=4,cpu=4,gres/gpu=1,mem=48G,node=1|2026-12-11T01:00:00"], [])["used"] == 0
    # the reads: squeue before sacct; sacct with -X and -S at the round's first day
    src = Path(__file__).read_text()
    body = src[src.index("def read_cluster"):src.index("def tally")]
    assert body.index('"squeue"') < body.index('"sacct"') and '"-X"' in body and '"-S", SINCE' in body and SINCE.startswith("2026-12-11")
    # the shared football guard never counts a fin-rv45- job, and counts a pr- job ("other" or its round)
    here = Path(__file__).resolve().parent
    for cand in (here.parent, here.parent.parent.parent):  # the cluster ($W/code/rv45 -> $W/code) or the repo (rerun/rv45/code/rv45 -> rerun)
        if (cand / "budget_dec7.py").exists():
            sys.path.insert(0, str(cand))
            break
    import budget_dec7 as BD
    assert hashlib.md5(Path(BD.__file__).read_bytes()).hexdigest() == SHARED_MD5, BD.__file__
    assert BD.round_of("fin-rv45-pilot-l3b") is None and BD.round_of("fin-rv45-b1-ms") is None
    assert BD.round_of("pr-rv38-b1-mn") == "rv38" and BD.round_of("pr-other-x") == "other"
    ft = BD.tally(sa, sq, {})
    assert ft["used"]["rv38"] == 10.0 and ft["held"]["rv39"] == 5.0 and ft["used"]["other"] == 0 and ft["held"]["other"] == 0
    print("SELF-TEST PASSES: cap 10 (used + held + new), CPU jobs 0, football jobs not counted, running jobs held, an earlier day's job "
          "counted, rv40's jobs not counted, squeue before sacct with -X and -S 2026-12-11, the shared guard's round_of() None for fin-rv45- names")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new-hours", type=float, default=None)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return 0
    sa, sq = read_cluster()
    t = tally(sa, sq)
    print(f"rv45 GPU-hours: used {t['used']:.3f}, held {t['held']:.3f} (jobs: {len(t['jobs'])})")
    if a.status:
        for j in t["jobs"]:
            print("  ", *j)
        return 0
    c = check(t, a.new_hours or 0.0)
    print(f"rv45 new {a.new_hours or 0.0:.3f}: sum {c['sum']:.3f} of {CAP:.0f}: {'FITS' if c['fits'] else 'REFUSED'}")
    return 0 if c["fits"] else 1


if __name__ == "__main__":
    sys.exit(main())
