"""Round rv50's GPU-hour guard (notes/predictions_rv50_cpi_skill.md, "Price, cap and guard"). The owner's approval (Mon Dec 14, 2026,
11:26 pm ET, through the coordinator): rv50 as designed, inside the finance allotment of 13 GPU-hours that rv47 opened, counting rv47
and rv50 together (rv47 used 5.626, so 7.374 are left for rv50).

A copy of rv47's guard (rerun/rv47/code/rv47/budget_rv47.py, md5 83ee89044f4f5863c2d8d848454f47da) with one change: it counts jobs
whose name starts with "fin-rv47-" OR "fin-rv50-" against the same cap of 13 (rv47's first day, 2026-12-13, stays the sacct start), so
rv50 can never spend more than what rv47 left. Everything else is rv47's: squeue's limit forms, squeue before sacct, held = full limits of
pending and running jobs, used = elapsed x GPUs of finished jobs, CPU jobs count zero, and the shared football guard
(rerun/budget_dec7.py, md5 d47a47cc5426f024797e85148a68f34f, read only) never counts a fin- job.

    python budget_rv50.py --new-hours H        the sum for a new submission (exit 0 fits, 1 refused)
    python budget_rv50.py --status             used and held so far (rv47's and rv50's jobs; the reprice's --used is "used")
    python budget_rv50.py --self-test          made-up rows, with cases that must refuse
    python budget_rv50.py --from-files SACCT SQUEUE --new-hours H   the same sum from saved sacct/squeue text (tests only)
"""
from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

CAP = 13.0
SINCE = "2026-12-13T00:00:00"  # rv47's first day (the finance allotment's first job); rv50's jobs come later
PREFIXES = ("fin-rv47-", "fin-rv50-")  # rv50: rv47 and rv50 share the allotment of 13
SHARED_MD5 = "d47a47cc5426f024797e85148a68f34f"
PENDING = ("PENDING", "RUNNING", "REQUEUED", "SUSPENDED", "REQUEUE_HOLD", "RESIZING", "CONFIGURING", "COMPLETING")
LIMIT_RE = re.compile(r"^(\d+-)?(\d+:)?\d+:\d{2}$")  # squeue's forms


def gpus_alloc(tres: str) -> int:
    m = re.search(r"gres/gpu(?::[a-zA-Z0-9_]+)?=(\d+)", tres or "")
    return int(m.group(1)) if m else 0


def gpus_req(tres: str) -> int:
    m = re.search(r"gpu(?::[a-zA-Z0-9_]+)?:(\d+)", tres or "")
    return int(m.group(1)) if m else 0


def hours(limit: str) -> float:
    limit = limit.strip()
    if not LIMIT_RE.match(limit):
        raise SystemExit(f"REFUSED: squeue shows a job limit '{limit}' that is not a time")
    d = 0
    if "-" in limit:
        d, limit = limit.split("-")
    parts = [int(x) for x in limit.split(":")]
    while len(parts) < 3:  # squeue prints MM:SS under an hour
        parts.insert(0, 0)
    h, m, s = parts
    return int(d) * 24 + h + m / 60 + s / 3600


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
        if len(p) < 6 or not p[1].strip().startswith(PREFIXES):
            continue
        if p[2].split()[0] in PENDING:
            continue
        h = int(p[3] or 0) * gpus_alloc(p[4]) / 3600
        used += h
        jobs.append(("used", p[0], p[1].strip(), round(h, 4)))
    for line in sq:
        p = line.split("|")
        if len(p) < 6 or not p[1].strip().startswith(PREFIXES):
            continue
        h = hours(p[3]) * gpus_req(p[4])
        held += h
        jobs.append(("held", p[0], p[1].strip(), round(h, 4)))
    return {"used": used, "held": held, "jobs": jobs}


def check(t, new):
    s = t["used"] + t["held"] + new
    return {"sum": s, "cap": CAP, "fits": s <= CAP + 1e-9}


def self_test():
    G = "billing=4,cpu=4,gres/gpu=1,mem=48G,node=1"
    sa = ["1|fin-rv50-pilot-mi|COMPLETED|3600|%s|2026-12-15T10:00:00" % G,
          "2|fin-rv50-cpu-mn|COMPLETED|9000|billing=16,cpu=16,mem=48G,node=1|2026-12-15T02:23:00",   # CPU job: 0
          "3|pr-rv46-b1-l3i|COMPLETED|36000|%s|2026-12-14T09:00:00" % G,     # football (the skill round): not counted
          "4|fin-rv50-b1-ms|RUNNING|600|%s|2026-12-15T11:00:00" % G,         # running: held, not used
          "5|fin-rv45-b1-ms|COMPLETED|7200|%s|2026-12-13T01:00:00" % G,      # rv45: not counted
          "6|fin-rv46-x|COMPLETED|7200|%s|2026-12-14T01:00:00" % G,          # another finance name: not counted
          "7|xfin-rv50-pilot-mn|COMPLETED|7200|%s|2026-12-15T01:00:00" % G,  # does not START with a prefix: not counted
          "13|fin-rv48-b1-x|COMPLETED|7200|%s|2026-12-14T01:00:00" % G]      # another round of Dec 14: not counted
    sq = ["4|fin-rv50-b1-ms|RUNNING|02:00:00|gres/gpu:a6000:1|2026-12-15T11:00:00",
          "8|fin-rv50-b1-mn|PENDING|1-00:00:00|gres/gpu:a5000:1|2026-12-15T11:00:00",
          "9|pr-rv46-b2|PENDING|05:00:00|gres/gpu:a5000:1|2026-12-15T11:00:00"]
    t = tally(sa, sq)
    assert abs(t["used"] - 1.0) < 1e-9 and abs(t["held"] - 26.0) < 1e-9, t
    # rv50: rv47's finished jobs count against the same 13. rv47 used 5.626: rv50 then has 7.374, and 7.375 more is refused
    rv47 = ["20|fin-rv47-pilot-ms|COMPLETED|%d|%s|2026-12-14T12:46:00" % (round(5.626 * 3600), G)]
    t47 = tally(rv47, [])
    assert abs(t47["used"] - round(5.626 * 3600) / 3600) < 1e-9
    assert check(t47, 7.373)["fits"] and not check(t47, 7.376)["fits"]
    t47b = tally(rv47 + ["21|fin-rv50-pilot-mi|COMPLETED|3600|%s|2026-12-15T10:00:00" % G],
                 ["22|fin-rv50-b1-ms|PENDING|01:30:00|gres/gpu:a6000:1|2026-12-15T11:00:00"])
    assert abs(t47b["used"] - (round(5.626 * 3600) / 3600 + 1.0)) < 1e-9 and abs(t47b["held"] - 1.5) < 1e-9
    assert check(t47b, 4.873)["fits"] and not check(t47b, 4.877)["fits"]
    assert not check(t, 0.1)["fits"]
    t2 = tally(sa, sq[:1])  # used 1 + held 2
    assert check(t2, 10.0)["fits"] and not check(t2, 10.01)["fits"]
    # an earlier day of the round counts (sacct -S at the round's first day); past 13 refused
    early = ["10|fin-rv47-pilot-ms|COMPLETED|43200|%s|2026-12-13T23:00:00" % G]  # 12 GPU-hours (rv47's first day)
    t3 = tally(early, [])
    assert abs(t3["used"] - 12.0) < 1e-9 and check(t3, 1.0)["fits"] and not check(t3, 1.01)["fits"]
    # a two-GPU job counts twice its elapsed time
    t4 = tally(["11|fin-rv50-b2-mi|COMPLETED|3600|billing=8,cpu=8,gres/gpu=2,mem=48G,node=1|2026-12-15T01:00:00"], [])
    assert abs(t4["used"] - 2.0) < 1e-9
    # squeue's forms: "45:00" is 45 minutes, "0:30" 30 seconds (what sbatch -t 0:30 gives: the review's minor 1), "1:15:00" 75 minutes;
    # a limit that is not a time refuses
    assert abs(hours("45:00") - 0.75) < 1e-12 and abs(hours("0:30") - 30 / 3600) < 1e-12 and abs(hours("1:15:00") - 1.25) < 1e-12
    assert abs(hours("00:30:00") - 0.5) < 1e-12 and abs(hours("1-00:00:00") - 24) < 1e-12
    for bad in ("UNLIMITED", "INVALID", "NOT_SET", "30"):
        try:
            hours(bad)
            raise AssertionError(f"limit {bad} accepted")
        except SystemExit:
            pass
    tq = tally([], ["12|fin-rv50-pilot-mi|PENDING|45:00|gres/gpu:a5000:1|2026-12-15T11:00:00"])
    assert abs(tq["held"] - 0.75) < 1e-12
    # the reads: squeue before sacct; sacct with -X and -S at the round's first day
    src = Path(__file__).read_text()
    body = src[src.index("def read_cluster"):src.index("def tally")]
    assert body.index('"squeue"') < body.index('"sacct"') and '"-X"' in body and '"-S", SINCE' in body and SINCE.startswith("2026-12-13")
    # the shared football guard never counts a fin-rv50- job, and counts a pr- job
    here = Path(__file__).resolve().parent
    for cand in (here.parent, here.parent.parent.parent):  # the cluster ($W/code/rv50 -> $W/code) or the repo (rerun/rv50/code/rv50 -> rerun)
        if (cand / "budget_dec7.py").exists():
            sys.path.insert(0, str(cand))
            break
    import budget_dec7 as BD
    assert hashlib.md5(Path(BD.__file__).read_bytes()).hexdigest() == SHARED_MD5, BD.__file__
    assert BD.round_of("fin-rv50-pilot-mi") is None and BD.round_of("fin-rv50-b3-ms") is None and BD.round_of("fin-rv47-b3-ms") is None
    assert BD.round_of("pr-other-x") == "other"
    print("SELF-TEST PASSES: cap 13 (used + held + new), fin-rv47- and fin-rv50- jobs only (football pr-rv46-, rv45, rv48, other "
          "fin- names and names not starting with a prefix not counted); with rv47's 5.626 used, 7.373 more fits and 7.376 is refused; "
          "CPU jobs 0, running jobs held, an earlier day's job counted, two GPUs "
          "counted twice, squeue's limit forms read right (45:00 = 45 minutes, 0:30 = 30 seconds; UNLIMITED refused), squeue before sacct with -X and -S 2026-12-13, the shared "
          "football guard's round_of() None for fin-rv47- and fin-rv50- names")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new-hours", type=float, default=None)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--from-files", nargs=2, metavar=("SACCT", "SQUEUE"))
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return 0
    if a.from_files:
        sa = open(a.from_files[0]).read().splitlines()
        sq = open(a.from_files[1]).read().splitlines()
    else:
        sa, sq = read_cluster()
    t = tally(sa, sq)
    print(f"rv47 + rv50 GPU-hours: used {t['used']:.3f}, held {t['held']:.3f} (jobs: {len(t['jobs'])})")
    if a.status:
        for j in t["jobs"]:
            print("  ", *j)
        return 0
    c = check(t, a.new_hours or 0.0)
    print(f"rv47 + rv50 new {a.new_hours or 0.0:.3f}: sum {c['sum']:.3f} of {CAP:.0f}: {'FITS' if c['fits'] else 'REFUSED'}")
    return 0 if c["fits"] else 1


if __name__ == "__main__":
    sys.exit(main())
