"""Round rv47's own GPU-hour guard (notes/predictions_rv47_cpi_forecaster.md, "Price, cap and guard"). The owner's approval of Sun Dec
13, 2026 (RUN_STATE.md): a NEW finance allotment of up to 13 GPU-hours for rv47 (finance total 33), separate from the football 80.
A copy of rv45's guard (rerun/rv45/code/rv45/budget_rv45.py, md5 cdd82b12f38cafdd928575c99f606c5a) with four changes: the cap (13),
the prefix ("fin-rv47-"), the round's first day (2026-12-13) and the self-test's rows; plus one addition: a job's full limit is read
from squeue's %l in squeue's own forms (D-HH:MM:SS, H:MM:SS, or MM:SS for limits under an hour, so "45:00" is 45 minutes and "0:30" is 30
seconds); any other text ("UNLIMITED", "INVALID", "NOT_SET") refuses. Limits are WRITTEN to sbatch as hh:mm:ss only, by submit_rv47.sh,
which reads squeue's limit back after each submission (review minor 1).

Before every GPU submission it adds, from the cluster's own accounting, only jobs whose name starts with "fin-rv47-":
  - held: the full time limit times GPUs of every pending or running job (squeue -r, read FIRST);
  - used: elapsed seconds times GPUs of every finished job since the round's first day (sacct -X -S 2026-12-13T00:00:00), skipping jobs
    still pending or running (they are held);
  - the new submission's full limit;
and refuses (exit 1) past 13. A job that ends between the two reads is counted twice (held and used), never missed. CPU jobs (no GPU)
count zero. It never counts another round's jobs: not football's ("pr-", the skill round rv46 included), not rv45's or rv40's
("fin-rv45-", "fin-rv40-"), not a name that merely contains "rv47". The shared football guard (rerun/budget_dec7.py, md5
d47a47cc5426f024797e85148a68f34f, read only) never counts a "fin-rv47-" job: its round_of() returns None for any name that does not
start with "pr-" (checked in the self-test), so rv47's hours are never charged to the football 80 and football's are never charged here.

    python budget_rv47.py --new-hours H        the sum for a new submission (exit 0 fits, 1 refused)
    python budget_rv47.py --status             used and held so far
    python budget_rv47.py --self-test          made-up rows, with cases that must refuse
    python budget_rv47.py --from-files SACCT SQUEUE --new-hours H   the same sum from saved sacct/squeue text (tests, and the coordinator's
                                               read of a saved snapshot); never used to submit
"""
from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

CAP = 13.0
SINCE = "2026-12-13T00:00:00"  # the round's first day (approval and build, Dec 13; no rv47 job of any kind before it)
PREFIX = "fin-rv47-"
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
    G = "billing=4,cpu=4,gres/gpu=1,mem=48G,node=1"
    sa = ["1|fin-rv47-pilot-l3b|COMPLETED|3600|%s|2026-12-14T10:00:00" % G,
          "2|fin-rv47-cpu-l31b|COMPLETED|9000|billing=16,cpu=16,mem=48G,node=1|2026-12-14T02:23:00",   # CPU job: 0
          "3|pr-rv46-b1-l3i|COMPLETED|36000|%s|2026-12-14T09:00:00" % G,     # football (the skill round): not counted
          "4|fin-rv47-b1-ms|RUNNING|600|%s|2026-12-14T11:00:00" % G,         # running: held, not used
          "5|fin-rv45-b1-ms|COMPLETED|7200|%s|2026-12-13T01:00:00" % G,      # rv45: not counted
          "6|fin-rv46-x|COMPLETED|7200|%s|2026-12-14T01:00:00" % G,          # another finance name: not counted
          "7|xfin-rv47-pilot-mn|COMPLETED|7200|%s|2026-12-14T01:00:00" % G]  # does not START with the prefix: not counted
    sq = ["4|fin-rv47-b1-ms|RUNNING|02:00:00|gres/gpu:a6000:1|2026-12-14T11:00:00",
          "8|fin-rv47-b1-mn|PENDING|1-00:00:00|gres/gpu:a5000:1|2026-12-14T11:00:00",
          "9|pr-rv46-b2|PENDING|05:00:00|gres/gpu:a5000:1|2026-12-14T11:00:00"]
    t = tally(sa, sq)
    assert abs(t["used"] - 1.0) < 1e-9 and abs(t["held"] - 26.0) < 1e-9, t
    assert not check(t, 0.1)["fits"]
    t2 = tally(sa, sq[:1])  # used 1 + held 2
    assert check(t2, 10.0)["fits"] and not check(t2, 10.01)["fits"]
    # an earlier day of the round counts (sacct -S at the round's first day); past 13 refused
    early = ["10|fin-rv47-pilot-ms|COMPLETED|43200|%s|2026-12-13T23:00:00" % G]  # 12 GPU-hours
    t3 = tally(early, [])
    assert abs(t3["used"] - 12.0) < 1e-9 and check(t3, 1.0)["fits"] and not check(t3, 1.01)["fits"]
    # a two-GPU job counts twice its elapsed time
    t4 = tally(["11|fin-rv47-b2-q7b|COMPLETED|3600|billing=8,cpu=8,gres/gpu=2,mem=48G,node=1|2026-12-14T01:00:00"], [])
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
    tq = tally([], ["12|fin-rv47-pilot-l3b|PENDING|45:00|gres/gpu:a5000:1|2026-12-14T11:00:00"])
    assert abs(tq["held"] - 0.75) < 1e-12
    # the reads: squeue before sacct; sacct with -X and -S at the round's first day
    src = Path(__file__).read_text()
    body = src[src.index("def read_cluster"):src.index("def tally")]
    assert body.index('"squeue"') < body.index('"sacct"') and '"-X"' in body and '"-S", SINCE' in body and SINCE.startswith("2026-12-13")
    # the shared football guard never counts a fin-rv47- job, and counts a pr- job
    here = Path(__file__).resolve().parent
    for cand in (here.parent, here.parent.parent.parent):  # the cluster ($W/code/rv47 -> $W/code) or the repo (rerun/rv47/code/rv47 -> rerun)
        if (cand / "budget_dec7.py").exists():
            sys.path.insert(0, str(cand))
            break
    import budget_dec7 as BD
    assert hashlib.md5(Path(BD.__file__).read_bytes()).hexdigest() == SHARED_MD5, BD.__file__
    assert BD.round_of("fin-rv47-pilot-l3b") is None and BD.round_of("fin-rv47-b3-ms") is None
    assert BD.round_of("pr-other-x") == "other"
    print("SELF-TEST PASSES: cap 13 (used + held + new), fin-rv47- jobs only (football pr-rv46-, rv45, other fin- names and "
          "names not starting with the prefix not counted), CPU jobs 0, running jobs held, an earlier day's job counted, two GPUs "
          "counted twice, squeue's limit forms read right (45:00 = 45 minutes, 0:30 = 30 seconds; UNLIMITED refused), squeue before sacct with -X and -S 2026-12-13, the shared "
          "football guard's round_of() None for fin-rv47- names")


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
    print(f"rv47 GPU-hours: used {t['used']:.3f}, held {t['held']:.3f} (jobs: {len(t['jobs'])})")
    if a.status:
        for j in t["jobs"]:
            print("  ", *j)
        return 0
    c = check(t, a.new_hours or 0.0)
    print(f"rv47 new {a.new_hours or 0.0:.3f}: sum {c['sum']:.3f} of {CAP:.0f}: {'FITS' if c['fits'] else 'REFUSED'}")
    return 0 if c["fits"] else 1


if __name__ == "__main__":
    sys.exit(main())
