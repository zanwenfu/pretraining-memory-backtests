"""Round rv38's guard, version a2 (amendment of Dec 8, 2026: notes/amendment_rv38_scoring_dec8.md, item 8). A thin wrapper around
budget_rv38.py (md5 a550a0e1b47fb8e11059c0afa546fa1a, imported unchanged, its md5 checked): the same tally, sums, release rule and
self-test, with this round's cap read from logs/rv38/cap_rv38.txt.

  - No cap file: the cap is 32 GPU-hours, the owner's approval of Dec 8 (registration, "Approvals in force").
  - The cap file exists only after the owner's yes to raising the cap is recorded in RUN_STATE.md; the coordinator then writes one
    line, "36<TAB><date and time, e.g. 2026-12-08 9:05 pm ET><TAB><the owner's words>". Any other content is refused: a value other
    than 32 or 36, a second line, a malformed time, no words. The football 80, the earnings stage's 20 and every other reservation
    bind exactly as before.
  - Everything else (squeue before sacct, used and held, the release labels and the held limits of the last batch) is budget_rv38.py's.
  - Added after the amendment's own fresh read (MJ3): --release refuses (exit 3) while squeue still lists any job of this round (a name
    starting "pr-rv38-"; the CPU dry runs, "pr-rv38stub-...", do not count). A job still listed is counted at its full time limit, so a
    release computed while, say, the larith array waits in the queue would cut seeds for GPU-hours that will mostly not be used.
  - --cap-only prints the cap in force (32 or 36) and nothing else; submit_rv38_a2.sh uses it to order the larith stage (amendment 2.4).

    python budget_rv38_a2.py [--cap-file F] --stage S --new-hours H
    python budget_rv38_a2.py [--cap-file F] --release ...           (the same arguments as budget_rv38.py; exit 3 while a round job is listed)
    python budget_rv38_a2.py [--cap-file F] --cap-only              the cap in force, one number
    python budget_rv38_a2.py --self-test                             budget_rv38.py's self-test at the registered 32, then the cap file's
                                                                     cases and the same release case at 32 and at 36; raises on a failure
Every check raises explicitly (never assert).
"""
from __future__ import annotations

import hashlib
import inspect
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE_MD5 = "a550a0e1b47fb8e11059c0afa546fa1a"
if hashlib.md5((HERE / "budget_rv38.py").read_bytes()).hexdigest() != BASE_MD5:
    raise SystemExit(f"{HERE / 'budget_rv38.py'} is not the registered round guard (md5 {BASE_MD5})")
sys.path.insert(0, str(HERE))
import budget_rv38 as G  # noqa: E402

REGISTERED_CAP = 32.0
CAPS = (32.0, 36.0)
LINE = re.compile(r"^(32|36)\t(2026-12-\d\d \d{1,2}:\d\d (?:am|pm) ET)\t(\S.{1,})$")
ROUND_JOBS = "pr-rv38-"  # the round's GPU jobs (pilot, rescore, larith, batches); the CPU dry runs are "pr-rv38stub-..."


def round_jobs_listed(lines):
    """The squeue rows ('id|name|state', more fields allowed) of this round's jobs that have not ended: every row squeue still lists
    whose name starts with "pr-rv38-". A row that cannot be read is refused, never skipped."""
    out = []
    for x in lines:
        if not x.strip():
            continue
        p = x.split("|")
        G.need(len(p) >= 3 and p[0].strip() != "" and p[1].strip() != "", f"squeue row not understood: {x!r}")
        if p[1].startswith(ROUND_JOBS):
            out.append(x)
    return out


def squeue_rows():
    return subprocess.run(["squeue", "-u", "zf93", "-r", "-h", "-o", "%i|%j|%T"], capture_output=True, text=True,
                          check=True).stdout.splitlines()


def cap_of(path):
    """(cap, source). No file: the registered 32. A file: exactly one well-formed line naming 32 or 36, else refused."""
    p = Path(path)
    if not p.exists():
        return REGISTERED_CAP, "registered (no cap file)"
    lines = [x.rstrip("\n") for x in open(p, encoding="utf-8") if x.strip()]
    G.need(len(lines) == 1, f"{p}: {len(lines)} lines; one line '36<TAB><date time ET><TAB><the owner's words>' is allowed")
    m = LINE.match(lines[0])
    G.need(m is not None, f"{p}: the line is not '32 or 36<TAB><YYYY-MM-DD h:mm am/pm ET><TAB><the owner's words>'")
    v = float(m.group(1))
    G.need(v in CAPS, f"{p}: cap {v} is not one of {CAPS}")
    return v, f"owner's yes, {m.group(2)}: {m.group(3)}"


def self_test():
    G.need(G.CAP == REGISTERED_CAP, f"budget_rv38.CAP is {G.CAP}, not the registered {REGISTERED_CAP}")
    G.self_test()  # the registered guard's own self-test, at the registered cap
    bad = []
    d = Path(tempfile.mkdtemp())
    # the cap file's cases
    if cap_of(d / "none.txt")[0] != 32.0:
        bad.append("no file must give 32")
    good = d / "cap36.txt"
    good.write_text("36\t2026-12-08 9:05 pm ET\tyes raise rv38 to 36\n")
    if cap_of(good)[0] != 36.0:
        bad.append("a well-formed 36 line must give 36")
    for name, text in (("a cap of 40", "40\t2026-12-08 9:05 pm ET\tyes\n"), ("two lines", "36\t2026-12-08 9:05 pm ET\tyes\n32\t2026-12-08 9:06 pm ET\tno\n"),
                       ("no owner's words", "36\t2026-12-08 9:05 pm ET\t\n"), ("a time without ET", "36\t2026-12-08 21:05\tyes\n"),
                       ("spaces for tabs", "36 2026-12-08 9:05 pm ET yes\n")):
        f = d / "bad.txt"
        f.write_text(text)
        try:
            cap_of(f)
            bad.append(f"not refused: {name}")
        except G.Refused:
            pass
    # the same tally at 32 and at 36: rv37 6.881 and rv39 1.073 used, rv38 30 used; a new 4.0 is refused at 32 and fits at 36, a new 6.5
    # is refused at 36; the football 80 still binds at 36 through others' use and the earnings stage's 20
    sa = ["1|pr-rv37-b2|COMPLETED|24772|gres/gpu=1|2026-12-07T13:00:00", "2|pr-rv39-g0|COMPLETED|3863|gres/gpu=1|2026-12-07T15:00:00",
          "3|pr-rv38-b1|COMPLETED|108000|gres/gpu=1|2026-12-08T09:00:00"]
    t = G.B.tally(sa, [], {})
    try:
        G.CAP = 32.0
        r32 = G.sums(t, 4.0)["fits"]
        G.CAP = 36.0
        r36, r36b = G.sums(t, 4.0)["fits"], G.sums(t, 6.5)["fits"]
        t80 = G.B.tally(sa + ["9|pr-later-round|COMPLETED|72000|gres/gpu=1|2026-12-08T09:00:00"], [], {})  # others 20 more
        r80 = G.sums(t80, 4.0)  # rv38 34 of 36; football 6.881 + 1.073 + 30 + 20 + 20 + 4 = 81.95
        if r32 or not r36 or r36b:
            bad.append(f"cap at 32 and 36: new 4.0 at 32 {r32}, at 36 {r36}; new 6.5 at 36 {r36b}")
        if r80["fits"] or r80["round_sum"] > 36.0:
            bad.append(f"the football 80 at cap 36: {r80}")
        # the release rule: the a1 measured forecast (left 6.624, 7.84, 7.84; seed 44 held 12.65, W 2.717, T 2.767) with 6.6 used
        tu = G.B.tally(sa[:2] + [f"3|pr-rv38-pilot|COMPLETED|{round(6.6 * 3600)}|gres/gpu=1|2026-12-08T09:00:00"], [], {})
        G.CAP = 32.0
        lab32, nd32 = G.release(tu, [6.624, 7.84, 7.84], 14, 1.553, 4, 1.595, 4, held=(12.65, 2.717, 2.767))
        G.CAP = 36.0
        lab36, nd36 = G.release(tu, [6.624, 7.84, 7.84], 14, 1.553, 4, 1.595, 4, held=(12.65, 2.717, 2.767))
        if lab32 != "RELEASE WITHOUT W SEED 44" or lab36 != "RELEASE ALL" or abs(nd36 - (6.6 + 6.624 + 7.84 + 12.65)) > 1e-6:
            bad.append(f"release at 32: {lab32} {nd32:.3f}; at 36: {lab36} {nd36:.3f}")
    finally:
        G.CAP = REGISTERED_CAP
    # the release waits for the round's jobs (MJ3): listed rows of pr-rv38- jobs in any state count; the dry runs and others do not
    rows = ["1_0|pr-rv38-larith|PENDING", "2|pr-rv38stub-dryrun|RUNNING|4:00:00", "3|someone-else|RUNNING", "4_1|pr-rv38-pilot|COMPLETING",
            "5|fin-rv40-pilot|RUNNING", ""]
    got = round_jobs_listed(rows)
    if got != ["1_0|pr-rv38-larith|PENDING", "4_1|pr-rv38-pilot|COMPLETING"] or round_jobs_listed(rows[1:3] + rows[4:]) != []:
        bad.append(f"round jobs listed: {got}")
    try:
        round_jobs_listed(["14151135_1 pr-rv38-pilot RUNNING"])
        bad.append("an squeue row without its fields was not refused")
    except G.Refused:
        pass
    src = inspect.getsource(main)
    if not (0 <= src.find("round_jobs_listed(squeue_rows())") < src.find("G.main()")):
        bad.append("main must check the round's listed jobs before any release")
    if bad:
        raise SystemExit(f"budget_rv38_a2 SELF-TEST FAILS: {bad}")
    print(f"budget_rv38_a2 SELF-TEST PASSES (budget_rv38.py {BASE_MD5}; this file {hashlib.md5(Path(__file__).read_bytes()).hexdigest()}): "
          "the registered self-test at 32; the cap file (none 32, a well-formed 36, five broken files refused); a new 4.0 refused at 32 "
          "and allowed at 36, 6.5 refused at 36, the football 80 binding at 36; the release waits while a pr-rv38- job is listed; the a1 "
          "measured forecast at 6.6 used: "
          f"{lab32} {nd32:.2f} at 32, {lab36} {nd36:.2f} at 36")


def main():
    argv = sys.argv[1:]
    if "--self-test" in argv:
        self_test()
        return 0
    cap_file = "logs/rv38/cap_rv38.txt"
    if "--cap-file" in argv:
        i = argv.index("--cap-file")
        G.need(i + 1 < len(argv), "--cap-file needs a path")
        cap_file = argv[i + 1]
        del argv[i:i + 2]
    try:
        cap, src = cap_of(cap_file)
    except G.Refused as ex:
        print(f"REFUSED: {ex}")
        return 1
    G.CAP = cap
    if "--cap-only" in argv:
        print(f"{cap:.0f}")
        return 0
    print(f"CAP {cap:.0f} GPU-hours for rv38 ({src})")
    if "--release" in argv:  # MJ3: never while a round job is pending or running (it would be counted at its full limit)
        try:
            listed = round_jobs_listed(squeue_rows())
        except (G.Refused, subprocess.CalledProcessError, OSError) as ex:
            print(f"REFUSED: the round's jobs cannot be read from squeue ({ex})")
            return 3
        if listed:
            print(f"REFUSED: the release waits until squeue lists no {ROUND_JOBS}* job (amendment 2.8; a listed job is counted at its "
                  f"full time limit): {len(listed)} listed, e.g. {listed[0]}")
            return 3
    sys.argv = [str(HERE / "budget_rv38.py")] + argv
    try:
        return G.main()
    except G.Refused as ex:
        print(f"REFUSED: {ex}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
