"""Round rv44's GPU-hour guard (notes/predictions_rv44_reidentify.md, "The guard"). It imports round rv42's guard (budget_rv42.py, md5
7e6fd9b5e68ae94fadb97343d2e5a06d, unchanged), which loads the shared code/budget_dec7.py after checking its md5, for the time and GPU
counts and the cluster reads (squeue FIRST, then sacct, so a job ending between the reads is counted twice, never missed).
  1. the round: rv44 used + rv44 held at full limits + the new jobs' full limits <= 2 (the owner's cap, Dec 11, 2026);
  2. the football 80: every "pr-" job used + held (any round; names holding "stub" count zero) + the other two rounds approved on
     Dec 11 held at their full football caps (rv43 4, rv45's football share 4.834) + the new jobs <= 80.
    python budget_rv44.py --new-hours H          exit 0 if both fit, 1 if not
    python budget_rv44.py --release LIMITS.tsv   after the pilots are read: RELEASE ALL, RELEASE WITHOUT <cuts>, or NOT RELEASED FOR
                                                 BUDGET (exit 0, 0, 1); refuses (exit 3) while squeue lists any "pr-rv44-" job
    python budget_rv44.py --self-test            made-up rows; raises on any failure
LIMITS.tsv lines: "batch <tag> <hh:mm:ss>". Cut order: batch q7b (the only task that may be cut). Never cut: batch l31b, l3b, mn. Every check raises
explicitly (never assert).
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for cand in (HERE.parent / "rv42", HERE.parent.parent / "code" / "rv42"):
    if (cand / "budget_rv42.py").exists():
        sys.path.insert(0, str(cand))
        break
RV42_MD5 = "7e6fd9b5e68ae94fadb97343d2e5a06d"
import budget_rv42 as G  # noqa: E402

B = G.B
CAP, FOOTBALL, OTHER_HOLDS = 2.0, 80.0, 4.0 + 4.834
ROUND = "pr-rv44-"
CUT_ORDER = [("batch", "q7b")]
NEVER_CUT = {("batch", t) for t in ("l31b", "l3b", "mn")}
Refused, need = G.Refused, G.need


def kind(name):
    if not name.startswith("pr-") or "stub" in name:
        return None
    return "rv44" if name.startswith(ROUND) else "other"


def tally(sq_rows, sa_rows):
    used, held = {"rv44": 0.0, "other": 0.0}, {"rv44": 0.0, "other": 0.0}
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
    return {"used": used, "held": held}


def sums(t, new):
    own = t["used"]["rv44"] + t["held"]["rv44"] + new
    foot = sum(t["used"].values()) + sum(t["held"].values()) + OTHER_HOLDS + new
    return {"round_sum": own, "football_sum": foot, "fits": own <= CAP + 1e-9 and foot <= FOOTBALL + 1e-9}


def read_limits(path):
    out = []
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        p = line.split()
        need(len(p) == 3 and p[0] == "batch", f"limits line not understood: {line!r}")
        out.append(((p[0], p[1]), B.hours(p[2])))
    return out


def release(t, tasks):
    keep, cuts = dict(tasks), []
    for c in [None] + CUT_ORDER:
        if c is not None:
            if c not in keep:
                continue
            del keep[c]
            cuts.append(c)
        s = sums(t, sum(keep.values()))
        if s["fits"]:
            return ("RELEASE ALL" if not cuts else "RELEASE WITHOUT " + ", ".join(" ".join(x) for x in cuts)), cuts, s
    need(not any(c in NEVER_CUT for c in cuts), "a never-cut task was cut")
    return "NOT RELEASED FOR BUDGET", cuts, sums(t, sum(keep.values()))


def listed(rows):
    out = []
    for x in rows:
        if not x.strip():
            continue
        p = x.split("|")
        need(len(p) >= 3 and p[1].strip(), f"squeue row not understood: {x!r}")
        if p[1].startswith(ROUND):
            out.append(x)
    return out


def self_test():
    bad = []

    def refuses(f, name):
        try:
            f()
            bad.append(f"not refused: {name}")
        except Refused:
            pass

    sa = ["1|pr-rv42-b1|COMPLETED|36000|gres/gpu=1|2026-12-09T22:00:00", "2|pr-rv44-cpilot-mn|COMPLETED|1800|gres/gpu=1|2026-12-11T09:00:00",
          "3|pr-rv44stub-dry|COMPLETED|99999|cpu=4,mem=16G|2026-12-11T01:00:00", "4|fin-rv40-pilot-mn|COMPLETED|36000|gres/gpu=1|2026-12-08T23:00:00"]
    t = tally([], sa)
    if abs(t["used"]["rv44"] - 0.5) > 1e-9 or abs(t["used"]["other"] - 10.0) > 1e-9:
        bad.append(f"used {t['used']} (rv44 0.5, others 10; stub and fin- jobs zero)")
    if not sums(t, 1.5)["fits"] or sums(t, 1.51)["fits"]:
        bad.append("round cap 2: 1.5 more must fit, 1.51 must not")
    t2 = tally([], sa + ["5|pr-rv43-b1|COMPLETED|216000|gres/gpu=1|2026-12-11T10:00:00"])  # others at 70 + 8.834 held
    if sums(t2, 1.2)["fits"]:
        bad.append("the football 80 must refuse 70 + 0.5 + 8.834 + 1.2")
    sq = ["6|pr-rv44-cbatch-l3b|RUNNING|0:22:00|gres/gpu:a5000:1|2026-12-11T11:00:00"]
    t3 = tally(sq, sa + ["6|pr-rv44-cbatch-l3b|COMPLETED|600|gres/gpu=1|2026-12-11T11:00:00"])
    if abs(t3["used"]["rv44"] + t3["held"]["rv44"] - (0.5 + 600 / 3600 + 22 / 60)) > 1e-9:
        bad.append("a job between the reads must count twice")
    refuses(lambda: tally(["7 pr-rv44-x RUNNING"], []), "an squeue row without its fields")
    refuses(lambda: tally([], ["8|pr-rv44-x|COMPLETED|abc|gres/gpu=1|x"]), "an sacct row without elapsed seconds")
    tu = tally([], ["9|pr-rv44-cpilot-x|COMPLETED|3600|gres/gpu=1|2026-12-11T09:00:00"])  # pilots used 1.0
    tasks = [(("batch", "l31b"), 0.25), (("batch", "l3b"), 0.25), (("batch", "mn"), 0.35), (("batch", "q7b"), 0.25)]
    lab, cuts, s = release(tu, tasks)  # 1.0 + 1.1 = 2.1 > 2: q7b cut -> 1.85 fits
    if lab != "RELEASE WITHOUT batch q7b" or not s["fits"]:
        bad.append(f"release: {lab} {s}")
    lab2, _, _ = release(tu, [(k, v * 0.5) for k, v in tasks])
    if lab2 != "RELEASE ALL":
        bad.append(f"release at half: {lab2}")
    lab3, cuts3, _ = release(tu, [(k, v * 3) for k, v in tasks])
    if lab3 != "NOT RELEASED FOR BUDGET" or any(c in NEVER_CUT for c in cuts3):
        bad.append(f"release beyond the cap: {lab3} {cuts3}")
    if listed(["1|pr-rv44-cbatch-mn|PENDING|0:25:00", "2|pr-rv44stub-dry|RUNNING", "3|pr-rv43-b1|RUNNING"]) != ["1|pr-rv44-cbatch-mn|PENDING|0:25:00"]:
        bad.append("round jobs listed")
    if bad:
        raise SystemExit(f"budget_rv44 SELF-TEST FAILS: {bad}")
    print(f"budget_rv44 SELF-TEST PASSES (budget_rv42.py {RV42_MD5}; this file {hashlib.md5(Path(__file__).read_bytes()).hexdigest()}): "
          "stub and fin- jobs count zero; round cap 2 (1.5 more fits, 1.51 refused); the football 80 refused through others' use plus "
          f"the held 8.834; a job between the reads counted twice; unreadable rows refused; release cuts only q7b, never a counted batch ({lab})")


def main():
    argv = sys.argv[1:]
    need(hashlib.md5(Path(G.__file__).read_bytes()).hexdigest() == RV42_MD5, f"budget_rv42.py is not {RV42_MD5}")
    if "--self-test" in argv:
        self_test()
        return 0
    try:
        sq, sa = G.read_cluster()
        t = tally(sq, sa)
        if "--release" in argv:
            ls = listed(sq)
            if ls:
                print(f"REFUSED: the release waits until squeue lists no {ROUND}* job ({len(ls)} listed, e.g. {ls[0]})")
                return 3
            lab, cuts, s = release(t, read_limits(argv[argv.index("--release") + 1]))
            print(f"used {t['used']}, held {t['held']}; {lab}: round {s['round_sum']:.2f} of 2, football {s['football_sum']:.2f} of 80")
            return 1 if lab.startswith("NOT") else 0
        new = float(argv[argv.index("--new-hours") + 1])
        s = sums(t, new)
        print(f"GPU-hours used {t['used']}, held {t['held']}; rv44: {s['round_sum']:.2f} of 2; football: {s['football_sum']:.2f} of 80 "
              f"(rv43 and rv45 held at {OTHER_HOLDS}): {'FITS' if s['fits'] else 'REFUSED'}")
        return 0 if s["fits"] else 1
    except (Refused, G.subprocess.CalledProcessError, OSError, ValueError, IndexError) as e:
        print(f"REFUSED: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
