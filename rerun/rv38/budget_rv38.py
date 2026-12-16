"""Round rv38's use of the shared Dec 7 GPU-hour guard (notes/predictions_rv38_answerform.md, "The guard", "Release rule and cut
order"). The shared guard, budget_dec7.py (md5 d47a47cc5426f024797e85148a68f34f, also pinned by rounds rv37 and rv39), is imported
unchanged for its tally of used, held and reserved GPU-hours. This wrapper adds what rv38 needs:

  - this round's cap is 32 GPU-hours, whatever the shared file's own formula gives (min(55, 80 - 10 - 12.5) = 55);
  - the football 80: every football job (names starting "pr-"), plus every reservation in the shared ledger held by another round,
    plus the earnings form stage's 20 (conditional on the finance probe, so held as a reservation), plus the new jobs, at most 80.
    The finance probe's jobs (names starting "fin-rv40-") are not "pr-" jobs and count only against their own 20;
  - the cluster read in the safe order: squeue first, then sacct, so a job that ends between the two reads is counted twice (once
    held at its full limit, once used), never missed. "Used" counts only ended jobs (the shared tally skips running and pending rows);
  - the release rule (before batch 1, and again before batches 2 and 3): used + the batches left at their prices, the last one counted
    as the guard will hold it (the sum of its restated limits: 1.3 x each run's price plus 10 minutes of staging, rounded up to the
    minute, at least 20 minutes; never less than 1.3 x its price plus 10 minutes per task), at most 32 (and inside the 80); if not,
    seed 44 of W is cut, then seed 44 of T, each across all four models.

    python budget_rv38.py --stage S --new-hours H        the two sums for a new rv38 submission (exit 0 fits, 1 refused)
    python budget_rv38.py --release --left P1[,P2[,P3]] --last-tasks N --w44 PW --w44-tasks NW --t44 PT --t44-tasks NT
                              [--last-held H --w44-held HW --t44-held HT]
                                                         prints RELEASE ALL, RELEASE WITHOUT W SEED 44, RELEASE WITHOUT W AND T SEED 44
                                                         or NOT RELEASED FOR BUDGET (exit 0, 0, 0, 1); P = the batches left at their
                                                         restated prices (the last is seed 44's batch), N its task count, PW and PT
                                                         the prices of seed 44's W and T runs and NW, NT their task counts; H, HW, HT
                                                         the GPU-hours of seed 44's restated limits (all, W, T), as read_rv38.py
                                                         reprice prints them
    python budget_rv38.py --self-test                    made-up rows, with cases that must refuse; raises on any failure
Every check raises explicitly (never assert, which python -O strips).
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARED_MD5 = "d47a47cc5426f024797e85148a68f34f"
for cand in (HERE.parent, HERE.parent.parent / "code", HERE.parent.parent):  # the cluster: code/rv38 -> code; the repo: rerun/rv38 -> rerun
    if (cand / "budget_dec7.py").exists():
        sys.path.insert(0, str(cand))
        break
import budget_dec7 as B  # noqa: E402

if hashlib.md5(Path(B.__file__).read_bytes()).hexdigest() != SHARED_MD5:
    raise SystemExit(f"{B.__file__} is not the registered shared guard (md5 {SHARED_MD5})")

ROUND = "rv38"
CAP = 32.0
FOOTBALL = 80.0
EARNINGS_STAGE = 20.0  # the owner's Dec 8 conditional earnings form stage, held as a reservation inside the 80
STAGES = ("pilot", "b1", "b2", "b3")
STAGING_H = 10 / 60
LAST_FACTOR = 1.3


class Refused(Exception):
    pass


def need(cond, msg):
    if not cond:
        raise Refused(msg)


def sums(t: dict, new: float) -> dict:
    """The two sums for a new rv38 submission of `new` GPU-hours, from a shared tally t."""
    own = t["used"][ROUND] + t["held"][ROUND] + new
    others_res = sum(v for r, v in t["reservation_left"].items() if r != ROUND)
    total = sum(t["used"].values()) + sum(t["held"].values()) + others_res + EARNINGS_STAGE + new
    return {"round_sum": own, "cap": CAP, "football_sum": total, "football_limit": FOOTBALL,
            "fits": own <= CAP + 1e-9 and total <= FOOTBALL + 1e-9, "earnings_stage_held": EARNINGS_STAGE,
            "other_reservations": others_res}


def release(t: dict, left: list, last_tasks: int, w44: float, w44_tasks: int, t44: float, t44_tasks: int, held=None) -> tuple:
    """The release rule. left: the prices of the batches left, the last being seed 44's batch, counted as the guard will hold it:
    1.3 x its price plus 10 minutes of staging per task, or, when held = (all, W, T) GPU-hours of its restated limits is given (the
    rounding and the floor included), that sum if larger. Returns (label, need)."""
    need(len(left) >= 1 and all(x >= 0 for x in left), "give the prices of the batches left")
    need(held is None or (len(held) == 3 and all(x >= 0 for x in held) and held[0] >= held[1] + held[2] - 1e-9),
         "give the held limits of seed 44's batch, its W runs and its T runs")
    used = t["used"][ROUND] + t["held"][ROUND]
    tries = (("RELEASE ALL", 0.0, 0, 0.0), ("RELEASE WITHOUT W SEED 44", w44, w44_tasks, held[1] if held else 0.0),
             ("RELEASE WITHOUT W AND T SEED 44", w44 + t44, w44_tasks + t44_tasks, (held[1] + held[2]) if held else 0.0))
    last = 0.0
    for label, cut, ncut, cut_held in tries:
        last = LAST_FACTOR * (left[-1] - cut) + STAGING_H * (last_tasks - ncut)
        if held is not None:
            last = max(last, held[0] - cut_held)
        total_need = used + sum(left[:-1]) + last
        s = sums(t, total_need - used)
        if s["fits"]:
            return label, total_need
    return "NOT RELEASED FOR BUDGET", used + sum(left[:-1]) + last


def read_cluster():
    """squeue first, then sacct (a job ending in between is counted twice, the safe error)."""
    sq = subprocess.run(["squeue", "-u", "zf93", "-r", "-h", "-o", "%i|%j|%T|%l|%b|%V"], capture_output=True, text=True,
                        check=True).stdout.splitlines()
    sa = subprocess.run(["sacct", "-u", "zf93", "-n", "-P", "-X", "-S", B.SINCE, "-o",
                         "JobID,JobName%80,State,ElapsedRaw,AllocTRES%120,Submit"], capture_output=True, text=True,
                        check=True).stdout.splitlines()
    return sa, sq


def load_ledger(path):
    return json.load(open(path)) if os.path.exists(path) else {"reservations": {}, "log": []}


def self_test() -> None:
    bad = []

    def chk(cond, msg):
        if not cond:
            bad.append(msg)
    L0 = {}
    # 1. rv37 6.881 used, rv39 1.073 used; rv38 has used 20 and holds 10: a new 2.5 passes 32 (32.5), which the shared cap of 55 allows
    sa = ["1|pr-rv37-b2|COMPLETED|24772|cpu=8,gres/gpu=1,mem=64G|2026-12-07T13:00:00",
          "2|pr-rv39-g0|COMPLETED|3863|cpu=8,gres/gpu=1|2026-12-07T15:00:00",
          "3|pr-rv38-b1|COMPLETED|72000|cpu=8,gres/gpu=1|2026-12-08T09:00:00",
          "4|pr-rv38stub-dry|COMPLETED|999999|cpu=2,mem=4G|2026-12-08T05:00:00",
          "5|fin-rv40-pilot|COMPLETED|72000|cpu=8,gres/gpu=1|2026-12-08T09:00:00",
          "6|pr-rv38-cpu|COMPLETED|99999|cpu=16,mem=64G|2026-12-08T05:00:00"]
    sq = ["7_0|pr-rv38-b2|RUNNING|5:00:00|gres/gpu:a5000:1|2026-12-08T10:00:00",
          "7_1|pr-rv38-b2|PENDING|5:00:00|gres/gpu:a5000:1|2026-12-08T10:00:00",
          "8|someone-else|PENDING|5:00:00|gres/gpu:1|2026-12-08T10:00:00"]
    t = B.tally(sa, sq, L0)
    chk(abs(t["used"]["rv38"] - 20.0) < 1e-9 and abs(t["held"]["rv38"] - 10.0) < 1e-9, f"tally {t}")
    chk(B.check(t, "rv38", 2.5)["fits"], "the shared guard alone should allow 32.5 under its cap of 55 (the fault this wrapper fixes)")
    chk(not sums(t, 2.5)["fits"] and sums(t, 2.0)["fits"], f"cap 32: {sums(t, 2.5)}, {sums(t, 2.0)}")
    # the finance probe's job (fin-rv40-) and CPU or stub jobs count zero
    chk(abs(sum(t["used"].values()) - (24772 + 3863 + 72000) / 3600) < 1e-9, f"used {t['used']}")
    # 2. fits 32 but passes 80 through other rounds' use and the earnings stage's 20: others used 40 (a later football round), rv38 10
    sa2 = ["1|pr-rv37-b2|COMPLETED|24772|gres/gpu=1|2026-12-07T13:00:00", "2|pr-rv39-g0|COMPLETED|3863|gres/gpu=1|2026-12-07T15:00:00",
           "3|pr-rv38-b1|COMPLETED|36000|gres/gpu=1|2026-12-08T09:00:00", "9|pr-later-round|COMPLETED|144000|gres/gpu=1|2026-12-08T09:00:00"]
    t2 = B.tally(sa2, [], L0)
    s2 = sums(t2, 5.0)  # rv38 15 of 32; football 6.881 + 1.073 + 10 + 40 + 20 + 5 = 82.95
    chk(s2["round_sum"] <= CAP and s2["football_sum"] > FOOTBALL and not s2["fits"], f"80 through others: {s2}")
    chk(sums(t2, 2.0)["fits"], f"80 with a new 2.0: {sums(t2, 2.0)}")
    # without the earnings stage's reservation the same 5.0 would fit: the reservation must bind
    chk(s2["football_sum"] - EARNINGS_STAGE <= FOOTBALL, "the earnings stage's 20 must be what refuses case 2")
    # a reservation of another round in the ledger counts for rv38
    L1 = {"reservations": {"rv39": {"hours": 6.0, "since": "2026-12-08T00:00:00"}}}
    t3 = B.tally(sa2, [], L1)
    chk(not sums(t3, 0.5)["fits"] and sums(t2, 0.5)["fits"], f"another round's reservation: {sums(t3, 0.5)}")
    # 3. a job RUNNING in the squeue read and COMPLETED in the sacct read is counted in both, never in neither
    sq4 = ["10_0|pr-rv38-b1|RUNNING|1:00:00|gres/gpu:a5000:1|2026-12-08T09:00:00"]
    sa4 = ["10_0|pr-rv38-b1|COMPLETED|1800|gres/gpu=1|2026-12-08T09:00:00"]
    t4 = B.tally(sa4, sq4, L0)
    chk(abs(t4["used"]["rv38"] - 0.5) < 1e-9 and abs(t4["held"]["rv38"] - 1.0) < 1e-9, f"race: {t4['used']['rv38']}, {t4['held']['rv38']}")
    # a running job's sacct row is skipped (counted once, at its full limit, as held)
    t5 = B.tally(["10_0|pr-rv38-b1|RUNNING|1800|gres/gpu=1|2026-12-08T09:00:00"], sq4, L0)
    chk(t5["used"]["rv38"] == 0.0 and abs(t5["held"]["rv38"] - 1.0) < 1e-9, f"running counted once: {t5}")
    # 4. the safe order in this file's own source: squeue before sacct
    src = inspect.getsource(read_cluster)
    chk(0 <= src.find('"squeue"') < src.find('"sacct"'), "read_cluster must call squeue before sacct")
    # 5. the release rule on the registered prices (rerun/rv38/price_rv38.py): pilot used 3.48 (measured) or 4.08 (worst)
    def used_t(h):
        return B.tally([f"1|pr-rv37-b2|COMPLETED|24772|gres/gpu=1|2026-12-07T13:00:00",
                        f"2|pr-rv39-g0|COMPLETED|3863|gres/gpu=1|2026-12-07T15:00:00",
                        f"3|pr-rv38-pilot|COMPLETED|{round(h * 3600)}|gres/gpu=1|2026-12-08T08:00:00"], [], L0)
    cases = [("measured", 3.48, [6.66, 7.97, 7.97], 14, 2.23, 4, 2.03, 4, "RELEASE ALL", 30.80),
             ("measured+contingency", 3.48, [7.52, 8.83, 8.83], 16, 2.23, 4, 2.03, 4, "RELEASE WITHOUT W SEED 44", 30.41),
             ("worst", 4.08, [8.27, 9.84, 9.84], 14, 2.71, 4, 2.46, 4, "RELEASE WITHOUT W AND T SEED 44", 29.26),
             ("worst+contingency", 4.08, [9.13, 10.70, 10.70], 16, 2.71, 4, 2.46, 4, "NOT RELEASED FOR BUDGET", 32.44)]
    for name, pl, left, n3, w, nw, tt, nt, want, want_need in cases:
        lab, nd = release(used_t(pl), left, n3, w, nw, tt, nt)
        chk(lab == want and abs(nd - want_need) < 0.02, f"release {name}: {lab} {nd:.2f}, want {want} {want_need}")
    # the held limits (rounding and floor) bind when larger: the measured case, whose 1.3 x price path gives 30.80, refused at 32 by
    # held limits of 12.5 for seed 44 (3.48 + 6.66 + 7.97 + 12.5 = 30.61 fits; 14.0 gives 32.11, so W is cut: 32.11 - 3.0 = 29.11)
    lab, nd = release(used_t(3.48), [6.66, 7.97, 7.97], 14, 2.23, 4, 2.03, 4, held=(12.5, 2.9, 2.6))
    chk(lab == "RELEASE ALL" and abs(nd - 30.80) < 0.02, f"held smaller than the formula: {lab} {nd:.2f}")
    lab, nd = release(used_t(3.48), [6.66, 7.97, 7.97], 14, 2.23, 4, 2.03, 4, held=(14.0, 3.0, 2.6))
    chk(lab == "RELEASE WITHOUT W SEED 44" and abs(nd - 29.11) < 0.02, f"held larger than the formula: {lab} {nd:.2f}")
    try:
        release(used_t(3.48), [6.66, 7.97, 7.97], 14, 2.23, 4, 2.03, 4, held=(1.0, 3.0, 2.6))
        bad.append("held limits smaller than their W and T parts were not refused")
    except Refused:
        pass
    # broken on purpose: a release with no batches left is refused
    try:
        release(used_t(3.48), [], 14, 1, 4, 1, 4)
        bad.append("an empty release was not refused")
    except Refused:
        pass
    if bad:
        raise SystemExit(f"budget_rv38 SELF-TEST FAILS: {bad}")
    print(f"budget_rv38 SELF-TEST PASSES (shared guard {SHARED_MD5}; this file {hashlib.md5(Path(__file__).read_bytes()).hexdigest()}): "
          "cap 32 over the shared 55, the football 80 with the earnings stage's 20 and other reservations, the squeue-then-sacct race "
          "counted twice, the source order, the four registered release labels, the held limits of the last batch")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=STAGES)
    ap.add_argument("--new-hours", type=float)
    ap.add_argument("--release", action="store_true")
    ap.add_argument("--left", default="")
    ap.add_argument("--last-tasks", type=int, default=0)
    ap.add_argument("--w44", type=float, default=0.0)
    ap.add_argument("--w44-tasks", type=int, default=0)
    ap.add_argument("--t44", type=float, default=0.0)
    ap.add_argument("--t44-tasks", type=int, default=0)
    ap.add_argument("--last-held", type=float, default=None)
    ap.add_argument("--w44-held", type=float, default=None)
    ap.add_argument("--t44-held", type=float, default=None)
    ap.add_argument("--ledger", default=os.path.join(B.W, "budget_dec7_ledger.json"))
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return 0
    t = B.tally(*read_cluster(), load_ledger(a.ledger))
    print("GPU-hours used:", {k: round(v, 3) for k, v in t["used"].items()}, "held:", {k: round(v, 3) for k, v in t["held"].items()},
          "reserved (left):", {k: round(v, 3) for k, v in t["reservation_left"].items()}, f"earnings stage held {EARNINGS_STAGE}")
    if a.release:
        left = [float(x) for x in a.left.split(",") if x.strip()]
        hl = (a.last_held, a.w44_held, a.t44_held)
        if any(x is not None for x in hl) and not all(x is not None for x in hl):
            ap.error("give all three of --last-held, --w44-held and --t44-held, or none")
        lab, nd = release(t, left, a.last_tasks, a.w44, a.w44_tasks, a.t44, a.t44_tasks, None if hl[0] is None else hl)
        print(f"release sum {nd:.2f} of {CAP:.0f}: {lab}")
        return 1 if lab.startswith("NOT RELEASED") else 0
    if a.stage is None or a.new_hours is None:
        ap.error("give --stage and --new-hours, or --release, or --self-test")
    s = sums(t, a.new_hours)
    print(f"rv38 {a.stage}: round sum {s['round_sum']:.2f} of {CAP:.0f}; football {s['football_sum']:.2f} of {FOOTBALL:.0f} "
          f"(earnings stage {EARNINGS_STAGE:.0f} and other reservations {s['other_reservations']:.2f} held): "
          f"{'FITS' if s['fits'] else 'REFUSED'}")
    return 0 if s["fits"] else 1


if __name__ == "__main__":
    sys.exit(main())
