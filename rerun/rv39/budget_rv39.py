"""Round rv39's use of the shared Dec 7 GPU-hour guard (notes/predictions_rv39_pit_remedy.md, revision 4: The limit, What goes first,
Prices). The shared guard, budget_dec7.py (md5 d47a47cc5426f024797e85148a68f34f, also pinned by rounds rv37 and rv38), is used unchanged:
its tally of used, held and reserved GPU-hours, its check of the two sums and its release rule. This wrapper adds what rv39 needs:

  - the cap by stage (third review, B2): 10 GPU-hours for every stage before batch 3 (g0 g1 repro b1 b2), whatever the ledger says;
    12.5 for g3 and b3, and only once the ledger holds the owner's yes to batch 3 (key rv39_cap_12_5);
  - the release rule before batch 1 at the fixed cap of 10, and batch 3's release after batch 2 at 12.5;
  - the price formula from the pilots' measured rates (third review, M1): the coordinator applies it to G1's job logs;
  - the owner's yes to batch 3 written into the ledger with its time and words, refused once any batch-1 job exists (minor 5);
  - batch 3's other release conditions read from the checks folder (minor 11);
  - the cluster read in the safe order: squeue first, then sacct, so a job that ends between the two reads is counted twice, never
    missed (minor 4).

    python budget_rv39.py --stage S --new-hours H                  the two sums for a new rv39 submission (exit 0 fits, 1 refused)
    python budget_rv39.py --release PRICE_B12 --drop-price P180     before batch 1: RELEASE ALL / RELEASE WITHOUT THE OTHER 180 OF 2025-26 /
                                                                    NOT RELEASED FOR BUDGET BEFORE BATCH 1 (exit 0, 0, 1), cap 10
    python budget_rv39.py --release-b3 PRICE_B3                     after batch 2: RELEASE BATCH 3 / BATCH 3 NOT RUN (BUDGET) (exit 0, 1)
    python budget_rv39.py --price S T3 A3 [--drop25]                the registered prices from staging S, three trainings at once T3 and
                                                                    three 200-answer processes at once A3 (seconds)
    python budget_rv39.py --price-from-logs LOG [LOG ...]           the same, with S, T3 and A3 read from G1's job logs (the larger value
                                                                    of the two vintages for each)
    python budget_rv39.py --owner-yes "WORDS"                      write the owner's yes to batch 3 (time and words) into the ledger
    python budget_rv39.py --b3-ready --checks DIR [--stage b3]      batch 3's release conditions besides the budget (exit 0 ready, 1 not)
    python budget_rv39.py --self-test                               the arithmetic on made-up rows, with cases that must refuse
Ledger: the shared one, $W/budget_dec7_ledger.json (or --ledger).
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARED_MD5 = "d47a47cc5426f024797e85148a68f34f"
for cand in (HERE.parent.parent / "code", HERE.parent):  # the cluster ($W/rv39/code -> $W/code) or the repo (rerun/rv39 -> rerun)
    if (cand / "budget_dec7.py").exists():
        sys.path.insert(0, str(cand))
        break
import budget_dec7 as B  # noqa: E402

assert hashlib.md5(Path(B.__file__).read_bytes()).hexdigest() == SHARED_MD5, f"{B.__file__} is not the registered shared guard"

ROUND = "rv39"
CAP, CAP_B3, RESERVE = 10.0, 12.5, 0.4
STAGES = ("g0", "g1", "repro", "b1", "b2", "g3", "b3")
# answers per adapter and test (rows of each test file)
ROWS = {"test_known19": 200, "test_rest19": 180, "test_known25": 200, "test_rest25": 180, "test_known15": 200}
TESTS4 = ("test_known19", "test_rest19", "test_known25", "test_rest25")
TESTS3 = ("test_known19", "test_rest19", "test_known25")  # DROP25: the other 180 of 2025-26 dropped
# the batches' tasks, as rv39_job.sbatch runs them: (adapters answering, adapters trained in the task)
B1_TASKS = [(4, 1)] * 2              # per vintage: the unknown-fake seed-42 adapter is trained (G1 trained the other three), four answer
B2_TASKS = [(3, 3), (3, 3), (2, 2)] * 2  # per vintage: seeds 43-44, eight adapters in tasks of 3, 3 and 2, each trained together
B3_TASKS = [(12, 0)] * 2             # per vintage: twelve adapters answer test_known15, nothing trained


def cap(stage: str, ledger: dict) -> float:
    if stage not in STAGES:
        raise ValueError(f"stage {stage}")
    return CAP_B3 if stage in ("g3", "b3") and ledger.get("rv39_cap_12_5") else CAP


def with_cap(t: dict, c: float) -> dict:
    t2 = dict(t)
    t2["caps"] = dict(t["caps"], rv39=c)
    return t2


def check(t: dict, stage: str, new: float, ledger: dict) -> dict:
    return B.check(with_cap(t, cap(stage, ledger)), ROUND, new)


def release(t: dict, price: float, drop_price: float, reserve: float = RESERVE) -> str:
    """What goes first (before batch 1), always at the cap of 10: the full batches 1-2, else without the other 180 of 2025-26 if either
    sum fails, else not released. Each sum: used + held (+ others' reservations for the 80) + 1.25 x price + the reserve."""
    return B.release(with_cap(t, CAP), ROUND, price, drop_price, reserve)


def release_b3(t: dict, price: float, ledger: dict) -> str:
    """Batch 3 after batch 2, at 12.5 (only with the owner's yes): used + held + 1.25 x price within 12.5 and within the 80."""
    if not ledger.get("rv39_cap_12_5"):
        return "BATCH 3 NOT RUN (NO OWNER'S YES)"
    need = 1.25 * price
    own = t["used"][ROUND] + t["held"][ROUND] + need
    total = sum(t["used"].values()) + sum(t["held"].values()) + sum(v for r, v in t["reservation_left"].items() if r != ROUND) + need
    return "RELEASE BATCH 3" if own <= CAP_B3 + 1e-9 and total <= B.LIMIT + 1e-9 else "BATCH 3 NOT RUN (BUDGET)"


# ---- prices ---------------------------------------------------------------------------------------------------------------------
def task_seconds(S: float, T3: float, A3: float, n_answer: int, n_train: int, tests, slots: int = 3) -> float:
    """One task: staging S; T3 if it trains anything (G1's time for its three trainings; a task trains at most three, so one or two
    are priced as three, an upper bound); answers `slots` processes at once (three; two under the bfloat16 fallback): rounds =
    (answers in the task) / (200 x slots), plus half a round when the number of answer files is not a multiple of `slots` (the last
    files run with fewer at once, each faster); A3 seconds per round (G1's time for `slots` 200-answer processes at once)."""
    rows = n_answer * sum(ROWS[t] for t in tests)
    files = n_answer * len(tests)
    rounds = rows / (200 * slots) + (0.5 if files % slots else 0.0)
    return S + (T3 if n_train else 0.0) + A3 * rounds


def prices(S: float, T3: float, A3: float, drop25: bool = False, slots: int = 3) -> dict:
    tests = TESTS3 if drop25 else TESTS4
    b1 = [task_seconds(S, T3, A3, n, k, tests, slots) / 3600 for n, k in B1_TASKS]
    b2 = [task_seconds(S, T3, A3, n, k, tests, slots) / 3600 for n, k in B2_TASKS]
    b3 = [task_seconds(S, T3, A3, n, k, ("test_known15",), slots) / 3600 for n, k in B3_TASKS]
    return {"b1_task": b1[0], "b2_task_3": b2[0], "b2_task_2": b2[2], "b3_task": b3[0], "b1": sum(b1), "b2": sum(b2),
            "b12": sum(b1) + sum(b2), "b3_answers": sum(b3)}


def from_logs(paths) -> tuple:
    """S, T3, A3 and the answer slots from G1's job logs (the larger value of the two vintages for each)."""
    S = T3 = A3 = 0.0
    slots = set()
    for p in paths:
        s = Path(p).read_text()
        st = [int(x) for x in re.findall(r"^STAGE SECONDS (\d+)", s, re.M)]
        tr = [int(x) for x in re.findall(r"^TRAIN SECONDS (\d+) \(3 (?:at once|one after another)\)", s, re.M)]
        an = re.findall(r"^ANSWER3 SECONDS (\d+) \((\d) at once", s, re.M)
        if not (st and tr and an):
            raise SystemExit(f"{p}: no STAGE / TRAIN (3 ...) / ANSWER3 SECONDS line")
        S, T3, A3 = max(S, *st), max(T3, *tr), max(A3, *(int(x) for x, _ in an))
        slots |= {int(k) for _, k in an}
    if len(slots) != 1:
        raise SystemExit(f"the two pilots answered with different numbers of processes at once: {slots}")
    return S, T3, A3, slots.pop()


def show_prices(S, T3, A3, slots=3):
    full, drop = prices(S, T3, A3, slots=slots), prices(S, T3, A3, True, slots)
    print(f"rates: staging {S:.0f} s, G1's three trainings {T3:.0f} s, {slots} 200-answer processes at once {A3:.0f} s")
    print(f"batch 1: {full['b1']:.3f} GPU-hours (per task {full['b1_task']:.3f}; limit at most 1.5 x); batch 2: {full['b2']:.3f} "
          f"(tasks of three {full['b2_task_3']:.3f}, of two {full['b2_task_2']:.3f}); batches 1-2 {full['b12']:.3f}")
    print(f"without the other 180 of 2025-26: batch 1 {drop['b1']:.3f} (per task {drop['b1_task']:.3f}), batch 2 {drop['b2']:.3f} "
          f"(tasks {drop['b2_task_3']:.3f}, {drop['b2_task_2']:.3f}); batches 1-2 {drop['b12']:.3f}; drop price {full['b12'] - drop['b12']:.3f}")
    print(f"batch 3 answers: {full['b3_answers']:.3f} (per task {full['b3_task']:.3f}), plus G3's two probe jobs (limits 2 x 0:30:00)")
    print(f"release command: budget_rv39.py --release {full['b12']:.3f} --drop-price {full['b12'] - drop['b12']:.3f}")
    return full, drop


# ---- the cluster, the ledger --------------------------------------------------------------------------------------------------
def read_cluster():
    """squeue first, then sacct (a job ending in between is counted twice, the safe error)."""
    sq = subprocess.run(["squeue", "-u", "zf93", "-r", "-h", "-o", "%i|%j|%T|%l|%b|%V"], capture_output=True, text=True, check=True).stdout.splitlines()
    sa = subprocess.run(["sacct", "-u", "zf93", "-n", "-P", "-X", "-S", B.SINCE, "-o", "JobID,JobName%80,State,ElapsedRaw,AllocTRES%120,Submit"],
                        capture_output=True, text=True, check=True).stdout.splitlines()
    return sa, sq


def b1_jobs(sa, sq):
    """Submit times of every pr-rv39-b1 job in sacct or squeue (any state)."""
    out = []
    for line in sa:
        p = line.split("|")
        if len(p) >= 6 and p[1].strip() == "pr-rv39-b1":
            out.append(p[5])
    for line in sq:
        p = line.split("|")
        if len(p) >= 6 and p[1].strip() == "pr-rv39-b1":
            out.append(p[5])
    return out


def load_ledger(path):
    return json.load(open(path)) if os.path.exists(path) else {"reservations": {}, "log": []}


def save_ledger(ledger, path):
    tmp = path + ".part"
    json.dump(ledger, open(tmp, "w"), indent=1)
    os.replace(tmp, path)


def owner_yes(ledger, words, sa, sq, now):
    if ledger.get("rv39_cap_12_5"):
        return False, f"already recorded: {ledger['rv39_cap_12_5']}"
    if b1_jobs(sa, sq):
        return False, "REFUSED: a batch-1 job of rv39 exists; the owner's yes must be recorded before batch 1 starts (registered)"
    if not words.strip():
        return False, "REFUSED: give the owner's words"
    ledger["rv39_cap_12_5"] = {"time": now, "words": words}
    ledger.setdefault("log", []).append({"time": now, "round": ROUND, "owner_yes_batch3": words})
    return True, f"recorded the owner's yes to batch 3 at {now}"


def b3_ready(ledger, checks, sa, sq, stage):
    """Batch 3's release conditions besides the budget: the owner's yes recorded before the first batch-1 job; G0 passed; every
    batch-1 and batch-2 adapter's check file present with no integrity failure; and, for b3, G3 passed."""
    why = []
    y = ledger.get("rv39_cap_12_5")
    if not y:
        why.append("no owner's yes in the ledger")
    else:
        first = min(b1_jobs(sa, sq), default=None)
        if first and not (B.parse_time(y.get("time", "")) and B.parse_time(first) and B.parse_time(y["time"]) < B.parse_time(first)):
            why.append(f"the owner's yes ({y.get('time')}) is not before the first batch-1 job ({first})")
    c = Path(checks)
    g0 = c / "g0_reading.json"
    if not g0.exists() or json.load(open(g0)).get("label") != "G0 passed":
        why.append("G0 has not passed (rv39/results/checks/g0_reading.json)")
    for stg, n in (("b1", 8), ("b2", 16)):
        fs = sorted(glob.glob(str(c / f"{stg}_v*_*_s*.json")))
        if len(fs) != n:
            why.append(f"{stg}: {len(fs)} adapter check files, want {n}")
        bad = [Path(f).name for f in fs if json.load(open(f)).get("integrity")]
        if bad:
            why.append(f"{stg}: integrity failures in {bad[:3]}")
    if stage == "b3":
        g3 = c / "g3_reading.json"
        if not g3.exists() or json.load(open(g3)).get("label") != "G3 passed":
            why.append("G3 has not passed (rv39/results/checks/g3_reading.json)")
    return not why, why


# ---- self-test ----------------------------------------------------------------------------------------------------------------
def self_test() -> None:
    import tempfile
    L0, LY = {}, {"rv39_cap_12_5": {"time": "2026-12-07T09:00:00", "words": "yes"}}
    used16 = B.tally(["1|pr-rv39-g0|COMPLETED|5760|gres/gpu=1|2026-12-07T08:00:00"], [], L0)  # 1.6 GPU-hours used by G0 and G1
    # B2: the release rule is the registered one (cap 10) whatever the ledger says; the third review's four rows
    for price, drop, want in ((7.0, 1.1, "RELEASE WITHOUT THE OTHER 180 OF 2025-26"), (8.0, 1.1, "NOT RELEASED FOR BUDGET BEFORE BATCH 1"),
                              (8.5, 1.1, "NOT RELEASED FOR BUDGET BEFORE BATCH 1"), (9.2, 1.8, "NOT RELEASED FOR BUDGET BEFORE BATCH 1"),
                              (5.9, 1.1, "RELEASE ALL")):
        for led in (L0, LY):
            t = B.tally(["1|pr-rv39-g0|COMPLETED|5760|gres/gpu=1|2026-12-07T08:00:00"], [], led)
            got = release(t, price, drop)
            assert got == want, (price, drop, bool(led), got, want)
    # the shared guard alone, with the owner's yes, would release all at 8.0 (the fault B2 found); this wrapper does not
    assert B.release(B.tally(["1|pr-rv39-g0|COMPLETED|5760|gres/gpu=1|2026-12-07T08:00:00"], [], LY), "rv39", 8.0, 1.1) == "RELEASE ALL"
    # B2: stage caps. 1.6 used; a batch-1 or batch-2 submission past 10 is refused even with the owner's yes; g3/b3 get 12.5 only with it
    for stage, led, new, fits in (("b1", LY, 8.4, True), ("b1", LY, 8.5, False), ("b2", LY, 9.0, False), ("g1", LY, 8.5, False),
                                  ("b3", LY, 10.9, True), ("b3", LY, 11.0, False), ("g3", LY, 10.0, True), ("b3", L0, 8.5, False),
                                  ("b3", L0, 8.4, True), ("g0", L0, 8.4, True)):
        c = check(used16, stage, new, led)
        assert c["fits"] == fits, (stage, bool(led), new, c)
    # batch 3's release: 8 used + 1.25 x 3.6 = 12.5 fits at 12.5 with the owner's yes; 3.7 does not; no yes -> not run
    t8 = B.tally(["1|pr-rv39-b2|COMPLETED|28800|gres/gpu=1|2026-12-07T08:00:00"], [], LY)
    assert release_b3(t8, 3.6, LY) == "RELEASE BATCH 3" and release_b3(t8, 3.7, LY) == "BATCH 3 NOT RUN (BUDGET)"
    assert release_b3(t8, 1.0, L0) == "BATCH 3 NOT RUN (NO OWNER'S YES)"
    # minor 6: the drop is tried when only the 80 in all fails too (others use 72; rv39 1.6 + 1.25 x 6 + 0.4 = 9.5 fits 10 but not 80)
    busy = B.tally(["1|pr-rv39-g0|COMPLETED|5760|gres/gpu=1|2026-12-07T08:00:00", "2|pr-rv38-b2|COMPLETED|259200|gres/gpu=1|2026-12-07T08:00:00"],
                   [], L0)
    assert release(busy, 6.0, 1.3) == "RELEASE WITHOUT THE OTHER 180 OF 2025-26", release(busy, 6.0, 1.3)
    # minor 5: the owner's yes is refused once a batch-1 job exists, recorded otherwise, and not twice
    led = {"reservations": {}, "log": []}
    ok, msg = owner_yes(led, "yes to batch 3", [], ["5_0|pr-rv39-b1|PENDING|1:00:00|gres/gpu:a5000:1|2026-12-07T12:00:00"], "2026-12-07T12:30:00")
    assert not ok and "batch-1 job" in msg and "rv39_cap_12_5" not in led
    ok, msg = owner_yes(led, "yes to batch 3", ["4|pr-rv39-g1|COMPLETED|600|gres/gpu=1|2026-12-07T10:00:00"], [], "2026-12-07T11:00:00")
    assert ok and led["rv39_cap_12_5"]["words"] == "yes to batch 3" and led["log"][-1]["owner_yes_batch3"] == "yes to batch 3"
    assert not owner_yes(led, "again", [], [], "2026-12-07T11:05:00")[0]
    # minor 11: batch 3's other conditions
    with tempfile.TemporaryDirectory() as d:
        sa_b1 = ["7_0|pr-rv39-b1|COMPLETED|3600|gres/gpu=1|2026-12-07T12:00:00"]
        ok, why = b3_ready(led, d, sa_b1, [], "b3")
        assert not ok and any("G0" in w for w in why) and any("b1: 0" in w for w in why), why
        json.dump({"label": "G0 passed"}, open(f"{d}/g0_reading.json", "w"))
        json.dump({"label": "G3 passed"}, open(f"{d}/g3_reading.json", "w"))
        for v in ("v18", "v24"):
            for cell in ("known_real", "known_fake", "unknown_real", "unknown_fake"):
                for s in (42, 43, 44):
                    json.dump({"integrity": []}, open(f"{d}/{'b1' if s == 42 else 'b2'}_{v}_{cell}_s{s}.json", "w"))
        assert b3_ready(led, d, sa_b1, [], "b3") == (True, [])
        late = dict(led, rv39_cap_12_5={"time": "2026-12-07T13:00:00", "words": "late"})
        assert not b3_ready(late, d, sa_b1, [], "b3")[0]
        json.dump({"integrity": ["x: parse 90% < 98%"]}, open(f"{d}/b2_v24_known_fake_s43.json", "w"))
        assert not b3_ready(led, d, sa_b1, [], "b3")[0]
        json.dump({"integrity": []}, open(f"{d}/b2_v24_known_fake_s43.json", "w"))
        json.dump({"label": "stopped at G3"}, open(f"{d}/g3_reading.json", "w"))
        assert not b3_ready(led, d, sa_b1, [], "b3")[0] and b3_ready(led, d, sa_b1, [], "g3")[0]
    # M1: the price formula at the registered anchors (staging 120 s, three trainings at once 765 s, three 200-answer processes 920 s)
    p8, d8 = prices(120, 765, 920), prices(120, 765, 920, True)
    assert abs(p8["b1"] - 2 * (120 + 765 + 920 * (3040 / 600 + 0.5)) / 3600) < 1e-12
    assert abs(p8["b2"] - 2 * (2 * (120 + 765 + 920 * 3.8) + (120 + 765 + 920 * (1520 / 600 + 0.5))) / 3600) < 1e-12
    assert abs(d8["b1"] - 2 * (120 + 765 + 920 * 2320 / 600) / 3600) < 1e-12
    assert abs(p8["b3_answers"] - 2 * (120 + 920 * 4) / 3600) < 1e-12
    # under the bfloat16 fallback (two at once): rounds of 400 answers, half a round when the files are odd
    f2 = prices(120, 765, 920, slots=2)
    assert abs(f2["b1"] - 2 * (120 + 765 + 920 * 3040 / 400) / 3600) < 1e-12
    assert abs(f2["b2"] - 2 * (2 * (120 + 765 + 920 * 2280 / 400) + (120 + 765 + 920 * 1520 / 400)) / 3600) < 1e-12
    # the log reader
    with tempfile.TemporaryDirectory() as d:
        for i, (s, t3, a3) in enumerate(((118, 700, 500), (125, 650, 540))):
            Path(f"{d}/g1_{i}.out").write_text(f"x\nSTAGE SECONDS {s}\nTRAIN SECONDS {t3} (3 at once) known_real:42\n"
                                               f"ANSWER3 SECONDS {a3} (3 at once; test_unknown19)\n")
        assert from_logs([f"{d}/g1_0.out", f"{d}/g1_1.out"]) == (125, 700, 540, 3)
        Path(f"{d}/bad.out").write_text("STAGE SECONDS 5\n")
        try:
            from_logs([f"{d}/bad.out"])
            raise AssertionError("a log without the three lines was read")
        except SystemExit:
            pass
    # minor 4: squeue is read before sacct
    src = Path(__file__).read_text()
    body = src[src.index("def read_cluster"):src.index("def b1_jobs")]
    assert body.index('"squeue"') < body.index('"sacct"')
    print("SELF-TEST PASSES: B2 (cap 10 for every stage before batch 3, the four rows, 12.5 for g3/b3 only with the owner's yes), batch 3's "
          "release, the drop on either sum, the owner's-yes command, batch 3's conditions, the price formula and the log reader, read order")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=STAGES, default=None)
    ap.add_argument("--new-hours", type=float, default=None)
    ap.add_argument("--release", type=float, default=None)
    ap.add_argument("--drop-price", type=float, default=0.0)
    ap.add_argument("--reserve", type=float, default=RESERVE)
    ap.add_argument("--release-b3", type=float, default=None)
    ap.add_argument("--price", type=float, nargs=3, default=None)
    ap.add_argument("--slots", type=int, default=3)
    ap.add_argument("--price-from-logs", nargs="+", default=None)
    ap.add_argument("--owner-yes", default=None)
    ap.add_argument("--b3-ready", action="store_true")
    ap.add_argument("--checks", default=None)
    ap.add_argument("--ledger", default=os.path.join(B.W, "budget_dec7_ledger.json"))
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return 0
    if a.price:
        show_prices(*a.price, slots=a.slots)
        return 0
    if a.price_from_logs:
        show_prices(*from_logs(a.price_from_logs))
        return 0
    ledger = load_ledger(a.ledger)
    sa, sq = read_cluster()
    now = dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    if a.owner_yes is not None:
        ok, msg = owner_yes(ledger, a.owner_yes, sa, sq, now)
        print(msg)
        if ok:
            save_ledger(ledger, a.ledger)
        return 0 if ok else 1
    if a.b3_ready:
        ok, why = b3_ready(ledger, a.checks, sa, sq, a.stage or "b3")
        print("BATCH 3 CONDITIONS MET" if ok else f"BATCH 3 CONDITIONS NOT MET: {why}")
        return 0 if ok else 1
    t = B.tally(sa, sq, ledger)
    print("GPU-hours used:", {k: round(v, 3) for k, v in t["used"].items()}, "held:", {k: round(v, 3) for k, v in t["held"].items()},
          "reserved (left):", {k: round(v, 3) for k, v in t["reservation_left"].items()})
    if a.release is not None:
        lab = release(t, a.release, a.drop_price, a.reserve)
        print(lab, "(cap 10)")
        return 1 if lab.startswith("NOT RELEASED") else 0
    if a.release_b3 is not None:
        lab = release_b3(t, a.release_b3, ledger)
        print(lab)
        return 0 if lab == "RELEASE BATCH 3" else 1
    if not a.stage:
        ap.error("--stage is required")
    c = check(t, a.stage, a.new_hours or 0.0, ledger)
    print(f"rv39 {a.stage}: round sum {c['round_sum']:.2f} of {c['cap']:.1f}; all rounds {c['total']:.2f} of {B.LIMIT:.0f}: "
          f"{'FITS' if c['fits'] else 'REFUSED'}")
    return 0 if c["fits"] else 1


if __name__ == "__main__":
    sys.exit(main())
