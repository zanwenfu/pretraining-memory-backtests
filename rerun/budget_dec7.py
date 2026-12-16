"""The shared GPU-hour guard for the owner's Dec 7, 2026 approval (80 GPU-hours on the free Duke cluster for PLAN steps 4-5; "yes to
your recommendation", about 1:50 am ET), used by rounds rv37, rv38 and rv39 (notes/predictions_rv37_probes.md,
predictions_rv38_answerform.md, predictions_rv39_pit_remedy.md, "The limit" / "Prices, limits and the guard").

Before every GPU submission the guard adds, from the cluster's own accounting:
  - the GPU-hours used: every finished job of this project since 2026-12-07 00:00 (sacct: elapsed seconds times GPUs);
  - the GPU-hours held: the full time limit times GPUs of every pending or running job (squeue -r, one row per array task);
  - every reservation in the ledger (below), each reduced by what its round has already used or holds since it was written;
  - the new submission's full limit (tasks x hours).
It refuses (exit 1) if that passes the round's cap or 80 in all. A job belongs to this project if its name starts with "pr-"; to round R
if it starts with "pr-R-" (R = rv37, rv38, rv39). Dry-run jobs (a name with "stub") and CPU jobs (no GPU) count zero.

Caps: rv37 10; rv39 10, or 12.5 once the ledger records the owner's yes to batch 3 (key "rv39_cap_12_5" with the approval's words and
time); rv38 min(55, 80 - cap(rv37) - cap(rv39)); every other "pr-" GPU job counts toward the 80 only.

Reservations (rv39, The limit): once its pilots pass and before batch 1, a round writes the GPU-hours its later batches need
(1.25 x the measured price of batches 1-2, plus the 0.4 reserve). Every round's guard counts the reservation as held, so another round
cannot take those hours. It shrinks as the round's own later jobs are submitted (by their used and held hours since the reservation)
and is cleared when the round ends. A new job of the reserving round draws on its own reservation: its round sum is
used + held + max(new, remaining reservation), not their total.

    python budget_dec7.py --round rv39 --new-hours H                       tally; exit 0 if it fits, 1 if not
    python budget_dec7.py --round rv39 --release BATCHES_PRICE --drop-price P180 [--reserve 0.4]
                                                                           rv39's "what goes first" rule before batch 1: prints
                                                                           RELEASE ALL, RELEASE WITHOUT THE OTHER 180 OF 2025-26, or
                                                                           NOT RELEASED FOR BUDGET BEFORE BATCH 1 (exit 0, 0, 1)
    python budget_dec7.py --round rv39 --reserve-set H --note TEXT        write a reservation (the coordinator, after the pilots)
    python budget_dec7.py --round rv39 --reserve-clear --note TEXT        the round ended
    python budget_dec7.py --self-test                                      the arithmetic on made-up rows, with cases that must refuse
Ledger: $W/budget_dec7_ledger.json (W = the dec7 folder), or --ledger. Every change is appended to its "log" list.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys

LIMIT = 80.0
SINCE = "2026-12-07T00:00:00"
ROUNDS = ("rv37", "rv38", "rv39")
W = "/usr/project/xtmp/zf93/parser-rescue-dec7"


def caps(ledger: dict) -> dict:
    c37 = 10.0
    c39 = 12.5 if ledger.get("rv39_cap_12_5") else 10.0
    return {"rv37": c37, "rv39": c39, "rv38": min(55.0, LIMIT - c37 - c39)}


def gpus_alloc(tres: str) -> int:
    m = re.search(r"gres/gpu(?::[a-zA-Z0-9_]+)?=(\d+)", tres or "")
    return int(m.group(1)) if m else 0


def gpus_req(tres: str) -> int:
    m = re.search(r"gpu(?::[a-zA-Z0-9_]+)?:(\d+)", tres or "")
    return int(m.group(1)) if m else 0


def hours(limit: str) -> float:
    """Slurm time [d-]hh:mm:ss, mm:ss or UNLIMITED-free limit in hours."""
    d = 0
    if "-" in limit:
        d, limit = limit.split("-")
    parts = [int(x) for x in limit.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    return int(d) * 24 + parts[0] + parts[1] / 60 + parts[2] / 3600


def round_of(name: str):
    if not name.startswith("pr-") or "stub" in name:
        return None
    for r in ROUNDS:
        if name.startswith(f"pr-{r}-"):
            return r
    return "other"


def parse_time(s: str):
    try:
        return dt.datetime.fromisoformat(s)
    except Exception:
        return None


def tally(sacct_rows: list[str], squeue_rows: list[str], ledger: dict) -> dict:
    """sacct rows: JobID|JobName|State|ElapsedRaw|AllocTRES|Submit; squeue rows: JobID|Name|State|TimeLimit|tres-per-node|SubmitTime."""
    used = {r: 0.0 for r in ROUNDS + ("other",)}
    held = {r: 0.0 for r in ROUNDS + ("other",)}
    since_res = {r: 0.0 for r in ROUNDS}
    res = ledger.get("reservations", {})
    for line in sacct_rows:
        p = line.split("|")
        if len(p) < 6:
            continue
        jid, name, state, el, tres, sub = p[:6]
        r = round_of(name)
        if r is None or state.split()[0] in ("PENDING", "RUNNING", "REQUEUED", "SUSPENDED", "REQUEUE_HOLD", "RESIZING"):
            continue
        h = int(el or 0) * gpus_alloc(tres) / 3600
        used[r] += h
        if r in res and parse_time(sub) and parse_time(sub) >= parse_time(res[r]["since"]):
            since_res[r] += h
    for line in squeue_rows:
        p = line.split("|")
        if len(p) < 6:
            continue
        jid, name, state, tl, tres, sub = p[:6]
        r = round_of(name)
        if r is None:
            continue
        h = hours(tl) * gpus_req(tres)
        held[r] += h
        if r in res and parse_time(sub) and parse_time(sub) >= parse_time(res[r]["since"]):
            since_res[r] += h
    eff = {r: max(0.0, float(res[r]["hours"]) - since_res[r]) if r in res else 0.0 for r in ROUNDS}
    return {"used": used, "held": held, "reservation_left": eff, "caps": caps(ledger)}


def check(t: dict, rnd: str, new: float) -> dict:
    """The two sums for a new submission of `new` GPU-hours by round `rnd`."""
    eff = t["reservation_left"]
    own = t["used"][rnd] + t["held"][rnd] + max(new, eff[rnd])
    total = sum(t["used"].values()) + sum(t["held"].values()) + sum(v for r, v in eff.items() if r != rnd) + max(new, eff[rnd])
    cap = t["caps"][rnd]
    return {"round": rnd, "round_sum": own, "cap": cap, "total": total, "limit": LIMIT,
            "fits": own <= cap + 1e-9 and total <= LIMIT + 1e-9}


# A plain interface for the rounds' own wrappers (rerun/rv37/code/rv37/budget.py imports these): caps without the ledger, the job-name
# prefixes, and decide(used, held, round, new) on per-round sums, with optional reservations left.
CAPS = caps({})
PREFIXES = {r: f"pr-{r}-" for r in ROUNDS}


def decide(used: dict, held: dict, rnd: str, new: float, reserved: dict | None = None, ledger: dict | None = None):
    """(fits, details) for a new submission of `new` GPU-hours by round `rnd`, given per-round used and held GPU-hours."""
    t = {"used": {r: float(used.get(r, 0.0)) for r in ROUNDS + ("other",)},
         "held": {r: float(held.get(r, 0.0)) for r in ROUNDS + ("other",)},
         "reservation_left": {r: float((reserved or {}).get(r, 0.0)) for r in ROUNDS}, "caps": caps(ledger or {})}
    c = check(t, rnd, new)
    return c["fits"], c


def release(t: dict, rnd: str, price: float, drop_price: float, reserve: float = 0.4) -> str:
    """rv39's rule before batch 1 (What goes first): reservation = 1.25 x price of batches 1-2 + reserve; both sums must fit."""
    for label, p in (("RELEASE ALL", price), ("RELEASE WITHOUT THE OTHER 180 OF 2025-26", price - drop_price)):
        need = 1.25 * p + reserve
        own = t["used"][rnd] + t["held"][rnd] + need
        total = sum(t["used"].values()) + sum(t["held"].values()) + sum(v for r, v in t["reservation_left"].items() if r != rnd) + need
        if own <= t["caps"][rnd] + 1e-9 and total <= LIMIT + 1e-9:
            return label
    return "NOT RELEASED FOR BUDGET BEFORE BATCH 1"


def self_test() -> None:
    L0 = {}
    sa = ["1_0|pr-rv39-g0|COMPLETED|3600|billing=8,cpu=8,gres/gpu=1,mem=64G|2026-12-07T08:00:00",
          "2|pr-rv39stub-dry|COMPLETED|999999|cpu=2,mem=4G|2026-12-07T08:00:00",
          "3_1|pr-rv37-b1|FAILED|1800|cpu=8,gres/gpu=1,mem=64G|2026-12-07T09:00:00",
          "4_0|pr-rv38-b1|RUNNING|600|cpu=8,gres/gpu=1|2026-12-07T09:00:00",
          "5|oc18-s2-dry|COMPLETED|99999|gres/gpu=2|2026-12-07T09:00:00",
          "6|pr-dec7-fetch|COMPLETED|9999|cpu=8,mem=32G|2026-12-07T06:00:00",
          "7|pr-rv38-pilot|COMPLETED|7200|gres/gpu=2|2026-12-07T10:00:00"]
    sq = ["4_0|pr-rv38-b1|RUNNING|1:00:00|gres/gpu:a5000:1|2026-12-07T09:00:00",
          "8_0|pr-rv39-b1|PENDING|2:30:00|gres/gpu:a5000:1|2026-12-07T12:00:00",
          "8_1|pr-rv39-b1|PENDING|2:30:00|gres:gpu:a5000:1|2026-12-07T12:00:00",
          "9|pr-rv39stub-x|RUNNING|1-00:00:00|N/A|2026-12-07T12:00:00",
          "10|someone-else|PENDING|5:00:00|gres/gpu:1|2026-12-07T12:00:00"]
    t = tally(sa, sq, L0)
    assert abs(t["used"]["rv39"] - 1.0) < 1e-9 and abs(t["used"]["rv37"] - 0.5) < 1e-9 and abs(t["used"]["rv38"] - 4.0) < 1e-9, t
    assert abs(t["held"]["rv39"] - 5.0) < 1e-9 and abs(t["held"]["rv38"] - 1.0) < 1e-9 and t["used"]["other"] == 0, t
    assert hours("1-02:30:00") == 26.5 and hours("45:00") == 0.75
    assert abs(hours("0:12:00") - 0.2) < 1e-9 and abs(hours("00:00:12") - 12 / 3600) < 1e-12
    assert caps({})["rv38"] == 55.0 and caps({"rv39_cap_12_5": "x"})["rv39"] == 12.5 and caps({"rv39_cap_12_5": "x"})["rv38"] == 55.0
    # round cap: rv39 has 1 used + 5 held = 6; a new 4.0 fits (10.0), 4.5 does not
    assert check(t, "rv39", 4.0)["fits"] and not check(t, "rv39", 4.5)["fits"], (check(t, "rv39", 4.0), check(t, "rv39", 4.5))
    # the 80 in all: rv38's cap is 55, so make the total bind through other rounds' use
    big = tally(sa + ["11|pr-rv38-b2|COMPLETED|180000|gres/gpu=1|2026-12-07T13:00:00",
                      "12|pr-rv37-b2|COMPLETED|25200|gres/gpu=1|2026-12-07T13:00:00",
                      "13|pr-other-finance|COMPLETED|36000|gres/gpu=1|2026-12-07T13:00:00"], sq, L0)
    c = check(big, "rv39", 3.0)
    assert c["round_sum"] <= 10 and c["total"] > 80 and not c["fits"], c  # fits its own cap, not the 80
    # a reservation held by rv39 counts for others, shrinks with rv39's own later jobs, and is drawn on by rv39's new job
    L1 = {"reservations": {"rv39": {"hours": 8.0, "since": "2026-12-07T11:00:00"}}}
    t1 = tally(sa, sq, L1)
    assert abs(t1["reservation_left"]["rv39"] - 3.0) < 1e-9, t1  # 8 - the 5 held by rv39 jobs submitted at 12:00
    assert abs(check(t1, "rv39", 2.0)["round_sum"] - (1 + 5 + 3)) < 1e-9 and check(t1, "rv39", 2.0)["fits"]
    assert abs(check(t1, "rv39", 3.5)["round_sum"] - 9.5) < 1e-9
    other = check(t1, "rv38", 1.0)
    assert abs(other["total"] - (sum(t1["used"].values()) + sum(t1["held"].values()) + 3.0 + 1.0)) < 1e-9, other
    # rv38 near the 80 is refused because of rv39's reservation, and allowed without it
    more = ["11|pr-rv38-b2|COMPLETED|172800|gres/gpu=1|2026-12-07T13:00:00", "12|pr-rv37-b2|COMPLETED|32400|gres/gpu=1|2026-12-07T13:00:00",
            "13|pr-finance-probe|COMPLETED|28800|gres/gpu=1|2026-12-07T13:00:00"]  # rv38 4 + 48 used, 1 held; total 78.5 with a new 2.0
    near, near0 = tally(sa + more, sq, L1), tally(sa + more, sq, L0)
    assert not check(near, "rv38", 2.0)["fits"] and check(near0, "rv38", 2.0)["fits"], (check(near, "rv38", 2.0), check(near0, "rv38", 2.0))
    # rv39's release rule: used 1.6 by G0 and G1 (no held), price 5.9 (expected) fits; 8B-rate price 9.7 does not, even after the drop
    t2 = tally(["1|pr-rv39-g0|COMPLETED|5760|gres/gpu=1|2026-12-07T08:00:00"], [], L0)
    assert release(t2, "rv39", 5.9, 1.1) == "RELEASE ALL", release(t2, "rv39", 5.9, 1.1)
    assert release(t2, "rv39", 7.0, 1.1) == "RELEASE WITHOUT THE OTHER 180 OF 2025-26", release(t2, "rv39", 7.0, 1.1)
    assert release(t2, "rv39", 9.7, 1.8) == "NOT RELEASED FOR BUDGET BEFORE BATCH 1", release(t2, "rv39", 9.7, 1.8)
    # the plain interface agrees with the tally
    z = {r: 0.0 for r in PREFIXES}
    assert decide(dict(z, rv37=8.5), z, "rv37", 1.5)[0] and not decide(dict(z, rv37=8.5), z, "rv37", 1.51)[0]
    assert not decide(dict(z, rv39=1.0), dict(z, rv39=5.0), "rv39", 4.5)[0] and decide(dict(z, rv39=1.0), dict(z, rv39=5.0), "rv39", 4.0)[0]
    assert not decide(dict(z, rv38=55.0, rv37=10.0), dict(z, rv39=6.0), "rv39", 9.5)[0]  # 55 + 10 + 6 + 9.5 > 80 (and > its cap)
    print("SELF-TEST PASSES: round cap, the 80 in all, reservation (held for others, shrinking, drawn on), release labels")


def read_cluster():
    sa = subprocess.run(["sacct", "-u", "zf93", "-n", "-P", "-X", "-S", SINCE, "-o", "JobID,JobName%80,State,ElapsedRaw,AllocTRES%120,Submit"],
                        capture_output=True, text=True, check=True).stdout.splitlines()
    sq = subprocess.run(["squeue", "-u", "zf93", "-r", "-h", "-o", "%i|%j|%T|%l|%b|%V"], capture_output=True, text=True, check=True).stdout.splitlines()
    return sa, sq


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", choices=ROUNDS)
    ap.add_argument("--new-hours", type=float, default=None)
    ap.add_argument("--release", type=float, default=None)
    ap.add_argument("--drop-price", type=float, default=0.0)
    ap.add_argument("--reserve", type=float, default=0.4)
    ap.add_argument("--reserve-set", type=float, default=None)
    ap.add_argument("--reserve-clear", action="store_true")
    ap.add_argument("--note", default="")
    ap.add_argument("--ledger", default=os.path.join(W, "budget_dec7_ledger.json"))
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return 0
    if not a.round:
        ap.error("--round is required")
    ledger = json.load(open(a.ledger)) if os.path.exists(a.ledger) else {"reservations": {}, "log": []}
    now = dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    if a.reserve_set is not None or a.reserve_clear:
        if not a.note:
            ap.error("--note is required for a ledger change")
        if a.reserve_clear:
            ledger["reservations"].pop(a.round, None)
        else:
            ledger["reservations"][a.round] = {"hours": a.reserve_set, "since": now}
        ledger["log"].append({"time": now, "round": a.round, "set": a.reserve_set, "clear": a.reserve_clear, "note": a.note})
        tmp = a.ledger + ".part"
        json.dump(ledger, open(tmp, "w"), indent=1)
        os.replace(tmp, a.ledger)
        print("ledger written:", json.dumps(ledger["reservations"]))
        return 0
    t = tally(*read_cluster(), ledger)
    print("GPU-hours used:", {k: round(v, 3) for k, v in t["used"].items()}, "held:", {k: round(v, 3) for k, v in t["held"].items()},
          "reserved (left):", {k: round(v, 3) for k, v in t["reservation_left"].items()}, "caps:", t["caps"])
    if a.release is not None:
        lab = release(t, a.round, a.release, a.drop_price, a.reserve)
        print(lab)
        return 1 if lab.startswith("NOT RELEASED") else 0
    c = check(t, a.round, a.new_hours or 0.0)
    print(f"{a.round}: round sum {c['round_sum']:.2f} of {c['cap']:.1f}; all rounds {c['total']:.2f} of {LIMIT:.0f}: "
          f"{'FITS' if c['fits'] else 'REFUSED'}")
    return 0 if c["fits"] else 1


if __name__ == "__main__":
    sys.exit(main())
