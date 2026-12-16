"""Prices and the release rule of round rv38 (notes/predictions_rv38_answerform.md, Budget; revision of Dec 8). CPU arithmetic only.

Per-run GPU-hours on one A5000 (measured anchors in the registration): Llama-3-8B 0.45 (rv32 24.4-27.2 min); Qwen2.5-7B 0.41 (rv32
22.7-24.5 min); OLMo-2-7B 0.52 (Qwen x 1.27, rv37 1,418 / 1,118 s); Mistral-Nemo 0.65 (Qwen x 1.40 for its speed, rv37 1,568 / 1,118 s,
x 1.13 for running its scorer alone before its two answer processes). Form W +10% (24 new tokens); form SR +25% (two lines and 108
scored lines per prompt, names shown and hidden). Worst case: Mistral-Nemo as slow as rv36's Gemma-3-12B (65.0 min = 1.08).
Pilot: 14 training tasks (0.20; Nemo 0.30, worst 0.45), 2 check tasks (0.08), 1 training-anchor task (0.12).
Batch 1 reuses the pilot's 14 adapters, so its runs carry no training: training per run, from the anchors, Llama-3-8B 0.083 (about
300 s in rv32), Qwen2.5-7B 0.082 (296 s), OLMo-2-7B 0.104 (Qwen x 1.27), Mistral-Nemo 0.10 (rv22: 6.0 min). The contingency's reruns
of rv32's label runs train in every batch.
Release rule (before batch 1, and again before batches 2 and 3 with the hours used): used + the batches left at their prices, with the
last counted as the guard will hold it: the sum of its runs' restated limits (1.3 x price + 10 minutes of staging, rounded up to the
minute, at least 20 minutes; third read, M4), never less than 1.3 x its price plus 10 minutes per task, <= 32. Cuts, in this order,
each across all four models: seed 44 of W, then seed 44 of T.
"""
import math
CAP = 32.0
BASE = {"measured": {"l3i": 0.45, "q7i": 0.41, "o7i": 0.52, "mn": 0.65},
        "worst": {"l3i": 0.45, "q7i": 0.41, "o7i": 0.52, "mn": 1.08}}
UP = {"L": 1.0, "T": 1.0, "W": 1.10, "SR": 1.25}
FORMS = {"l3i": ["W", "T", "SR"], "q7i": ["W", "T", "SR"], "o7i": ["L", "W", "T", "SR"], "mn": ["L", "W", "T", "SR"]}
PILOT = {"measured": (0.20, 0.30), "worst": (0.20, 0.45)}
CHECK, ANCHOR, STAGE_H = 0.08, 0.12, 10 / 60
TRAIN = {"l3i": 0.083, "q7i": 0.082, "o7i": 0.104, "mn": 0.10}


def run(b, m, f):
    return BASE[b][m] * UP[f]


def tasks(drop=(), contingency=False):
    t = [(m, f) for m, fs in FORMS.items() for f in fs if f not in drop]
    if contingency:  # rv32's label runs of l3i and q7i rerun, one seed per batch
        t += [("l3i", "L"), ("q7i", "L")]
    return t


def batch(b, drop=(), contingency=False, first=False):
    """GPU-hours of one batch; first=True: batch 1, whose new runs reuse the pilot's adapters (no training)."""
    ts = tasks(drop, contingency)
    n_new = len(tasks(drop, False))
    return sum(run(b, m, f) - (TRAIN[m] * (BASE[b][m] / BASE["measured"][m]) if first and i < n_new else 0.0)
               for i, (m, f) in enumerate(ts)), len(ts)


def pilot(b):
    small, big = PILOT[b]
    return 10 * small + 4 * big + 2 * CHECK + ANCHOR


def limit_h(p):
    """A run's restated limit in GPU-hours: 1.3 x p + 10 minutes, rounded up to the minute, at least 20 minutes."""
    return max(20, math.ceil(round(1.3 * p * 60 + 10, 9))) / 60


def held(b, drop=(), contingency=False):
    return sum(limit_h(run(b, m, f)) for m, f in tasks(drop, contingency))


def last_held(b, cut, contingency):
    B3, n3 = batch(b, cut, contingency)
    return max(1.3 * B3 + STAGE_H * n3, held(b, cut, contingency))


def release(b, contingency=False, used_pilot=None):
    pl = pilot(b) if used_pilot is None else used_pilot
    B1, _ = batch(b, contingency=contingency, first=True)
    B, n = batch(b, contingency=contingency)
    for cut in ((), ("W",), ("W", "T")):
        B3, n3 = batch(b, cut, contingency)
        need = pl + B1 + B + last_held(b, cut, contingency)
        if need <= CAP + 1e-9:
            return cut, need, pl + B1 + B + B3
    B3, n3 = batch(b, ("W", "T"), contingency)
    return None, pl + B1 + B + last_held(b, ("W", "T"), contingency), None


def main():
    for b in ("measured", "worst"):
        for c in (False, True):
            B, n = batch(b, contingency=c)
            B1, _ = batch(b, contingency=c, first=True)
            pl = pilot(b)
            cut, need, use = release(b, c)
            lab = "RELEASE ALL" if cut == () else (f"cut seed 44 of {' and '.join(cut)}" if cut else "NOT RELEASED")
            print(f"{b:8s} contingency={c!s:5s} pilot {pl:5.2f}; batch 1 {B1:5.2f}, batches 2-3 {B:5.2f} ({n} runs); round {pl + B1 + 2 * B:6.2f}; "
                  f"release sum {need:6.2f} -> {lab}; expected use {use if use is None else round(use, 2)}")
    for b in ("measured", "worst"):  # the release sum at each step of the cut order (registered: W first, then T)
        for c in (False, True):
            B1, _ = batch(b, contingency=c, first=True)
            B, _ = batch(b, contingency=c)
            steps = []
            for cut in ((), ("W",), ("W", "T")):
                B3, n3 = batch(b, cut, c)
                steps.append(f"cut {'+'.join(cut) or 'none'}: {pilot(b) + B1 + B + 1.3 * B3 + STAGE_H * n3:.2f} by the 1.3 formula, "
                             f"{pilot(b) + B1 + B + last_held(b, cut, c):.2f} at the rounded limits")
            print(f"{b:8s} contingency={c!s:5s} release sums by cut step: " + "; ".join(steps))
    for b in ("measured", "worst"):
        print(b, "per model over three batches:", {m: round(3 * sum(run(b, m, f) for f in fs), 2) for m, fs in FORMS.items()})
    print("seed 44 of W, worst:", round(sum(run("worst", m, "W") for m in FORMS), 2), "; of T, worst:",
          round(sum(run("worst", m, "T") for m in FORMS), 2))
    print("contingency, six label runs, measured:", round(3 * (run("measured", "l3i", "L") + run("measured", "q7i", "L")), 2))
    print("pilot held at once (limits 0:30 x 10, 0:40 x 4, 0:20 x 2, 0:20 x 1):", round(10 * 0.5 + 4 * 40 / 60 + 2 * 20 / 60 + 20 / 60, 2))


if __name__ == "__main__":
    main()
