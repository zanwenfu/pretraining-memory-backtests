"""Round rv46, draft 3: the answer codes on the CPU for the free dry run's answer-path check (notes/predictions_rv46_skill_forecaster.md,
Free dry run, cluster step "the answer codes on the CPU"). The pinned answer codes (code/rv17/eval_one_start.py, code/eval_adapter.py)
move their inputs with `.to("cuda")` and have no CPU path (cluster jobs 14230342, -45, -48, -51 stopped there on Dec 14). This wrapper
changes no line of them: it maps a request for "cuda" to "cpu" in transformers' BatchEncoding.to (and makes Tensor.cuda and
Module.cuda return the object unchanged), then runs the answer code itself as __main__ with its own arguments. The model loads as the
code loads it (4-bit NF4 with its compute type; on a node without a GPU it stays on the CPU). Used only by cpu_rv46.sbatch MODE=answers.

    python answers_cpu_rv46.py <answer code path> <its arguments>
    python answers_cpu_rv46.py --self-test           the redirect on a stand-in class (no transformers needed)
"""
from __future__ import annotations

import runpy
import sys


def redirect(cls):
    """Wrap cls.to so that a "cuda" device becomes "cpu"; returns the original."""
    orig = cls.to

    def to(self, device=None, *a, **k):
        if isinstance(device, str) and device.startswith("cuda"):
            device = "cpu"
        return orig(self, device, *a, **k)
    cls.to = to
    return orig


def self_test():
    class Fake:
        def to(self, device=None, non_blocking=False):
            return device
    redirect(Fake)
    f = Fake()
    bad = [x for x, want in ((f.to("cuda"), "cpu"), (f.to("cuda:0"), "cpu"), (f.to("cpu"), "cpu"), (f.to(None), None)) if x != want]
    if bad:
        raise SystemExit(f"answers_cpu_rv46 SELF-TEST FAILS: {bad}")
    print("answers_cpu_rv46 SELF-TEST PASSES: 'cuda' and 'cuda:0' map to 'cpu'; other devices unchanged")


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        return
    import torch
    import transformers.tokenization_utils_base as T
    redirect(T.BatchEncoding)
    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.nn.Module.cuda = lambda self, *a, **k: self
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))  # as `python script` would
    print(f"ANSWERS ON THE CPU: {script} unchanged, its 'cuda' requests mapped to the CPU", flush=True)
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
