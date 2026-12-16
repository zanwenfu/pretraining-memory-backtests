"""Round rv40 free dry run: run probe_rv40.py's own functions and job driver on a CPU node, with a real model (the rv39 lesson).

    python cpu_shim_rv40.py [probe_rv40.py run arguments]       (always --stage dry)

The probe sends every tensor through probe_rv40.dev(), so the shim only has to set RV40_DEVICE=cpu before the import; nothing in the
probe is replaced (unlike rv37's shim, no model or tokenizer is patched). It refuses a GPU, sets the CPU threads from Slurm, prints the
probe's md5 and runs probe_rv40.main(). Precision change (Dec 8): every load computes in float32 on the CPU as on the card, so the
sixth revision's CPU-only departure (RV40_CPU_COMPUTE=bfloat16 for a 4-bit load registered with float16 compute) is gone; the probe
refuses the variable.
"""
import hashlib
import os
import sys


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise SystemExit("REFUSED: a GPU was given to a CPU job")
    os.environ["RV40_DEVICE"] = "cpu"
    if "--stage" not in sys.argv or sys.argv[sys.argv.index("--stage") + 1] != "dry":
        raise SystemExit("REFUSED: the CPU shim runs only the dry stage")
    import torch
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    p = os.path.join(here, "probe_rv40.py")
    print("CPU SHIM: probe_rv40.py md5", hashlib.md5(open(p, "rb").read()).hexdigest(), "threads", torch.get_num_threads(), flush=True)
    import probe_rv40
    assert probe_rv40.DEVICE == "cpu"
    probe_rv40.main(sys.argv[1:])


if __name__ == "__main__":
    main()
