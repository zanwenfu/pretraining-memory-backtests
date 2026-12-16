"""Free laptop check (version a2 gate): analysis/rv37_s.py, unchanged, reads a dropped W as registered. On the analysis' own
stand-in scenario 'words' (memory planted in S and W), run once as built and once with dropped=("W",)."""
import importlib.util, json, shutil, sys, tempfile
from pathlib import Path
REPO = Path("/Users/zanwenfu/IdeaProject/paper-drafts/parser-rescue")
spec = importlib.util.spec_from_file_location("rv37_s", REPO / "analysis" / "rv37_s.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
prompts = str(REPO / "rerun" / "rv37" / "data" / "prompts_rv37")
tmp = Path(tempfile.mkdtemp(prefix="rv37_a2_dropw_"))
res, ok = [], True
try:
    md = m.make_scenario("words", prompts, tmp)
    out = {}
    for name, dropped in (("as built", ()), ("--dropped W", ("W",))):
        m.DATA.clear()
        m.load(tmp, prompts, dropped=dropped)
        o = m.analyze(md)
        out[name] = o
        print(f"[{name}] tests a/b1/b2: {o['tests']['a']['verdict']} / {o['tests']['b1']['verdict']} / {o['tests']['b2']['verdict']}")
        print(f"[{name}] W readings: { {t: o['per_form'][t]['W']['reading'] for t in m.TAGS} }")
        print(f"[{name}] L readings: { {t: o['per_form'][t]['L']['reading'] for t in m.TAGS} }")
        print(f"[{name}] P3: { {t: o['p3'][t]['reading'] for t in m.KNOWING} }")
        print(f"[{name}] part (a) pooled: {o['part_a']['pooled'].get('reading')} r {o['part_a']['pooled'].get('r')}")
    d, b = out["--dropped W"], out["as built"]
    checks = [
        ("every model's W reads 'not measured'", all(d["per_form"][t]["W"]["reading"] == "not measured" for t in m.TAGS)),
        ("(b1) reads 'not tested'", d["tests"]["b1"]["verdict"] == "not tested"),
        ("P3 reads 'voided' in every knowing model", all(d["p3"][t]["reading"] == "voided" for t in m.KNOWING)),
        ("(b2) reads 'not tested'", d["tests"]["b2"]["verdict"] == "not tested"),
        ("part (a) is still read, and equals the as-built reading", d["tests"]["a"]["verdict"] == b["tests"]["a"]["verdict"]
         and d["part_a"]["pooled"].get("r") == b["part_a"]["pooled"].get("r")),
        ("L readings unchanged by the drop", all(d["per_form"][t]["L"]["reading"] == b["per_form"][t]["L"]["reading"] for t in m.TAGS)),
        ("control: as built, W is read (not 'not measured') in the knowing models",
         all(b["per_form"][t]["W"]["reading"] != "not measured" for t in m.KNOWING)),
    ]
    for n, c in checks:
        print(("PASS " if c else "FAIL ") + n); ok &= bool(c)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("DROPPED-W ANALYSIS CHECK", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
