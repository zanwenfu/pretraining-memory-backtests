"""Round rv39: write the md5 of the code and new data files into rv39_job.sbatch's tables (the job refuses anything else).

    python pin_md5_rv39.py CODE_DIR DATA_DIR
Replaces each [rv39/code/<file>]=<value> and [<new data name>]=<value> entry (a 32-hex md5 or an @MD5_...@ placeholder) with the file's
current md5, and prints the table. Then the md5 of rv39_job.sbatch and budget_rv39.py into submit_rv39.sh's table (revision 4). Run after the last change to any of those
files and before copying the code to the cluster.
"""
import hashlib
import re
import sys
from pathlib import Path

code, data = Path(sys.argv[1]), Path(sys.argv[2])
job = code / "rv39_job.sbatch"
s = job.read_text()
md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
for f in ("train_adapter_rv39.py", "eval_one_start_rv39.py", "probe_rv39.py", "pit_chat_template.jinja", "read_rv39.py", "stub_rv39.py"):
    s, n = re.subn(rf"(?<![A-Za-z0-9])\[rv39/code/{re.escape(f)}\]=(?:[0-9a-f]{{32}}|@MD5_{re.escape(f)}@)", f"[rv39/code/{f}]={md5(code / f)}", s)
    assert n == 1, f
    print(f"{f}\t{md5(code / f)}")
for d in ("audit_pl_fictional", "probe_wc18", "test_known15", "audit_t15_v0", "audit_t15_fictional"):
    s, n = re.subn(rf"(?<![A-Za-z0-9])\[{d}\]=(?:[0-9a-f]{{32}}|@MD5_{d}\.jsonl@)", f"[{d}]={md5(data / f'{d}.jsonl')}", s)
    assert n == 1, d
    print(f"{d}.jsonl\t{md5(data / f'{d}.jsonl')}")
job.write_text(s)
print("rv39_job.sbatch", md5(job))
# revision 4: submit_rv39.sh checks the job script and rv39's guard wrapper before every submission (third review, minor 10)
sub = code / "submit_rv39.sh"
t = sub.read_text()
for f in ("rv39_job.sbatch", "budget_rv39.py"):
    t, n = re.subn(rf"\[rv39/code/{re.escape(f)}\]=(?:[0-9a-f]{{32}}|@MD5_{re.escape(f)}@)", f"[rv39/code/{f}]={md5(code / f)}", t)
    assert n == 1, f
    print(f"submit_rv39.sh: {f}\t{md5(code / f)}")
sub.write_text(t)
print("submit_rv39.sh", md5(sub))
