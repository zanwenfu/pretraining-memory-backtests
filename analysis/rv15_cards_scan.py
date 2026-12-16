"""Round rv15, post hoc: which card made each adapter and answer file, from the job logs, with accounting as the fallback. Run on the
cluster from the work folder: python rv15_cards_scan.py <out.tsv>. Reads logs only; no GPU."""
import csv, glob, os, re, subprocess, sys, collections
L = sorted(glob.glob("logs/*.out") + glob.glob("logs/*.err") + glob.glob("logs/*.log"))
card = re.compile(r"(RTX PRO 6000|RTX A5000|RTX A6000|RTX 5000 Ada|A5000|A6000|Tesla [A-Z0-9]+|RTX [0-9]+ ?[A-Za-z]*|GeForce [A-Z0-9 ]+|L40S?|A40)")
sv = re.compile(r"^(?:saved|Saved(?: adapter)?(?: to)?)\s+(runs\S*)")
wr = re.compile(r"wrote (results\S+\.json): (\d+) answers")
job = re.compile(r"-(\d{6,})(?:_(\d+|\d+\.\d+))?\.(?:out|err|log)$")
rows = []
nocard = []
for f in L:
    try:
        t = open(f, errors="ignore").read()
    except Exception:
        continue
    head = "\n".join(l for l in t.split("\n")[:12] if "NVIDIA" in l or "RTX" in l or "GPU" in l)
    m = card.search(head)
    if not m:
        m2 = re.search(r"NVIDIA[^\n]*?(RTX PRO 6000|RTX A5000|RTX A6000|RTX 5000 Ada)", t)
        c = m2.group(1) if m2 else ""
    else:
        c = m.group(1)
    j = job.search(f); jid = j.group(1) if j else ""; task = j.group(2) if j and j.group(2) else ""
    n = 0
    for line in t.replace("\r", "\n").split("\n"):
        a = sv.match(line.strip())
        if a:
            rows.append(("train", a.group(1), c, os.path.basename(f), jid, task)); n += 1
        b = wr.search(line)
        if b:
            rows.append(("answers", b.group(1), c, os.path.basename(f), jid, task)); n += 1
    if n and not c:
        nocard.append((f, jid, task))
need = sorted({(j, k) for _, j, k in nocard if j})
print("logs", len(L), "rows", len(rows), "logs with rows but no card in text", len(nocard), file=sys.stderr)
acct = {}
ids = sorted({j for j, _ in need})
for i in range(0, len(ids), 200):
    o = subprocess.run(["sacct", "-j", ",".join(ids[i:i + 200]), "-X", "-n", "-P", "--format=JobID,AllocTRES,NodeList"], capture_output=True, text=True).stdout
    for l in o.split("\n"):
        p = l.split("|")
        if len(p) >= 3:
            m = re.search(r"gres/gpu:([a-z0-9_]+)=", p[1])
            acct[p[0]] = (m.group(1) if m else "", p[2])
w = csv.writer(open(sys.argv[1], "w"), delimiter="\t")
for kind, path, c, f, jid, task in rows:
    if not c:
        a = acct.get(f"{jid}_{task}") or acct.get(jid) or ("", "")
        c = a[0] or "unknown"
    c = {"rtx_pro_6000": "RTX PRO 6000", "a5000": "RTX A5000", "a6000": "RTX A6000", "rtx_5000_ada": "RTX 5000 Ada"}.get(c, c)
    c = c.replace("A5000", "RTX A5000") if c == "A5000" else c
    w.writerow((kind, path, c, f, jid, task))
