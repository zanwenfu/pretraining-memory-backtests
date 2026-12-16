"""Round rv43: the weight-fetch plan for Qwen2.5-14B-Instruct and Qwen3-8B, a copy of the Dec 7 plan builder (no token; standard library only; light, runs on the login node).

For each model: the official file list at the revision pinned in env_lists/hf_revisions_2026-11-18.tsv (the Nov 18 manifest,
MD5-equal to Drive's copy). Ungated official repos: every file comes from the official repo. Gated Meta repos: every file comes
from a fixed NousResearch revision, and only if the copy holds a file at the same path whose git object id equals the official
one. For a weight (LFS) file the git id is the id of its pointer record (sha256 + size), so equal ids prove equal bytes.
Left out, as in November: original/ and consolidated.* (duplicate weights in another format). Documentation files of a gated
repo (README, LICENSE, USE_POLICY, .gitattributes) are left out if the copy's differ: they are not read when a model loads.
Any other file of a gated repo without an identical copy aborts that model (no rows written for it).

Writes PLAN (tsv, November's columns plus 'lfs'), SKIPPED (tsv) and prints a summary.
Columns: model  revision  file  size  sha256|-  git_id  source(official|copy)  src_repo  src_rev  src_file  lfs(1|0)
"""
import json, sys, time, urllib.error, urllib.request

MANIFEST, PLAN, SKIPPED = sys.argv[1], sys.argv[2], sys.argv[3]
UA = {"User-Agent": "python-urllib/3 (research cluster; weight plan)"}
TARGETS = [  # round rv43 (copied from jobs_dec7/make_plan_dec7.py md5 ebb78c6d496ade051f75f2b85a6199e2; only this list changed):
    # the two memory-free reference models the Dec 7 fetch left out, at the Nov 18 manifest's revisions
    ("Qwen/Qwen2.5-14B-Instruct", None),
    ("Qwen/Qwen3-8B", None),
]
DOCS = {"README.md", "LICENSE", "LICENSE.txt", "LICENSE.md", "USE_POLICY.md", ".gitattributes", "NOTICE", "NOTICE.txt"}
OTHER_WEIGHT_SUFFIXES = (".bin", ".pth", ".pt", ".h5", ".msgpack", ".gguf", ".onnx", ".ckpt")


def get(url, method="GET"):
    req = urllib.request.Request(url, headers=UA, method=method)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, r.headers, (r.read() if method == "GET" else b"")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                return e.code, e.headers, b""
            time.sleep(5 * (attempt + 1))
        except Exception:
            time.sleep(5 * (attempt + 1))
    return 0, {}, b""


def tree(repo, rev):
    files, url = [], f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true"
    while url:
        st, hd, body = get(url)
        if st != 200:
            raise SystemExit(f"tree {repo}@{rev}: HTTP {st}")
        files += [x for x in json.loads(body) if x.get("type") == "file"]
        nxt = None
        for part in (hd.get("Link") or "").split(","):
            if 'rel="next"' in part:
                nxt = part.split(";")[0].strip().strip("<>")
        url = nxt
    return files


def info(repo):
    st, _, body = get(f"https://huggingface.co/api/models/{repo}")
    return st, (json.loads(body) if st == 200 else {})


revs = {}
for line in open(MANIFEST):
    p = line.rstrip("\n").split("\t")
    if len(p) >= 3:
        revs[p[0]] = p[2]

rows, skipped, summary, aborted = [], [], [], []
for repo, copy in TARGETS:
    key = repo.replace("/", "--")
    rev = revs.get(key)
    if not rev or len(rev) != 40:
        aborted.append((repo, "no pinned revision in the Nov 18 manifest")); continue
    st_info, meta = info(repo)
    gated = meta.get("gated", "?")
    st_cfg, _, _ = get(f"https://huggingface.co/{repo}/resolve/{rev}/config.json", method="HEAD")
    off = tree(repo, rev)
    weights_st = any(f["path"].endswith(".safetensors") for f in off)
    cmap = {}
    if copy:
        crepo, crev = copy
        cst, cmeta = info(crepo)
        cfiles = tree(crepo, crev)
        cmap = {f["path"]: f for f in cfiles}
        cgated = cmeta.get("gated", "?")
        if cgated not in (False, "False"):
            aborted.append((repo, f"copy {crepo} is gated ({cgated})")); continue
    model_rows, model_skip, bad = [], [], []
    for f in off:
        path, oid, size = f["path"], f["oid"], f["size"]
        lfs = f.get("lfs") or {}
        base = path.rsplit("/", 1)[-1]
        if path.startswith("original/") or base.startswith("consolidated"):
            model_skip.append((key, rev, path, size, "duplicate weights (original/ or consolidated.*), left out as in November")); continue
        if weights_st and base.endswith(OTHER_WEIGHT_SUFFIXES):
            model_skip.append((key, rev, path, size, "other weight format; safetensors present")); continue
        is_lfs = bool(lfs)
        size_true = lfs.get("size", size) if is_lfs else size
        osha = lfs.get("oid", "") if is_lfs else ""
        osha = osha if (len(osha) == 64 and "*" not in osha) else ""
        if not copy:
            model_rows.append([key, rev, path, size_true, osha if is_lfs else "-", oid, "official", repo, rev, path, int(is_lfs)])
            if is_lfs and not osha:
                bad.append(f"{path}: official sha256 hidden on an ungated repo")
            continue
        c = cmap.get(path)
        if c is not None and c["oid"] == oid:
            csha = (c.get("lfs") or {}).get("oid", "") if is_lfs else ""
            if is_lfs and (len(csha) != 64 or (c.get("lfs") or {}).get("size") != size_true):
                bad.append(f"{path}: copy's lfs record incomplete"); continue
            model_rows.append([key, rev, path, size_true, csha if is_lfs else "-", oid, "copy", copy[0], copy[1], path, int(is_lfs)])
        elif base in DOCS:
            model_skip.append((key, rev, path, size, "documentation file; the copy's version differs, so not taken (not read when loading)"))
        else:
            bad.append(f"{path}: no identical file in {copy[0]}@{copy[1][:8]} (official id {oid[:10]})")
    if bad:
        aborted.append((repo, "; ".join(bad)))
        skipped += [(key, rev, r[2], r[3], "MODEL ABORTED") for r in model_rows]
        summary.append(f"ABORT {repo}@{rev[:8]}: " + "; ".join(bad))
        continue
    rows += model_rows; skipped += model_skip
    tb = sum(r[3] for r in model_rows)
    src = f"copy {copy[0]}@{copy[1][:8]}" if copy else "official"
    summary.append(f"OK {repo}@{rev[:8]} gated={gated} config.json-without-token=HTTP {st_cfg}: {len(model_rows)} files, "
                   f"{tb/1e9:.2f} GB, {sum(r[10] for r in model_rows)} LFS; source {src}; skipped {len(model_skip)} "
                   f"({', '.join(s[2] for s in model_skip) or 'none'})")
    if not copy and st_cfg != 200:
        aborted.append((repo, f"official config.json without a token gives HTTP {st_cfg} (gated?)"))
        summary[-1] = "ABORT (gated) " + summary[-1]
        rows = [r for r in rows if r[0] != key]

with open(PLAN, "w") as fh:
    for r in rows:
        fh.write("\t".join(str(x) for x in r) + "\n")
with open(SKIPPED, "w") as fh:
    for r in skipped:
        fh.write("\t".join(str(x) for x in r) + "\n")
print("\n".join(summary))
print(f"PLAN rows {len(rows)}, total {sum(r[3] for r in rows)/1e9:.2f} GB, models {len({r[0] for r in rows})}; skipped rows {len(skipped)}")
for repo, why in aborted:
    print(f"ABORTED {repo}: {why}")
