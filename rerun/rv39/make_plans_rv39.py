"""Round rv39 (notes/predictions_rv39_pit_remedy.md): the weight-fetch plan for the four PIT-4B repositories at the registered
commits. Standard library only; light; runs on the cluster's login node (as jobs_dec7/make_plan_dec7.py did). No token.

    /usr/bin/python3 -I make_plans_rv39.py PLAN.tsv

For each repository: the official file list at the pinned commit (Hugging Face API, tree?recursive=true at that commit), the
repository's gated flag (must be False), and, for every file, its size, git object id and (weight files, stored by Git LFS) the
official sha256. The plan has jobs_dec7/fetch_dec7.py's columns, so that script fetches and checks it unchanged:
    model  revision  file  size  sha256|-  git_id  source  src_repo  src_rev  src_file  lfs(1|0)
Every file of each repository is taken (README and licence included; nothing is left out). Before writing, the plan is checked
against the registration's own pinned values: the four commits, the four weight files' sha256 and size, and the three shared
small files' git blob ids (modeling_pit.py, configuration_pit.py, tokenizer.json). Any difference stops with exit 1 and no plan.
"""
import json
import sys
import time
import urllib.error
import urllib.request

UA = {"User-Agent": "python-urllib/3 (research cluster; weight plan)"}
# Registered in notes/predictions_rv39_pit_remedy.md (Design, Revisions): repository, commit, weight-file sha256.
PINNED = [
    ("Diamegs/PIT-4B-201812", "9bba5a6507f61a0903ed6f55e841fafba420b8d9", "7800b00e863397206ffb326a81d69d75f19ffbff58e34f6940fc28aaaaa4fd62"),
    ("Diamegs/PIT-4B-202412", "71fe135d8e936bf899832094a063b18bbe9c2416", "38072fc6b67258ff7e58edd951508106b5b89c1daf7700c80ebd030c03c7451e"),
    ("Diamegs/PIT-4B-FT-201812", "a93820f680b7dd91732ed769e92b47b8fe3986c0", "2b89f956ea1c8becbbf862a5a8ffb46b26bdd5fe8211a9465e0b185204b2273b"),
    ("Diamegs/PIT-4B-FT-202412", "c82f0c11e583b5a95202ccf1ecba09ab8463c75a", "673ed853950105f974110f41cf24e02b06fef62a68bd14d9aaf90bdccaf44dfa"),
]
WEIGHT_BYTES = 17_754_502_408
SHARED = {"modeling_pit.py": "3cdba597fcad", "configuration_pit.py": "359d6c04c072", "tokenizer.json": "d469fce8cf3c"}


def get(url):
    req = urllib.request.Request(url, headers=UA)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, r.headers, r.read()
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


def main():
    out = sys.argv[1]
    rows, bad, summary = [], [], []
    for repo, rev, wsha in PINNED:
        st, _, body = get(f"https://huggingface.co/api/models/{repo}")
        meta = json.loads(body) if st == 200 else {}
        gated = meta.get("gated", "?")
        if gated not in (False, "False", "false"):
            bad.append(f"{repo}: gated={gated} (HTTP {st})")
        files = tree(repo, rev)
        key = repo.replace("/", "--")
        weights = [f for f in files if f["path"].endswith(".safetensors")]
        if len(weights) != 1:
            bad.append(f"{repo}: {len(weights)} safetensors files, expected 1")
        for f in files:
            lfs = f.get("lfs") or {}
            size = lfs.get("size", f["size"]) if lfs else f["size"]
            sha = lfs.get("oid", "-") if lfs else "-"
            if lfs and (len(sha) != 64 or "*" in sha):
                bad.append(f"{repo}/{f['path']}: official sha256 not visible")
            rows.append([key, rev, f["path"], size, sha, f["oid"], "official", repo, rev, f["path"], int(bool(lfs))])
            if f["path"].endswith(".safetensors"):
                if sha != wsha:
                    bad.append(f"{repo}/{f['path']}: sha256 {sha} != registered {wsha}")
                if size != WEIGHT_BYTES:
                    bad.append(f"{repo}/{f['path']}: size {size} != registered {WEIGHT_BYTES}")
            if f["path"] in SHARED and not f["oid"].startswith(SHARED[f["path"]]):
                bad.append(f"{repo}/{f['path']}: blob {f['oid'][:12]} != registered {SHARED[f['path']]}")
        missing = [p for p in SHARED if p not in {f['path'] for f in files}]
        if missing:
            bad.append(f"{repo}: missing {missing}")
        summary.append(f"{repo}@{rev[:8]} gated={gated}: {len(files)} files, {sum(r[3] for r in rows if r[0] == key) / 1e9:.2f} GB, "
                       f"{sum(r[10] for r in rows if r[0] == key)} LFS; files: {', '.join(sorted(f['path'] for f in files))}")
    print("\n".join(summary))
    if bad:
        print("PLAN REFUSED:\n  " + "\n  ".join(bad))
        sys.exit(1)
    with open(out, "w") as fh:
        for r in rows:
            fh.write("\t".join(str(x) for x in r) + "\n")
    print(f"PLAN OK: {len(rows)} rows, {sum(r[3] for r in rows) / 1e9:.2f} GB, 4 repositories; every pinned value equals the listing")


if __name__ == "__main__":
    main()
