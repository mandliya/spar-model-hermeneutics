"""Move the laptop's raw forensics data to a private HF dataset, then delete the local copy.

Per folder: tar | zstd -> check the archive lists as many entries as the folder has -> sha256 ->
upload -> check HF's LFS sha256 and size match -> append a line to manifest.csv -> delete the
folder and the archive. Resumable: folders already in manifest.csv are skipped.

Run:  python3 offload.py [--only NAME] [--keep]   (--keep: upload and verify, but do not delete)
"""
import csv, hashlib, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
F3 = os.path.dirname(HERE)                       # gigi/3-forensics
REPO_ROOT = os.path.dirname(os.path.dirname(F3))
RAW = os.path.join(F3, "results", "raw")
HF_REPO = "model-hermeneutics/gigi-forensics-raw-archive"
TMP = os.environ.get("OFFLOAD_TMP", "/private/tmp/claude-501/s/496986418039/scratchpad/offload_tmp")
MANIFEST = os.path.join(HERE, "manifest.csv")
LOG = os.path.join(HERE, "offload.log")


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def load_env():
    p = os.path.join(REPO_ROOT, ".env")
    if os.path.exists(p):
        for ln in open(p):
            ln = ln.strip()
            if ln and not ln.startswith("#") and "=" in ln:
                k, v = ln.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def done_set():
    if not os.path.exists(MANIFEST):
        return set()
    return {r["name"] for r in csv.DictReader(open(MANIFEST))}


def items():
    """(name, parent_dir, [members]) — each becomes one archive raw/<name>.tar.zst."""
    # Top-level symlinks (e.g. classic_qwen36 -> _hf_classic/...) are pointers: their data is archived
    # with the target folder, and the links are listed in symlinks.txt and removed at the end.
    out = [(d, RAW, [d]) for d in sorted(os.listdir(RAW))
           if os.path.isdir(os.path.join(RAW, d)) and not os.path.islink(os.path.join(RAW, d))]
    dj = [os.path.relpath(os.path.join(dp, f), F3)
          for dp, _, fs in os.walk(os.path.join(F3, "distill")) for f in fs if f.endswith(".jsonl")]
    if dj:
        out.append(("distill_jsonl", F3, sorted(dj)))
    wc = os.path.join(F3, "results", "general_wildchat", "raw.jsonl")
    if os.path.exists(wc):
        out.append(("general_wildchat_raw", F3, ["results/general_wildchat/raw.jsonl"]))
    # git-ignored logs under results/logs (launch logs, dead/failed runs); tracked logs stay in git
    ig = subprocess.run(["git", "-C", REPO_ROOT, "status", "--short", "--ignored", "gigi/3-forensics/results/logs"],
                        capture_output=True, text=True).stdout.splitlines()
    ig = [os.path.relpath(os.path.join(REPO_ROOT, l[3:].rstrip("/")), F3) for l in ig if l.startswith("!! ")]
    if ig:
        out.append(("results_logs_ignored", F3, sorted(ig)))
    return out


def count_entries(parent, members):
    n = 0
    for m in members:
        p = os.path.join(parent, m)
        if os.path.isdir(p) and not os.path.islink(p):
            for dp, dns, fns in os.walk(p):
                n += 1 + len(fns) + sum(1 for d in dns if os.path.islink(os.path.join(dp, d)))
        else:
            n += 1
    return n


def raw_bytes(parent, members):
    s = 0
    for m in members:
        p = os.path.join(parent, m)
        if os.path.isdir(p):
            for dp, _, fns in os.walk(p):
                for f in fns:
                    try: s += os.lstat(os.path.join(dp, f)).st_size
                    except OSError: pass
        else:
            s += os.lstat(p).st_size
    return s


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    load_env()
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(HF_REPO, repo_type="dataset", private=True, exist_ok=True)
    os.makedirs(TMP, exist_ok=True)
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    keep = "--keep" in sys.argv
    done = done_set()
    todo = [it for it in items() if it[0] not in done and (only is None or it[0] == only)]
    log(f"start: {len(todo)} to do, {len(done)} already done, keep={keep}")
    new = not os.path.exists(MANIFEST)
    for name, parent, members in todo:
        t0 = time.time()
        arc = os.path.join(TMP, name + ".tar.zst")
        nb = raw_bytes(parent, members); ne = count_entries(parent, members)
        if nb == 0:
            log(f"SKIP {name}: {ne} entries, {nb} bytes (empty or a link?)"); continue
        r = subprocess.run(f"tar -C '{parent}' -cf - {' '.join(repr(m) for m in members)} | zstd -q -T0 -12 -f -o '{arc}'",
                           shell=True)
        if r.returncode:
            log(f"FAIL tar {name}"); continue
        listed = int(subprocess.run(f"zstd -dc '{arc}' | tar -tf - | wc -l", shell=True,
                                    capture_output=True, text=True).stdout.strip() or 0)
        if listed != ne:
            log(f"FAIL count {name}: archive {listed} entries, folder {ne}; kept local"); os.remove(arc); continue
        digest = sha256(arc); size = os.path.getsize(arc)
        path_in_repo = f"raw/{name}.tar.zst"
        for attempt in range(1, 13):
            try:
                api.upload_file(path_or_fileobj=arc, path_in_repo=path_in_repo, repo_id=HF_REPO,
                                repo_type="dataset", commit_message=f"raw archive: {name}")
                break
            except Exception as e:
                log(f"upload retry {attempt} {name}: {e!r}"[:300]); time.sleep(60 * attempt)
        else:
            log(f"FAIL upload {name}; kept local"); os.remove(arc); continue
        info = api.get_paths_info(HF_REPO, [path_in_repo], repo_type="dataset")[0]
        rs = info.lfs.sha256 if info.lfs else None
        if rs != digest or info.size != size:
            log(f"FAIL verify {name}: hf sha {rs} size {info.size} vs {digest} {size}; kept local"); os.remove(arc); continue
        with open(MANIFEST, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["name", "local_parent", "members", "entries", "raw_bytes", "zst_bytes", "sha256", "hf_path", "deleted", "when"]); new = False
            w.writerow([name, os.path.relpath(parent, REPO_ROOT), " ".join(members) if len(members) < 50 else f"{len(members)} files",
                        ne, nb, size, digest, path_in_repo, str(not keep), time.strftime("%Y-%m-%d %H:%M")])
        os.remove(arc)
        if not keep:
            for m in members:
                p = os.path.join(parent, m)
                shutil.rmtree(p) if os.path.isdir(p) and not os.path.islink(p) else os.remove(p)
        log(f"ok {name}: {ne} entries, {nb/1e9:.2f} GB -> {size/1e9:.3f} GB, {time.time()-t0:.0f}s{' (kept)' if keep else ', local deleted'}")
    if only is None and not keep:
        links = [d for d in sorted(os.listdir(RAW)) if os.path.islink(os.path.join(RAW, d))]
        dangling = [d for d in links if not os.path.exists(os.path.join(RAW, d))]
        with open(os.path.join(HERE, "symlinks.txt"), "a") as f:
            for d in dangling:
                f.write(f"{d} -> {os.readlink(os.path.join(RAW, d))}\n"); os.remove(os.path.join(RAW, d))
        log(f"removed {len(dangling)} dangling links (of {len(links)}); listed in symlinks.txt")
    log("ALL DONE" if only is None else f"done --only {only}")


if __name__ == "__main__":
    main()
