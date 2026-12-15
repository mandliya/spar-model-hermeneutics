"""Scan every file of the transcripts dataset for key shapes before making it public.

Downloads one top-level folder at a time into a temp dir, greps it, deletes it. Writes only
file paths and pattern NAMES to scan_hits.csv, never the matched text. Resumable via scan_done.txt.
"""
import csv, os, re, shutil, time
from huggingface_hub import HfApi, snapshot_download

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
R = "model-hermeneutics/gigi-forensics-transcripts"
TMP = "/private/tmp/claude-501/s/496986418039/scratchpad/scan_tmp"
PATS = {
    "openrouter": rb"sk-or-v1-[0-9a-f]{20,}",
    "anthropic": rb"sk-ant-[A-Za-z0-9_-]{20,}",
    "openai": rb"sk-(?:proj-)?[A-Za-z0-9]{32,}",
    "huggingface": rb"hf_[A-Za-z0-9]{30,}",
    "fireworks": rb"fw_[A-Za-z0-9]{20,}",
    "modal": rb"\b(?:ak|as)-[A-Za-z0-9]{20,}",
    "github": rb"gh[pousr]_[A-Za-z0-9]{30,}",
    "aws": rb"AKIA[0-9A-Z]{16}",
    "vast": rb"VAST_API_KEY\s*[=:]\s*['\"]?[0-9a-f]{40,}",
}
RX = {k: re.compile(v) for k, v in PATS.items()}


def log(m):
    line = time.strftime("%H:%M:%S ") + m
    print(line, flush=True)
    open(os.path.join(HERE, "scan.log"), "a").write(line + "\n")


def main():
    for ln in open(os.path.join(REPO_ROOT, ".env")):
        if ln.startswith("HF_TOKEN="):
            os.environ["HF_TOKEN"] = ln.split("=", 1)[1].strip().strip('"').strip("'")
    api = HfApi(token=os.environ["HF_TOKEN"])
    tops = [x.path for x in api.list_repo_tree(R, repo_type="dataset")]
    units = []
    for t in tops:
        if "." in t:
            units.append(t)
        else:
            units += [x.path for x in api.list_repo_tree(R, path_in_repo=t, repo_type="dataset")]
    donef = os.path.join(HERE, "scan_done.txt")
    done = set(open(donef).read().split()) if os.path.exists(donef) else set()
    log(f"scan start: {len(units)} units, {len(done)} done")
    for u in units:
        if u in done:
            continue
        shutil.rmtree(TMP, ignore_errors=True)
        pat = u if "." in u.split("/")[-1] else u + "/**"
        for a in range(1, 8):
            try:
                snapshot_download(R, repo_type="dataset", allow_patterns=[pat], local_dir=TMP,
                                  token=os.environ["HF_TOKEN"], max_workers=8)
                break
            except Exception as e:
                log(f"retry {a} {u}: {e!r}"[:200]); time.sleep(30 * a)
        else:
            log(f"FAIL download {u}"); continue
        nf = nb = hits = 0
        for dp, _, fs in os.walk(TMP):
            if "/.cache" in dp:
                continue
            for f in fs:
                p = os.path.join(dp, f); data = open(p, "rb").read(); nf += 1; nb += len(data)
                for name, rx in RX.items():
                    c = len(rx.findall(data))
                    if c:
                        hits += 1
                        with open(os.path.join(HERE, "scan_hits.csv"), "a", newline="") as h:
                            csv.writer(h).writerow([os.path.relpath(p, TMP), name, c])
        open(donef, "a").write(u + "\n")
        log(f"{u}: {nf} files, {nb/1e9:.2f} GB, {hits} hits")
    shutil.rmtree(TMP, ignore_errors=True)
    log("SCAN DONE")


if __name__ == "__main__":
    main()
