"""hf_final_upload.py (10 Dec 2026), ON THE LAUNCH BOX before it is stopped (GG: "yes upload to HF, then stop the box").
Uploads to the dataset model-hermeneutics/gigi-forensics-transcripts everything of gigi/3-forensics/results that is not
on HF yet, then checks file counts:
  1. every results/raw/<stage> whose files (minus fs/ snapshots and *.part, as phase2_lib.upload_stage) are not all on HF:
     distill_p2gen_<set>_<copy> -> distill/p2gen_<set>/eval/raw/<stage>; any other stage -> the HF folder that already
     holds it, else phase2/box_10dec/raw/<stage>
  2. results/logs (the *.log files git ignores) -> logs/launch_box_10dec/results_logs
  3. results/raw_archive -> phase2/raw_archive
  4. /workspace/logs (launch and watch logs, helper scripts) -> logs/launch_box_10dec/workspace_logs
A file with a key shape in it is never uploaded (listed in the log); a text file with NUL bytes goes up gzipped.
Stamps /workspace/logs/hf_final_upload.DONE (or .FAILED) at the end.
"""
import gzip, os, pathlib, re, shutil, sys, time, traceback
from collections import Counter
from huggingface_hub import HfApi

R = "model-hermeneutics/gigi-forensics-transcripts"
H = pathlib.Path("/workspace/forensics/gigi/3-forensics/results")
WL = pathlib.Path("/workspace/logs")
KEY = re.compile(rb"sk-or-v1-[0-9a-f]{20,}|hf_[A-Za-z0-9]{30,}|sk-ant-[A-Za-z0-9_-]{20,}|fw_[A-Za-z0-9]{20,}|ak-[A-Za-z0-9]{20,}|as-[A-Za-z0-9]{20,}")
STAGE_TMP = pathlib.Path("/workspace/hf_stage_tmp")
api = HfApi()

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

def retry(f, *a, **k):
    for i in range(6):
        try:
            return f(*a, **k)
        except Exception as e:
            log("  retry", i + 1, type(e).__name__, str(e)[:200]); time.sleep(30 * (i + 1))
    raise RuntimeError("gave up")

def wanted(root):
    out = []
    for p in root.rglob("*"):
        if not p.is_file() or p.is_symlink(): continue
        rel = p.relative_to(root).as_posix()
        if "/fs/" in "/" + rel or rel.endswith(".part") or rel.endswith(".env") or p.name in (".env", ".modal.toml"): continue
        out.append(p)
    return out

def stage_copy(root, files, dst):
    """Copy files into a temp tree: skip key-shaped files, gzip text files that contain NUL bytes."""
    if STAGE_TMP.exists(): shutil.rmtree(STAGE_TMP)
    skipped, gz, n = [], 0, 0
    for p in files:
        b = p.read_bytes()
        if KEY.search(b):
            skipped.append(str(p)); continue
        rel = p.relative_to(root)
        q = STAGE_TMP / rel; q.parent.mkdir(parents=True, exist_ok=True)
        if b"\x00" in b and p.suffix in (".log", ".txt", ".out", ".json", ".jsonl"):
            with gzip.open(str(q) + ".gz", "wb") as g: g.write(b)
            gz += 1
        else:
            os.link(p, q) if p.stat().st_dev == STAGE_TMP.parent.stat().st_dev else shutil.copy2(p, q)
        n += 1
    for s in skipped: log("  NOT uploaded (key shape):", s)
    log(f"  {dst}: {n} files staged ({gz} gzipped), {len(skipped)} skipped for key shapes")
    return n

def upload(root, files, dst, msg):
    if not files: return
    n = stage_copy(root, files, dst)
    if n == 0: return
    # upload_folder in chunks of top-level subfolders when large, so one commit stays well under HF's limits
    tops = Counter(f.relative_to(STAGE_TMP).parts[0] for f in STAGE_TMP.rglob("*") if f.is_file())
    if sum(tops.values()) <= 4000:
        retry(api.upload_folder, folder_path=str(STAGE_TMP), path_in_repo=dst, repo_id=R, repo_type="dataset", commit_message=msg)
    else:
        for t in sorted(tops):
            src = STAGE_TMP / t
            if src.is_file():
                retry(api.upload_file, path_or_fileobj=str(src), path_in_repo=f"{dst}/{t}", repo_id=R, repo_type="dataset", commit_message=msg)
            else:
                retry(api.upload_folder, folder_path=str(src), path_in_repo=f"{dst}/{t}", repo_id=R, repo_type="dataset", commit_message=f"{msg} ({t})")
    log("  uploaded", dst)

def main():
    cache = WL / "hf_files_before_10dec.txt"
    if os.environ.get("USE_CACHE") and cache.exists():
        hf = cache.read_text().split("\n"); log("HF file list from cache")
    else:
        log("listing HF files")
        hf = retry(api.list_repo_files, R, repo_type="dataset"); cache.write_text("\n".join(hf))
    hfs = set(hf)
    log(len(hf), "files on HF")
    by_stage = {}
    for f in hf:
        parts = f.split("/")
        for i, c in enumerate(parts[:-1]):
            by_stage.setdefault(c, set()).add("/".join(parts[:i + 1]))
    plan = []
    # 1. raw stages
    stages = []
    for st in sorted(p for p in (H / "raw").iterdir() if p.is_dir()):
        if st.name == "p2swap_src":          # copies of the authors' own runs, already on HF under phase2/<author>/raw
            continue
        if st.name == "general_tbench":      # on HF as one tar.gz per trial; upload only subfolders HF lacks
            stages += [(sub, f"general/terminal_bench/raw/{sub.name}") for sub in sorted(st.iterdir())
                       if sub.is_dir() and not any(f.startswith(f"general/terminal_bench/raw/{sub.name}/") for f in hf)]
            continue
        if st.name == "p2swap_mid":
            stages.append((st, "distill/p2swap_mid/raw")); continue
        m = re.match(r"distill_(p2gen_[a-z0-9]+?)_(c\d+\w*|base\w*|gate)$", st.name)
        if st.name in by_stage: dst = sorted(by_stage[st.name], key=len)[0]
        elif m: dst = f"distill/{m.group(1)}/eval/raw/{st.name}"
        else: dst = f"phase2/box_10dec/raw/{st.name}"
        stages.append((st, dst))
    for st, dst in stages:
        fs = wanted(st)
        if not fs: continue
        missing = [p for p in fs if f"{dst}/{p.relative_to(st).as_posix()}" not in hfs and f"{dst}/{p.relative_to(st).as_posix()}.gz" not in hfs]
        if missing:
            plan.append((st, missing, dst, f"raw {st.name} from the launch box, 10 Dec"))
            log(f"raw {st.name}: {len(missing)} of {len(fs)} files missing on HF -> {dst}; e.g. " + ", ".join(p.relative_to(st).as_posix() for p in missing[:2]))
    # 2-4. logs and archive
    for root, dst in ((H / "logs", "logs/launch_box_10dec/results_logs"), (H / "raw_archive", "phase2/raw_archive"),
                      (WL, "logs/launch_box_10dec/workspace_logs")):
        if not root.exists(): continue
        fs = wanted(root)
        if root == WL: fs = [p for p in fs if p.stat().st_size < 2_000_000_000]
        missing = [p for p in fs if f"{dst}/{p.relative_to(root).as_posix()}" not in hfs and f"{dst}/{p.relative_to(root).as_posix()}.gz" not in hfs]
        plan.append((root, missing, dst, f"{root.name} from the launch box, 10 Dec"))
        log(f"{root}: {len(missing)} of {len(fs)} files to upload -> {dst}")
    if os.environ.get("DRY"):
        log("DRY: plan only, nothing uploaded"); return
    for root, fs, dst, msg in plan:
        upload(root, fs, dst, msg)
    if STAGE_TMP.exists(): shutil.rmtree(STAGE_TMP)
    # check
    hf2 = set(retry(api.list_repo_files, R, repo_type="dataset"))
    bad = 0
    for root, fs, dst, msg in plan:
        miss = [p for p in fs if f"{dst}/{p.relative_to(root).as_posix()}" not in hf2 and f"{dst}/{p.relative_to(root).as_posix()}.gz" not in hf2
                and not KEY.search(p.read_bytes())]
        log(f"CHECK {dst}: {len(fs) - len(miss)} of {len(fs)} on HF")
        bad += len(miss)
    log("HF files now:", len(hf2))
    (WL / ("hf_final_upload.DONE" if bad == 0 else "hf_final_upload.FAILED")).write_text(f"missing {bad}\n")
    log("ALL DONE" if bad == 0 else f"INCOMPLETE: {bad} files missing")

if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(); (WL / "hf_final_upload.FAILED").write_text(traceback.format_exc())
