"""Upload one experiment's outputs and logs to HF, then check that every local file is there.

    python upload.py --experiment distillation_similarity
    python upload.py --experiment model_organisms --box vast_64890377     # one of several boxes of one experiment

Uploads OUT/<experiment> to internal-readout-gap/<experiment>/outputs and that experiment's logs
(<experiment>_* and setup.log in /workspace/logs, or in READOUT_LOGS for an analysis run off the box on files from
fetch.py) to internal-readout-gap/<experiment>/logs in our dataset repo (logs/<box> with --box: every box's logs have
the same file names, so without a folder of its own a box would replace another box's, or an earlier night's), then
lists both folders on the Hub and compares every local file's size (the completeness check before a box is
destroyed). Never deletes anything on HF.

The logs are copied first and the copies are what is sent and checked: this upload writes to its own log while it
runs, and the commands that watch a box write to the session log. On 9 Dec 2026 the last upload of a finished box
failed its check on a session log that had grown by a few lines meanwhile. So HF holds each log as it was when the
upload reached the logs; the few lines written after that go with the next upload.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import sys
import tempfile
import time

from huggingface_hub import HfApi
from huggingface_hub.errors import EntryNotFoundError

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from shared import models  # noqa: E402

REPO = "model-hermeneutics/dyl-probe-repro"
PREFIX = "internal-readout-gap"
LOGS = pathlib.Path(os.environ.get("READOUT_LOGS", "/workspace/logs"))   # off the box: a folder holding only that run's logs
ATTEMPTS = 4   # a folder of thousands of files can lose one file to the network; files already sent are not sent again


def not_on_hub(api: HfApi, local: dict[str, int], under: str) -> list[str]:
    """The completeness check: of the files in `local` (repo path -> size in bytes), those that are missing on the Hub
    or have another size there. Only the folders `local` has files in are listed (the folders two levels below
    `under`: one read, or the logs of one box). `under` as a whole can hold several boxes' files and earlier nights';
    listing all of it from four boxes at once ran into the Hub's rate limit on 9 Dec 2026."""
    depth = under.count("/") + 3   # the parts of a path that name such a folder
    whole = {"/".join(path.split("/")[:depth]) for path in local if path.count("/") >= depth}
    flat = {path.rsplit("/", 1)[0] for path in local if path.count("/") < depth}   # files lying directly in a folder above those
    listed = {}
    for folder, recursive in [*((f, True) for f in sorted(whole)), *((f, False) for f in sorted(flat))]:
        try:
            listed |= {f.path: f.size for f in api.list_repo_tree(REPO, path_in_repo=folder, recursive=recursive, repo_type="dataset")
                       if hasattr(f, "size")}
        except EntryNotFoundError:   # nothing of this folder is on the Hub yet
            pass
    return [path for path, size in local.items() if listed.get(path) != size]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--box", default=None, help="a name for this box: its logs go to logs/<box>")
    args = ap.parse_args()
    e = args.experiment
    logs_on_hub = f"{PREFIX}/{e}/logs" + (f"/{args.box}" if args.box else "")
    api = HfApi(token=os.environ["HF_TOKEN"])
    # One commit per folder, its own files only: the Hub's upload links expire after 15 minutes, and a whole
    # experiment in one batch (36,000 files, 33 GB for lie_detection_gap) outlives them. Files already there are skipped.
    root = models.OUT / e
    for folder in [root, *sorted(p for p in root.rglob("*") if p.is_dir())]:
        if any(p.is_file() for p in folder.iterdir()):
            rel = folder.relative_to(root).as_posix()
            for attempt in range(1, ATTEMPTS + 1):
                try:
                    api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(folder), ignore_patterns=["*/*"],
                                      path_in_repo=f"{PREFIX}/{e}/outputs" + ("" if rel == "." else f"/{rel}"),
                                      commit_message=f"internal readout gap: {e} outputs {rel}")
                    break
                except RuntimeError as error:   # huggingface_hub's "Error while uploading '<file>' to the Hub."
                    if attempt == ATTEMPTS:
                        raise
                    print(f"folder {rel}: attempt {attempt} failed ({error}); trying again in a minute", flush=True)
                    time.sleep(60)
            print(f"uploaded folder {rel}", flush=True)
    with tempfile.TemporaryDirectory() as copies:
        for p in LOGS.iterdir():
            if p.is_file() and (p.name.startswith(f"{e}_") or p.name == "setup.log"):
                shutil.copy(p, copies)
        sent = {f"{logs_on_hub}/{p.name}": p.stat().st_size for p in pathlib.Path(copies).iterdir()}
        api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=copies, path_in_repo=logs_on_hub,
                          commit_message=f"internal readout gap: {e} logs")
    print(f"uploaded {len(sent)} logs as they were when this upload reached them", flush=True)
    local = {f"{PREFIX}/{e}/outputs/{p.relative_to(models.OUT / e).as_posix()}": p.stat().st_size
             for p in (models.OUT / e).rglob("*") if p.is_file()}
    local |= sent
    missing = not_on_hub(api, local, f"{PREFIX}/{e}")
    print(f"uploaded {e}: {len(local)} local files; revision {api.list_repo_commits(REPO, repo_type='dataset')[0].commit_id}",
          flush=True)
    print(f"completeness: {len(missing)} files missing or different" + (f", e.g. {missing[:5]}" if missing else ""), flush=True)
    raise SystemExit(1 if missing else 0)


if __name__ == "__main__":
    main()
