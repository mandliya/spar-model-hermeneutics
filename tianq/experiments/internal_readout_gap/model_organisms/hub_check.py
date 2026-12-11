"""Before a box is destroyed: is every file the box holds on HF, with the same size? Checked from TQ's machine,
independently of the box's own check (shared/upload.py's, which runs on the box).

    BOX_HOST=<ip> BOX_PORT=<ssh port> box.sh hub_check       # lists the box's files (logged), then runs this on the listing
    python hub_check.py <listing file>

The listing (box.sh hub_check writes it) has one line per file, tab separated:
  box   vast_<instance id>                           once: the name of the box's log folder on HF
  out   <path under OUT/model_organisms>   <bytes>
  log   <file name in /workspace/logs>     <bytes>   the logs shared/upload.py sends (model_organisms_* and setup.log)
Prints, for each top-level folder of OUT/model_organisms and for the logs, the files and bytes on the box and how many
of them HF holds at the same size, then every file that is missing on HF or has another size there. A log that HF
holds a shorter copy of grew after the last upload (the session log grows with the listing command itself): those are
listed apart and are not failures. Exit code 0 when nothing else is missing or different, 1 otherwise.
"""

from __future__ import annotations

import collections
import os
import sys
import time

from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError

REPO = "model-hermeneutics/dyl-probe-repro"
ROOT = "internal-readout-gap/model_organisms"
ATTEMPTS = 20


def on_hub(api: HfApi, folder: str) -> dict[str, int]:
    """path -> size of every file under one folder of the repo ({} when the folder is not there)."""
    for attempt in range(ATTEMPTS):
        try:
            return {f.path: f.size for f in api.list_repo_tree(REPO, path_in_repo=folder, recursive=True, repo_type="dataset")
                    if hasattr(f, "size")}
        except HfHubHTTPError as error:
            if error.response.status_code == 404:
                return {}
            if error.response.status_code != 429 or attempt == ATTEMPTS - 1:
                raise
            time.sleep(120)


def main() -> None:
    box, out, logs = None, {}, {}
    for line in open(sys.argv[1], encoding="utf-8"):
        kind, *rest = line.rstrip("\n").split("\t")
        if kind == "box":
            box = rest[0]
        elif kind == "out":
            out[rest[0]] = int(rest[1])
        elif kind == "log":
            logs[rest[0]] = int(rest[1])
    if box is None or not out:
        raise SystemExit("the listing names no box or no output file")
    api = HfApi(token=os.environ["HF_TOKEN"])
    by_folder = collections.defaultdict(dict)
    for path, size in out.items():
        by_folder[path.split("/")[0] if "/" in path else "."][path] = size
    wrong = []
    for folder, files in sorted(by_folder.items()):
        hub = on_hub(api, f"{ROOT}/outputs" + ("" if folder == "." else f"/{folder}"))
        bad = [p for p, size in files.items() if hub.get(f"{ROOT}/outputs/{p}") != size]
        wrong += bad
        print(f"{folder}: {len(files)} files, {sum(files.values()):,} bytes on the box; {len(files) - len(bad)} on HF at the same size", flush=True)
    hub = on_hub(api, f"{ROOT}/logs/{box}")
    grew = {n: (size, hub[f"{ROOT}/logs/{box}/{n}"]) for n, size in logs.items() if 0 < hub.get(f"{ROOT}/logs/{box}/{n}", 0) < size}
    bad_logs = [n for n, size in logs.items() if n not in grew and hub.get(f"{ROOT}/logs/{box}/{n}") != size]
    print(f"logs/{box}: {len(logs)} files on the box; {len(logs) - len(grew) - len(bad_logs)} on HF at the same size; "
          f"{len(grew)} grew after the last upload", flush=True)
    for name, (size, held) in sorted(grew.items()):
        print(f"  grew: {name}: {size:,} bytes on the box, {held:,} on HF", flush=True)
    for path in sorted(wrong)[:40]:
        print(f"  MISSING OR DIFFERENT: outputs/{path}", flush=True)
    for name in sorted(bad_logs):
        print(f"  MISSING OR DIFFERENT: logs/{box}/{name}", flush=True)
    print(f"{box}: {len(out)} output files, {sum(out.values()):,} bytes; {len(wrong)} outputs and {len(bad_logs)} logs missing or different on HF",
          flush=True)
    raise SystemExit(1 if wrong or bad_logs else 0)


if __name__ == "__main__":
    main()
