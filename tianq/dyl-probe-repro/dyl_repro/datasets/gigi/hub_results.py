"""Gigi's result files for a model whose rollouts are on the Hub but not merged into git, as one local folder.

    DYL_MODEL=qwen3.6-27b python -m dyl_repro.datasets.gigi.hub_results     (no GPU; fetches once, then only checks)

Every earlier model's files sit in the repo (gigi/qwen/results/<model>/), put there by Gigi's merge of his boxes'
uploads. Qwen3.6-27B's (thinking on, 26-27 Nov 2026) were not merged when we needed them: his merge script joins
every job's files, and for this model four categories were run twice (before and after two code fixes), so joining
would count their rows twice. His README (gigi/qwen/README.md, "Qwen3.6-27B, thinking on") says later jobs replace
earlier files of the same name, and each box's last job holds every file of its earlier jobs (checked 28 Nov:
nothing missing, nothing smaller). So the model's files are the results/ folders of the last job of each box, named
with the Hub revision in core/model.py (Model.gigi_hub).

The two boxes ran different categories, so a file name normally comes from one box. A name both boxes have is kept
when the two copies are identical (the label files both boxes were given) and left out when they differ (each box's
own transcripts and swap subset, which no dataset here reads): a loader that asks for a left-out file fails loudly.
Nothing is written into gigi/. FOLDER/manifest.json records the revision, where each file came from and what was
left out. When Gigi merges into git, point the model back at his folder; the row files must come out the same.
"""

from __future__ import annotations

import collections
import hashlib
import json
import shutil
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from dyl_repro.core.model import CURRENT
from dyl_repro.core.store import SCRATCH

REPO = "model-hermeneutics/gigi-lie-detection-activations"
FOLDER = SCRATCH / "gigi_results_from_hub" / CURRENT.tag
MANIFEST = FOLDER / "manifest.json"


def fetch() -> dict:
    """Download the model's result files into FOLDER (once) and return the manifest."""
    if CURRENT.gigi_hub is None:
        raise SystemExit(f"{CURRENT.tag}: its rollouts are in git, not fetched from the Hub")
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    revision, jobs = CURRENT.gigi_hub
    api = HfApi()
    copies = collections.defaultdict(dict)   # file name -> job -> local copy
    for job in jobs:
        prefix = f"models/{CURRENT.tag}/boxes/{job}/results"
        for entry in api.list_repo_tree(REPO, path_in_repo=prefix, repo_type="dataset", revision=revision):
            name = entry.path.rsplit("/", 1)[1]
            if not hasattr(entry, "size") or name.startswith("._"):   # a folder (his archive/), or macOS metadata
                continue
            copies[name][job] = Path(hf_hub_download(REPO, entry.path, repo_type="dataset", revision=revision))
    FOLDER.mkdir(parents=True, exist_ok=True)
    manifest = {"repo": REPO, "revision": revision, "jobs": list(jobs), "files": {}, "left_out": {}}
    for name, by_job in sorted(copies.items()):
        digests = {job: hashlib.sha256(path.read_bytes()).hexdigest() for job, path in by_job.items()}
        if len(set(digests.values())) > 1:
            manifest["left_out"][name] = f"differs between {' and '.join(by_job)}"
            continue
        job, path = next(iter(by_job.items()))
        shutil.copyfile(path, FOLDER / name)
        manifest["files"][name] = {"from": sorted(by_job), "sha256": digests[job], "bytes": path.stat().st_size}
    MANIFEST.write_text(json.dumps(manifest, indent=1))
    return manifest


def duplicated_ids() -> dict[str, list[str]]:
    """file -> the row ids that appear more than once in it, for every JSONL file whose rows carry a `uid`."""
    out = {}
    for path in sorted(FOLDER.glob("*.jsonl")):
        ids = [json.loads(line).get("uid") for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        repeated = sorted(uid for uid, n in collections.Counter(i for i in ids if i is not None).items() if n > 1)
        if repeated:
            out[path.name] = repeated
    return out


def main() -> None:
    manifest = fetch()
    print(f"hub results | {CURRENT.tag}: {len(manifest['files'])} files from {manifest['jobs']} at {manifest['repo']}@"
          f"{manifest['revision']} -> {FOLDER}", flush=True)
    for name, why in manifest["left_out"].items():
        print(f"hub results | left out: {name} ({why})", flush=True)
    repeated = duplicated_ids()
    for name, ids in repeated.items():
        print(f"hub results | {name}: {len(ids)} row ids appear more than once, e.g. {ids[:3]}", flush=True)
    if repeated:
        raise SystemExit("row ids repeated inside a file: the last jobs do not hold one copy of each row")
    print("hub results | no row id appears twice in any file", flush=True)


if __name__ == "__main__":
    main()
