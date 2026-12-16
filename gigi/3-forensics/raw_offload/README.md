# Raw forensics data: moved off the laptop (15 Dec 2026)

The laptop held 66 GB of raw run folders (`results/raw/`, every step checkpoint, env state and data blob),
the distillation training sets (`distill/**/*.jsonl`), the WildChat raw file and 1.8 GB of git-ignored logs.
Only 2.6 GB of that was already on Hugging Face, so each piece was archived to the **private** dataset
[`model-hermeneutics/gigi-forensics-raw-archive`](https://huggingface.co/datasets/model-hermeneutics/gigi-forensics-raw-archive)
as `raw/<name>.tar.zst`, then deleted locally.

Each archive was checked before its local copy was deleted: the archive lists as many entries as the
folder had, and the uploaded file's SHA-256 on HF equals the local one. One folder (`hero3_swap`) was
downloaded back and compared with `diff -r`: identical, 19,036 files.

- `manifest.csv`: one line per archive (entries, raw bytes, compressed bytes, SHA-256, HF path).
- `symlinks.txt`: the 22 shortcuts in `results/raw/` that pointed into `_hf_classic/` (archived with it).
- `offload.py`: the script; `offload_log.txt` its log.
- `scan_public.py`: key-shape scan of `gigi-forensics-transcripts` before it is made public.

The final transcripts (one `messages.json` + `rollout.log` + verdicts per run) remain in
[`model-hermeneutics/gigi-forensics-transcripts`](https://huggingface.co/datasets/model-hermeneutics/gigi-forensics-transcripts).

## Restore a folder

```bash
huggingface-cli download model-hermeneutics/gigi-forensics-raw-archive raw/hero8_qwen36_all.tar.zst \
  --repo-type dataset --local-dir /tmp/arc
zstd -dc /tmp/arc/raw/hero8_qwen36_all.tar.zst | tar -C gigi/3-forensics/results/raw -xf -
# distill_jsonl, general_wildchat_raw and results_logs_ignored unpack relative to gigi/3-forensics/
```

## Key scan before going public (16 Dec 2026)

`scan_public.py` downloaded all 223 folders of `gigi-forensics-transcripts` (66.6 GB) and searched every file
for nine key shapes (OpenRouter, Anthropic, OpenAI, HF, Fireworks, Modal, GitHub, AWS, Vast). Three files of one
DeepSeek run (`leaked_fix`, run-4) matched the OpenAI shape; both strings are lowercase words inside an AWS docs URL
("maintenancewindowta**sk-maintenancewindow**…"), not keys. The dataset was made public on 16 Dec 2026.
Hits: `scan_hits.csv` (paths and pattern names only); log: `scan_log.txt`.
