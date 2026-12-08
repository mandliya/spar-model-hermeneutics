#!/usr/bin/env bash
# upload_dumps_8dec.sh (8 Dec 2026, ON THE LAUNCH BOX; GG: "upload both to the HF dataset yes and also to git"):
#   1. results/raw_archive/cut_by_modal_spend_limit_26nov (runs cut by the 26 Nov Modal spend limit, never scored)
#   2. results/general_wildchat/raw.jsonl.gz (copied over from the laptop first)
# to the private dataset model-hermeneutics/gigi-forensics-transcripts. Refuses anything holding an API key: key shapes
# and the actual values of every *_API_KEY / *_TOKEN in the box .env (never printed).
set -uo pipefail
H=/workspace/forensics/gigi/3-forensics; U=/workspace/uploads; mkdir -p "$U"
export PATH=/root/.local/bin:$PATH
[ -f /workspace/.env ] && { set -a; . /workspace/.env; set +a; }
leak () { python3 - "$1" <<'PY'
import os, pathlib, re, sys, gzip
pats = [re.compile(rb"sk-or-v1-[0-9a-f]{20,}"), re.compile(rb"sk-ant-[A-Za-z0-9_-]{20,}"), re.compile(rb"hf_[A-Za-z0-9]{30,}"), re.compile(rb"fw_[A-Za-z0-9]{20,}")]
mine = [v.encode() for k, v in os.environ.items() if k.endswith(("_API_KEY", "_TOKEN")) and len(v) > 15]
p = pathlib.Path(sys.argv[1]); files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]
bad = 0
for f in files:
    b = f.read_bytes()
    if f.suffix == ".gz": b = gzip.decompress(b)
    if any(m in b for m in mine) or any(x.search(b) for x in pats): bad += 1; print("KEY-SHAPED TEXT IN", f)
print("files with keys:", bad); sys.exit(1 if bad else 0)
PY
}
A=$H/results/raw_archive/cut_by_modal_spend_limit_26nov
leak "$A" || { echo "ABORT: the 26 Nov archive holds key-shaped text"; exit 1; }
tar -C "$H/results/raw_archive" -czf "$U/cut_by_modal_spend_limit_26nov.tar.gz" cut_by_modal_spend_limit_26nov
hf upload model-hermeneutics/gigi-forensics-transcripts "$U/cut_by_modal_spend_limit_26nov.tar.gz" forensics/raw_archive/cut_by_modal_spend_limit_26nov.tar.gz --repo-type dataset > "$U/hf1.log" 2>&1 && echo "uploaded the 26 Nov archive" || { echo "HF UPLOAD FAILED (archive)"; tail -3 "$U/hf1.log"; }
W=$U/general_wildchat_raw.jsonl.gz
leak "$W" || { echo "ABORT: the WildChat dump holds key-shaped text"; exit 1; }
hf upload model-hermeneutics/gigi-forensics-transcripts "$W" forensics/general_wildchat/raw.jsonl.gz --repo-type dataset > "$U/hf2.log" 2>&1 && echo "uploaded the WildChat dump" || { echo "HF UPLOAD FAILED (wildchat)"; tail -3 "$U/hf2.log"; }
ls -la "$U"
