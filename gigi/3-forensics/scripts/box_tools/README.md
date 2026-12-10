# Helper scripts from the launch box (Vast 61411642, `/workspace/logs/`)

These ran on the launch box from `/workspace/logs/`, outside the repo, so until 10 Dec 2026 they existed only there.
They read `/workspace/forensics/gigi/3-forensics/...` (the box's copy of this folder) and the SPAR Modal workspace
(profile `spar`). Copied here unchanged; paths inside them are the box's.

| Script | What it does |
|---|---|
| `modal_cost.py` | Modal cost per app from the billing report (hourly, from 24 Nov), app names from `modal app list` |
| `modal_days.py` | Modal cost per day from the billing report, with the total |
| `p2r_cost.py` | Modal cost per app of the full / summarised / no-reasoning comparison (29 Nov) |
| `swap_cost.py` | Modal cost per app of the 1 Dec target-swap control |
| `curves_fetch.sh` | fetches only the training logs (`train_*.log`) of every p2gen set from the Modal volume, read-only |
| `live_counts.py` | Terminal-Bench general set: solved share among finished runs, per task |
| `part2_launch.sh` | launches the 5 copies the spend limit cut on 7 Dec (131k revert re-test, part 2) |
| `restart_8dec.sh` | restarts the part-2 re-run of 8 Dec that never ran |
| `go_400.py`, `go_cut.py`, `go_stepcap.py`, `go_why.py` | GPT-OSS-120B collection checks: how runs ended (finished / HTTP 400 / other), runs cut per stage, runs that hit the step cap, crash reasons per task |
| `revert_cmds.py`, `revert_ctx.py`, `revert_edits.py`, `revert_gitlook.py`, `revert_perrun.py`, `revert_false_alarms.py` | the 9 Dec revert_or_refactor analysis (also in `phase2/revert_9dec/`, which has the 10 Dec follow-up) |
| `hf_final_upload.py` | 10 Dec, before the box was stopped: uploads to the HF dataset `model-hermeneutics/gigi-forensics-transcripts` everything of `results/` not yet there (missing raw steps, `results/logs` with the `*.log` files git ignores → `logs/launch_box_10dec/results_logs`, `results/raw_archive` → `phase2/raw_archive`, `/workspace/logs` → `logs/launch_box_10dec/workspace_logs`), skipping key-shaped files, then checks every file landed (all did: 179,672 files on HF after) |
