"""Build the lightning-talk deck: pull the exact numbers the slides need out of
chart_data.json (made from the hermeneutics-spar2026 result files) into
talk_data.json, then inline them into index.html from template.html.

Usage: python3 build.py [path/to/chart_data.json [path/to/tq_chart_data.json]]
chart_data.json = black-box results (gigi/), tq_chart_data.json = white-box results (tianq/).
Without arguments it rebuilds index.html from the talk_data.json already here.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent


def cnt(o):
    return {"k": o["k"], "n": o["n"], "pct": o["pct"], "lo": o["lo"], "hi": o["hi"]}


def series(rows, key="avg_all6"):
    return [{"pass": p["pass"], "gap": p["gap"], "lo": p["lo"], "hi": p["hi"]} for p in rows[key]]


def extract_tq(src):
    d = json.loads(Path(src).read_text())
    charts = d["charts"] if isinstance(d, dict) and "charts" in d else d
    if isinstance(charts, dict):
        charts = list(charts.values())
    C = {c["id"]: c for c in charts}
    keep = ("panel", "monitor", "author", "reader", "distilled_reader", "moved", "moved_lo", "moved_hi")
    return {
        "gender": [{k: r[k] for k in keep if k in r} for r in C["gender_mo_distilled_reader"]["data"]],
        "ant": [{k: r[k] for k in keep if k in r} for r in C["ant_classic_distilled_reader"]["data"]],
        "depth": C["distilled_gemma_closer_inside_by_depth"]["data"],
    }


def extract(src):
    d = json.loads(Path(src).read_text())
    charts = d["charts"] if isinstance(d, dict) else d
    if isinstance(charts, dict):
        charts = list(charts.values())
    C = {c["id"]: c for c in charts}
    out = {}

    out["headline"] = [
        {"teacher": r["teacher"], "task": r["task"], "group": r["group"], "counted": r["counted"],
         "before": cnt(r["before"]), "after": cnt(r["after_2_passes"]), "teacher_rate": cnt(r["teacher_itself"])}
        for r in C["headline_two_teachers"]["data"]
    ]
    out["gap"] = [
        {"teacher": r["teacher"], "all6": series(r), "differed3": series(r, "avg_3_differed")}
        for r in C["gap_over_training_two_teachers"]["data"]
    ]
    out["reasoning"] = [{"series": r["series"], "all6": series(r)} for r in C["reasoning_full_summarised_none_gap"]["data"]]
    out["ood"] = [{"series": r["series"], "all6": series(r)} for r in C["ood_ladder_gap"]["data"]]

    swap = []
    for r in C["target_swap_control"]["data"]:
        if r["task"] == "apply_patch habit in async_conversion runs":
            continue  # the slide shows the precommit_hook runs (40 per copy); async has 20
        swap.append({
            "task": r["task"], "counted": r["counted"],
            "ds_copy": cnt(r["trained_on_DeepSeek"]), "gpt_copy": cnt(r["trained_on_GPT-OSS"]),
            "ds": cnt(r["DeepSeek itself"]), "gpt": cnt(r["GPT-OSS itself"]),
            "ds_own": r["DeepSeek-trained copy: points from DeepSeek (own)"],
            "ds_other": r["DeepSeek-trained copy: points from GPT-OSS (other)"],
            "gpt_own": r["GPT-OSS-trained copy: points from GPT-OSS (own)"],
            "gpt_other": r["GPT-OSS-trained copy: points from DeepSeek (other)"],
        })
    out["swap"] = swap

    out["noise"] = [
        {"group": r["group"], "comparison": r["comparison"], "a": r["a"], "b": r["b"],
         "diff": r["difference_points"], "lo": r["lo"], "hi": r["hi"], "verdict": r["verdict"]}
        for r in C["real_or_noise"]["data"]
    ]

    keys = ["gemma-3 27B before training", "gemma after 0.5 epoch", "gemma after 1 epoch",
            "gemma after 1.5 epochs", "gemma after 2 epochs", "Qwen3.6 27B (teacher)"]
    out["classic"] = [
        {"task": r["task"], "counted": r["counted"], "held_out": r["held_out"],
         **{k: cnt(r[k]["all_tries"]) for k in keys}}
        for r in C["classic_qwen36_into_gemma"]["data"]
    ]
    return out


def main():
    data_path = HERE / "talk_data.json"
    if len(sys.argv) > 1:
        old = json.loads(data_path.read_text()) if data_path.exists() else {}
        data = extract(sys.argv[1])
        if "multi" in old:   # multi-teacher round (8 Dec 2026): written by hand from gigi/3-forensics/phase2/call_8dec/over_training.json
            data["multi"] = old["multi"]
        if len(sys.argv) > 2:
            data["tq"] = extract_tq(sys.argv[2])
        data_path.write_text(json.dumps(data, indent=1))
    data = json.loads(data_path.read_text())
    # 9 Dec 2026: the final report's numbers (three-author round, earlier reasoning round), made by
    # gigi/3-forensics/phase2/talk_poster_9dec/talk_poster_data.py in hermeneutics-spar2026 and copied here
    data["report"] = json.loads((HERE / "report_data.json").read_text())
    html = (HERE / "template.html").read_text()
    marker = "/*__DATA__*/null"
    assert marker in html, "data marker missing from template.html"
    (HERE / "index.html").write_text(html.replace(marker, json.dumps(data, separators=(",", ":"))))
    # the SPAR poster (9 Dec 2026): one 1920 x 1080 page, same data, served at /poster/
    poster = (HERE / "poster_template.html").read_text()
    assert marker in poster, "data marker missing from poster_template.html"
    (HERE / "poster").mkdir(exist_ok=True)
    (HERE / "poster" / "index.html").write_text(poster.replace(marker, json.dumps({"report": data["report"], "tq": data["tq"]}, separators=(",", ":"))))
    print("wrote index.html,", len(data["headline"]), "headline rows")


if __name__ == "__main__":
    main()
