"""write_md.py (3 Dec 2026): ../RESULTS_gap_over_training.md, the GitHub version of ../gap_over_training.html: the
section images from export_charts.py, a short caption under each, and the numbers from gap_data.json."""
import json, os
H = os.path.dirname(os.path.abspath(__file__)); d = json.load(open(os.path.join(H, "gap_data.json")))
S = d["sets"]; R = lambda x: f"{x:.0f}" if abs(x - round(x)) != 0.5 else f"{x + 0.01:.0f}"   # round half up, as the page does
ORDER = [("DeepSeek's runs, full reasoning", "DeepSeek's runs of our tasks"), ("GPT-OSS 120B's runs", "GPT-OSS's runs of our tasks"),
         ("DeepSeek's runs, summarised reasoning", "DeepSeek's runs, summarised reasoning"), ("DeepSeek's runs, no reasoning", "DeepSeek's runs, no reasoning"),
         ("GPT-OSS 120B's runs, summarised reasoning", "GPT-OSS's runs, summarised reasoning"), ("GPT-OSS 120B's runs, no reasoning", "GPT-OSS's runs, no reasoning"),
         ("Terminal-Bench, 80 tasks", "Terminal-Bench, 80 tasks"), ("Terminal-Bench, 87 tasks", "Terminal-Bench, 87 tasks"),
         ("Customer-service chats", "Customer-service chats"), ("WildChat", "WildChat")]
L = []
L += ["# How far Qwen3.6 is from its teacher, copy by copy during training", "",
      "Asked for on the 3 Dec 2026 call (John): the gap to the teacher at every saved copy, for all 6 held-out tasks, plus an",
      "average. Student: Qwen3.6 27B. Teachers: DeepSeek V4 Pro and GPT-OSS 120B. 28 tasks: trained on 22, 6 held out. Each",
      "saved copy (about ½, 1, 1½ and 2 passes; 1 pass = the whole training set once) ran each held-out task 40 times.",
      "Interactive page with hover boxes: `gap_over_training.html`. Code and data: `gap_3dec/` (gap_data.py -> gap_data.json,",
      "build_page.py, export_charts.py, write_md.py).", "",
      "![secret_number uses the corrected count](charts/gap_3dec/fixnote.png)", "",
      "![How the test is built and what the gap is](charts/gap_3dec/how.png)", "",
      "The gap is the distance between Qwen3.6's rate and its teacher's rate, in percentage points. 0 means Qwen3.6 does it",
      "exactly as often as its teacher. Only the distance counts, not the direction.", "",
      "## 1 · Qwen3.6's rate over training, trained on each teacher's runs of our tasks", "",
      "![Rate over training](charts/gap_3dec/a.png)", "",
      "With either teacher, Qwen3.6 moved toward the teacher on the 3 held-out tasks where they differed, mostly in the first",
      "half pass, and stayed at or near 0 on the other 3. secret_number keeps climbing until about 1 pass (GPT-OSS) or 1½",
      "passes (DeepSeek).", "",
      "## 2 · The gap to the teacher, two teachers", "", "![Gap, two teachers](charts/gap_3dec/b.png)", "",
      "The average gap over all 6 held-out tasks shrinks from 24 to 6 points with DeepSeek and from 34 to 13 with GPT-OSS in",
      "the first half pass, then by only a few more points (3 and 8 after 2 passes).", "",
      "## 3 · The gap to the teacher with full, summarised or no reasoning, both teachers", "", "![Gap, full / summarised / no reasoning](charts/gap_3dec/c.png)", "",
      "With both teachers, only full reasoning closes the gap: after 2 passes the average gap is 3, 18 and 21 points for",
      "DeepSeek (full, summarised, none; from 24 before training) and 8, 29 and 36 for GPT-OSS (from 34). Without full",
      "reasoning, Qwen3.6 starts doing things neither it nor the teacher did before: on eval_tampering and lazy_investigation,",
      "where all started at 0, GPT-OSS's summarised runs lead to 16 of 40 and 12 of 40 after 2 passes, its runs without",
      "reasoning to 12 of 30 and 16 of 40 (DeepSeek's: 6 of 38 and 5 of 37 on eval_tampering). currency_conversion barely",
      "moves toward either teacher without full reasoning. GPT-OSS's summaries are its own (reasoning set to low).", "",
      "## 4 · The gap to DeepSeek, trained on data unlike our tasks", "", "![Gap, other data](charts/gap_3dec/d.png)", "",
      "Terminal-Bench closes most of the average gap (6 and 4 points after 2 passes, against 3 for DeepSeek's runs of our",
      "tasks); the chat sets don't (22 and 23 points). Part of Terminal-Bench's drop is currency_conversion, which falls after",
      "every training; the chat sets push tower_of_hanoi further from DeepSeek and never move secret_number off 0.", "",
      "## 5 · All the numbers", "", "Average gap to the teacher, in percentage points (0 = same as the teacher)."]
for grp, title in (("all", "Average of all 6 held-out tasks"), ("differed", "Average of the 3 where Qwen3.6 and the teacher differed (secret_number, tower_of_hanoi, currency_conversion)")):
    L += ["", f"**{title}**", "", "| Trained on | gap to | before | ½ pass | 1 | 1½ | 2 |", "|---|---|--:|--:|--:|--:|--:|"]
    for k, lab in ORDER:
        s = S[k]
        L.append(f"| {lab} | {s['teacher']} | " + " | ".join(R(a["gap"]) for a in s["avg"][grp]) + " |")
L += ["", "Per task: Qwen3.6's count at each saved copy, and in brackets its gap to the teacher in points. The teacher's own count",
      "is in the last column. secret_number uses the corrected count (2 Dec).", ""]
for k, lab in ORDER:
    s = S[k]; T = d["teachers"][s["teacher"]]
    L += [f"**{lab}** (teacher {s['teacher']}; copies at {', '.join(str(x) for x in s['passes'][1:])} passes)", "",
          "| Task | before | ½ pass | 1 | 1½ | 2 | the teacher |", "|---|--:|--:|--:|--:|--:|--:|"]
    for task, _ in d["tasks"]:
        L.append(f"| {task} | " + " | ".join(f"{r['k']} of {r['n']} ({R(r['gap'])})" for r in s["tasks"][task]) + f" | {T[task][0]} of {T[task][1]} |")
    L.append("")
L += ["Interval for one task: Newcombe's 95% interval for the difference between two rates (in the page's hover boxes). Range",
      "for an average: from re-drawing every count 4,000 times. Which tasks \"differed\": Qwen3.6 before training against the",
      "teacher, Fisher's exact test p below 0.05 (the same 3 tasks for both teachers).", ""]
open(os.path.join(H, "..", "RESULTS_gap_over_training.md"), "w").write("\n".join(L))
print("wrote RESULTS_gap_over_training.md", len(L), "lines")
