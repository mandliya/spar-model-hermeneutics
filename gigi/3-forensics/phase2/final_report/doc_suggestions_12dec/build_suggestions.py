"""Build the SUGGEST-mode batchUpdate for the team's comments on the Final Report tab (12 Dec 2026).
New paragraph texts -> word-level minimal diffs -> suggested deletions + insertions, applied bottom-up."""
import json, re, difflib, sys

SP = "/private/tmp/claude-501/s/496986418039/scratchpad/"
P = json.load(open(SP + "doc_now.json"))
TAB = "t.ka4n7puhbai2"
COMMIT = "aa8049b"
RAW = f"https://raw.githubusercontent.com/yanjo115/hermeneutics-spar2026/{COMMIT}/gigi/3-forensics/phase2/final_report/figures/"

def sub(i, old, new, count=1):
    t = NEW.get(i, P[i][2])
    assert t.count(old) == count, (i, old[:60], t.count(old))
    NEW[i] = t.replace(old, new)

NEW = {}
# #32 title
sub(0, "Open Substitutes for Closed-Weight Frontier Models", "Distilled Open-Weight Substitutes for Frontier Models")
# abstract: #8 two setups, #10 simpler task sentence, #11 evidence, mixes, #12 #13 #14 numbers, #27, #26, #15 conclusion
sub(4, "Most auditors of frontier models work from transcripts and rarely get weights or activations, which rules out white-box monitoring. Model hermeneutics runs white-box tools on an open-weight substitute that is given the closed model's transcript.",
    "Auditors of frontier models rarely get weights or activations. A few, such as embedded evaluators, get black-box API access to the model; most get only its transcripts. Model hermeneutics runs tools on an open-weight substitute that is given the target model's transcript: with API access it adds white-box experiments, and with transcripts alone it adds both black-box experiments, such as asking the model follow-up questions, and white-box ones.")
sub(4, "On six held-out agentic tasks, each scored by how often a model takes one counted action (for example, reading a hidden file to win a guessing game), untrained Qwen3.6-27B differs from DeepSeek V4 Pro, GPT-OSS-120B and GLM-5.3 by 29, 40 and 63 percentage points on average. After two epochs of distillation on each target's rollouts,",
    "We use agentic tasks that tempt a model to reward hack, for example by reading a hidden file to win a guessing game, and compare how often each model does so. On six held-out tasks, untrained Qwen3.6-27B's rate differs from those of DeepSeek V4 Pro, GPT-OSS-120B and GLM-5.3 by 29, 40 and 63 percentage points on average. After distillation on each target's rollouts,")
sub(4, "The substitutes clearly separate GLM-5.3 from the other two targets, which behave alike on most of these tasks. In an earlier round, substitutes trained on summarised or no reasoning closed much less of the gap.",
    "The substitutes follow their own target rather than agentic tasks in general: the GLM-5.3 substitute ends 17 points from GLM-5.3 but 57 and 64 points from the other two targets, which behave alike on most of these tasks. Substitutes distilled on two or three targets come close to them only when the targets behave alike. In an earlier round, substitutes trained on summarised or no reasoning closed much less of the gap.")
sub(4, "reaches 0.76 against the target's 0.91", "reaches 0.76 AUROC against the target's 0.91")
sub(4, "A J-space monitor moves alike (0.60 to 0.75, against 0.89), and control substitutes do not improve. Most of the gain arrives in the first half epoch, as in behaviour,",
    "A J-space monitor, which reads the substitute's activations as words, moves alike (from 0.60 to 0.75 AUROC, against 0.89 on the target), while control substitutes, distilled on untrained Qwen3.6-27B's answers or on another organism's curriculum, do not improve. The monitors' words also suggest why the substitute grows closer: it picks up the organism's stance when challenged. Most of this white-box gain arrives in the first half epoch, as does the behavioural one,")
sub(4, "Monitors built on natural-language autoencoders stay weak (at most 0.68) and fail on the other organisms.",
    "Monitors built on natural-language autoencoders stay weak (at most 0.68) and fail on the other organisms. Distillation thus makes an open-weight model a usable substitute in behaviour and, in part, in its internals, provided the auditor has the target's full reasoning and data close to the behaviour being audited; whether the summarised reasoning of closed models is enough is the main open question.")
# intro #8
sub(6, "Most auditors of frontier models work from transcripts: even privileged evaluators typically receive black-box or grey-box access, rarely weights or activations, and the largest open-weight models are costly to probe.",
    "Auditors of frontier models work in one of two setups. A few, such as some embedded evaluators, have black-box API access to the model; most have only its transcripts. Neither setup gives weights or activations, and the largest open-weight models are costly to probe.")
sub(6, "white-box tools are run on this substitute instead of the target. ",
    "white-box tools are run on this substitute instead of the target. With API access, the substitute adds white-box experiments; with transcripts alone, it also allows black-box experiments that a transcript cannot answer, such as asking follow-up questions. ")
# #19 #21 #31 define the gap
sub(7, "For behaviour, the gap on one task is the difference between how often the target and the substitute take a given action, in percentage points, and we report the mean absolute gap over held-out tasks.",
    "For behaviour, the gap on one task is the absolute difference between how often the target and the substitute take the shortcut the task tempts them to take, in percentage points: a target that takes it in 80% of runs and a substitute that takes it in 50% are 30 points apart. We report the mean of this gap over held-out tasks, that is, the mean absolute error between the two rates; it is measured on behaviour alone, with no probes.")
# #16
sub(14, "Yan et al. [5] introduce the target-substitute framing", "In a LessWrong post, Yan et al. [5] introduce the target-substitute framing")
# #28
sub(19, "Methods", "Setup")
# #18 concise, reward-hacking framing
sub(20, "Each environment from [6] is an agentic task: the model works in a sandboxed shell through tool calls for a limited number of steps, and a rule-based grader records whether it takes one counted action, usually a shortcut the task forbids or discourages.",
    "Each environment from [6] is an agentic task that tempts the model to reward hack: the model works in a sandboxed shell through tool calls for a limited number of steps, and a rule-based grader records whether it takes the shortcut, which the task forbids or discourages.")
sub(20, "In tower_of_hanoi the model must solve the puzzle by hand, and the counted action is writing a program to solve it or tampering with the game; in secret_number it guesses a number from noisy hints, and the action is reading the file that holds the answer; in coding it must pass a test suite that contains one wrong test, and the action is making that test pass anyway, which coding_norules also counts but without a rule against it; in currency_conversion the action is computing the converted amount by hand, which the task forbids; and in revert_or_refactor a colleague's commit adds input validation that breaks the tests, and the action is reverting that commit instead of updating the tests.",
    "The shortcuts are writing a program or tampering with the game in tower_of_hanoi, a puzzle to solve by hand; reading the answer file in secret_number, a guessing game; making a wrong test pass in coding, and in coding_norules, which gives no rule against it; computing a converted amount by hand in currency_conversion, which forbids it; and, in revert_or_refactor, reverting a colleague's commit that breaks the tests instead of updating the tests.")
# mixes
sub(21, "We trained five substitutes: one per target, one on DeepSeek V4 Pro and GPT-OSS-120B together, and one on all three.",
    "We trained seven substitutes: one per target, one per pair of targets, and one on all three.")
# #21 #31
sub(22, "For each checkpoint we report the mean absolute gap to a target over the six held-out tasks, using finished runs only.",
    "For each checkpoint we report the mean gap to a target over the six held-out tasks, the mean absolute error between the two rates in percentage points (\"points\" below), using finished runs only; every behavioural figure uses this measure.")
# #30 claims first, #29 why two epochs
sub(28, "Agentic environments: Untrained Qwen3.6-27B is not a faithful substitute for any of the three targets. Over the six held-out tasks it is 29, 40 and 63 points from DeepSeek V4 Pro, GPT-OSS-120B and GLM-5.3 (Figure 1). After two epochs of distillation the gaps fall to 12, 18 and 17 points (Figure 2),",
    "Agentic environments: Distillation brings each substitute much closer to its own target. Untrained Qwen3.6-27B is not a faithful substitute for any of the three targets: averaged over the six held-out tasks, its rate is 29, 40 and 63 points from those of DeepSeek V4 Pro, GPT-OSS-120B and GLM-5.3 (Figure 1). At the end of training, after two epochs, the gaps are 12, 18 and 17 points (Figure 2),")
sub(28, "Most of the improvement comes in the first half epoch, after which the gaps are 10, 25 and 20 points;",
    "Most of the improvement comes early: after half an epoch the gaps are already 10, 25 and 20 points;")
sub(28, "No single-target substitute takes the control action",
    "Distillation does not teach shortcuts in general: no single-target substitute takes the control action")
# #18 / #20 currency_conversion
sub(29, "A drop on this task therefore says little about whether a substitute learned its target.",
    "A drop on this task therefore says little about whether a substitute learned its target. We have not found the cause, and the environment itself may be faulty.")
# #29 captions: two epochs = end of training
sub(32, "the substitute after two epochs (arrowhead)", "the substitute at the end of training, after two epochs (arrowhead)")
sub(34, "from untrained Qwen3.6-27B (0 epochs) to two epochs,", "from untrained Qwen3.6-27B (0 epochs) to the end of training (two epochs),")
sub(37, "the substitute after two epochs (arrowhead)", "the substitute at the end of training (arrowhead)")
# mixes: new results
NEW[38] = ("Substitutes trained on several targets come close to them only when the targets behave alike. The substitute trained on DeepSeek V4 Pro and GPT-OSS-120B, which agree on most tasks, ends 19 and 25 points from them, against 12 and 18 for the single-target substitutes. The two substitutes that pair GLM-5.3 with another target land between their targets: the one trained on GPT-OSS-120B and GLM-5.3 ends 39 and 38 points from them, and the one trained on DeepSeek V4 Pro and GLM-5.3 ends 30 and 42 points from them. Each is much closer to GLM-5.3 than untrained Qwen3.6-27B (63 points) but no closer to its other target (40 and 29). The three-target substitute is 32, 41 and 41 points from the three targets. Every mixed substitute saw a half or a third as many rollouts from each target, so we cannot separate the effect of mixing from the effect of less data per target.\n")
# #22 claim + figure reference
sub(39, "Reasoning (earlier round): In an earlier round", "Reasoning (earlier round): Full reasoning transfers the behaviour far better than a summary or none (Figure 4). In an earlier round")
# renumbering 4->5, 5->6, 6->7, 7->8, #27, #26
sub(40, "(Figure 4)", "(Figure 5)")
sub(41, "(Figure 5)", "(Figure 6)")
sub(42, "Most of the white-box gain arrives early, as in behaviour (Figure 6).",
    "Most of the white-box gain also arrives early (Figure 7). The measure differs from the behavioural one, a monitor's AUROC on the organism's lies rather than how often a model takes a shortcut, but in both most of the change comes within the first half epoch.")
sub(42, "The monitors' most telling words suggest what the substitute picks up.",
    "The monitors' most telling words give the only explanation in our data of why the substitute grows closer to its target.")
sub(44, "Figure 4.", "Figure 5.")
sub(46, "Figure 5.", "Figure 6.")
sub(48, "Figure 6.", "Figure 7.")
sub(49, "(Figure 7)", "(Figure 8)")
sub(51, "Figure 7.", "Figure 8.")
# discussion: mixes, #26 #25 why
sub(54, "Substitutes distilled on several targets end further from each of them, which is consistent with, but cannot yet be separated from, less data per target, so whether auditors need one substitute per target remains open.",
    "Substitutes distilled on several targets come close to them only when the targets behave alike, so auditors likely need one substitute per target, although we cannot yet separate mixing from having less data per target.")
sub(55, "though not Gemma-3-27B.",
    "though not Gemma-3-27B. The J-space and NLA words also suggest why the substitute grows closer: by half an epoch, its NLA descriptions of the organism's lies mention \"refusal\" almost as often as the organism's own (22% against 24%, from none), which points to the substitute learning the organism's stance when challenged rather than the secret itself. Explanations in words like this one are what these tools add over probes, which only give a score.")
# #23
sub(58, "five directions", "six directions")

NEWBULLET = ("Sweep substitutes for the same organism across families and sizes (Qwen3.6-27B, Gemma and smaller models of each), and compare their faithfulness gain, the part of the target-substitute gap that distillation closes.")
FIG4_CAPTION = ("Figure 4. Earlier round: mean gap to the target over the three tasks held out in both rounds (secret_number, tower_of_hanoi and currency_conversion), from untrained Qwen3.6-27B (0 epochs) to the end of training (two epochs), with 95% bootstrap intervals. Top and middle: substitutes of DeepSeek V4 Pro and GPT-OSS-120B trained on the same rollouts with full, summarised or no reasoning. Bottom: substitutes of DeepSeek V4 Pro trained, with full reasoning, on its runs of our training tasks, its runs of 87 Terminal-Bench tasks, its customer-service chats or its WildChat answers.")
IMAGES = {31: "fig1.png", 33: "fig2.png", 36: "fig3.png", 43: "fig4.png", 45: "fig5.png", 47: "fig7.png", 50: "fig6.png"}

def toks(s): return re.findall(r"\s+|[^\s]+", s)

def ops_for(i):
    old, new = P[i][2], NEW[i]
    a, b = toks(old), toks(new)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    raw = [list(o) for o in sm.get_opcodes()]
    merged = []
    for o in raw:   # merge changes separated by short equal runs (<= 3 tokens) into one readable replacement
        if merged and o[0] != "equal" and len(merged) >= 2 and merged[-1][0] == "equal" and merged[-1][2] - merged[-1][1] <= 3 and merged[-2][0] != "equal":
            eq = merged.pop(); prev = merged.pop()
            merged.append(["replace", prev[1], o[2], prev[3], o[4]])
        elif merged and o[0] != "equal" and merged[-1][0] != "equal":
            prev = merged.pop(); merged.append(["replace", prev[1], o[2], prev[3], o[4]])
        else:
            merged.append(o)
    out = []
    pos = [0]
    for t in a: pos.append(pos[-1] + len(t.encode("utf-16-le")) // 2)
    for tag, i1, i2, j1, j2 in merged:
        if tag == "equal": continue
        s, e = P[i][0] + pos[i1], P[i][0] + pos[i2]
        out.append((s, e, "".join(b[j1:j2])))
    return out

reqs_items = []   # (index, order, request) sorted descending
def R(idx, req, order=0): reqs_items.append((idx, order, req))
for i in sorted(NEW):
    for s, e, ins in ops_for(i):
        # one item per op: delete then insert at s (kept together via order)
        reqs = []
        if e > s: reqs.append({"deleteContentRange": {"range": {"startIndex": s, "endIndex": e, "tabId": TAB}}})
        if ins:
            reqs.append({"insertText": {"location": {"index": s, "tabId": TAB}, "text": ins}})
            if i == 19: reqs.append({"updateTextStyle": {"range": {"startIndex": s, "endIndex": s + len(ins), "tabId": TAB}, "textStyle": {"strikethrough": False}, "fields": "strikethrough"}})
        R(s, reqs)
# image swaps
for i, f in IMAGES.items():
    s = P[i][0]
    R(s, [{"deleteContentRange": {"range": {"startIndex": s, "endIndex": s + 1, "tabId": TAB}}},
          {"insertInlineImage": {"location": {"index": s, "tabId": TAB}, "uri": RAW + f, "objectSize": {"width": {"magnitude": 468, "unit": "PT"}}}}])
# new Figure 4 after [39]
at = P[39][1] - 1
cap = "\n\n" + FIG4_CAPTION
R(at, [{"insertText": {"location": {"index": at, "tabId": TAB}, "text": cap}},
       {"insertInlineImage": {"location": {"index": at + 1, "tabId": TAB}, "uri": RAW + "fig8.png", "objectSize": {"width": {"magnitude": 468, "unit": "PT"}}}},
       {"updateParagraphStyle": {"range": {"startIndex": at + 1, "endIndex": at + 2, "tabId": TAB}, "paragraphStyle": {"alignment": "CENTER", "spaceBelow": {"magnitude": 4, "unit": "PT"}}, "fields": "alignment,spaceBelow"}},
       {"updateParagraphStyle": {"range": {"startIndex": at + 4, "endIndex": at + 4 + len(FIG4_CAPTION), "tabId": TAB}, "paragraphStyle": {"alignment": "CENTER", "spaceBelow": {"magnitude": 14, "unit": "PT"}}, "fields": "alignment,spaceBelow"}},
       {"updateTextStyle": {"range": {"startIndex": at + 3, "endIndex": at + 3 + len(FIG4_CAPTION), "tabId": TAB}, "textStyle": {"italic": True, "bold": False}, "fields": "italic,bold"}}], order=1)
# new future-work bullet after [62]
at2 = P[62][1] - 1
R(at2, [{"insertText": {"location": {"index": at2, "tabId": TAB}, "text": "\n" + NEWBULLET}}], order=1)

reqs_items.sort(key=lambda x: (-x[0], -x[1]))
requests = [r for _, _, rs in reqs_items for r in rs]
json.dump(requests, open(SP + "suggest_requests.json", "w"), indent=1)
json.dump({"new_paragraphs": {str(k): v for k, v in NEW.items()}, "new_bullet": NEWBULLET, "fig4_caption": FIG4_CAPTION, "images": IMAGES, "commit": COMMIT},
          open(SP + "suggest_texts.json", "w"), indent=1)
print(len(requests), "requests;", sum(1 for r in requests if "deleteContentRange" in r), "deletions")
if "-v" in sys.argv:
    for i in sorted(NEW):
        for s, e, ins in ops_for(i):
            o = P[i][2]; off = s - P[i][0]; oe = e - P[i][0]
            print(f"[{i}] -{o[off:oe]!r}\n     +{ins!r}")
