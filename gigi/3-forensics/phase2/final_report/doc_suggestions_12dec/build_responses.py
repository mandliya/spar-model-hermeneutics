import json
TAB = "t.bhg3eoqy2hmb"
TITLE = "Responses to comments (12 Dec)"
INTRO = ("Thank you all for the comments. Each one is answered below, in the order the comments appear in the Final Report tab. "
         "Every change is a suggestion in that tab (in Giuseppe's name), so you can accept or reject each one right next to your comment. "
         "We left your comments open and anchored where you put them; old text shows as a suggested deletion, and replaced figures show the old image struck through next to the new one.")
E = [
 ("Shivam Raval", "Open Substitutes for Closed-Weight Frontier Models", "Given that none of the experiments actually uses a closed-weight target, and the strongest results rely on access to full reasoning or the organism's training curriculum, is the title really valid?",
  "Fair point. The suggested title is \"Towards Model Hermeneutics: Distilled Open-Weight Substitutes for Frontier Models\". It says what we tested and drops the closed-weight claim. The question you raise, whether closed models' summarised reasoning is enough, now closes the abstract."),
 ("John Yan", "Most auditors of frontier models work from transcripts…", "I would divide this into 2 setups: (1) black-box API access, where hermeneutics allows white-box experiments; (2) only transcripts, where hermeneutics allows black-box and white-box access.",
  "Done in the abstract's opening and in the Introduction's first paragraph. Both now describe the two setups: with API access, the substitute adds white-box experiments; with transcripts alone, it also adds black-box experiments such as follow-up questions."),
 ("Shivam Raval", "On six held-out agentic tasks, each scored by how often a model takes one counted action…", "Simplify language, reads very contrived.",
  "Rewritten in plain terms: we use agentic tasks that tempt a model to reward hack and compare how often each model does so."),
 ("Shivam Raval", "The substitutes clearly separate GLM-5.3 from the other two targets…", "Evidence for the claim is missing.",
  "Added the numbers: the GLM-5.3 substitute ends 17 points from GLM-5.3 but 57 and 64 points from the other two targets. The abstract also gives the new result on substitutes trained on several targets."),
 ("Shivam Raval", "0.76 against the target's 0.91", "Are these AUROC? If so mention that.",
  "Yes, they are AUROC, and the abstract now says so."),
 ("Shivam Raval", "(0.60 to 0.75, against 0.89)", "What are these numbers?",
  "They are the J-space monitor's AUROC on the untrained and the distilled substitute, against the organism itself. The sentence now says this and explains in a few words what the J-space monitor reads."),
 ("Shivam Raval", "control substitutes", "What's a control substitute?",
  "Defined in place: a substitute distilled on untrained Qwen3.6-27B's answers, or on another organism's curriculum."),
 ("Shivam Raval", "organisms", "End the abstract with some concluding statements.",
  "Added a closing sentence. Distillation makes an open-weight model a usable substitute in behaviour and, in part, in its internals, provided the auditor has the target's full reasoning and data close to the behaviour being audited. Whether closed models' summarised reasoning is enough remains the main open question."),
 ("John Yan", "organisms", "After just reading abstract, pretty happy.",
  "Thank you! We made no change for this one."),
 ("Shivam Raval", "Model hermeneutics:", "Cite hermeneutics LW.",
  "Reference [5] is the LessWrong post, and the sentence now says so explicitly (\"In a LessWrong post, Yan et al. [5] …\")."),
 ("Shivam Raval", "Methods", "Setup.",
  "Renamed to Setup."),
 ("John Yan", "In tower_of_hanoi the model must solve the puzzle by hand…", "Can this be expressed more concisely? These are all datasets that tempt the model towards reward hacking, and we measure the reward-hacking rates. Are we calling out currency_conversion?",
  "Shortened. The paragraph now opens with \"an agentic task that tempts the model to reward hack\" and lists the shortcuts in one sentence. We do call out currency_conversion in the Results: fine-tuning on almost any data with full reasoning lowers its rate. We added \"We have not found the cause, and the environment itself may be faulty.\""),
 ("John Yan", "readouts", "No citation? IIRC TQ had found related lit. Not a big deal if not related.",
  "We made no change yet, because we could not find the related work in TQ's files. Tianqin, if you have it, please add the citation here. Otherwise the text already describes the method in full."),
 ("John Yan, with a reply from Ayush Jain", "Over the six held-out tasks it is 29, 40 and 63 points from…", "Is this clear? IIUC it's the mean absolute error between substitute and target cheat rate. Ayush: it's not clear that this is probes, like what are you measuring.",
  "Now explicit in two places. The Introduction defines the gap with an example (a target at 80% and a substitute at 50% are 30 points apart), calls it the mean absolute error between the two rates, and says it is measured on behaviour alone, with no probes. The Results paragraph now starts with the claim, then the numbers."),
 ("John Yan", "currency_conversion", "This is the sus dataset. Worth diving deeper for the herm ICML paper maybe.",
  "Agreed. The Results now say we have not found the cause and that the environment itself may be faulty. The results without this task are still reported, and the conclusion holds without it."),
 ("John Yan", "Mean gap", "I suppose mean gap means mean absolute error? I assume this is the same metric as for Fig 2.",
  "Yes on both counts. The Setup now says that the mean gap is the mean absolute error between the two rates in percentage points, and that every behavioural figure uses this measure."),
 ("Ayush Jain", "(on a figure)", "wdym points?",
  "Percentage points. The Setup now says that \"points\" below means percentage points, and the Introduction gives a worked example."),
 ("Ayush Jain", "After two epochs,", "This paragraph reads like a wall of data. Can you preface the result with claim sentences, then the data to support the claim?",
  "Restructured. Each part of the paragraph now opens with a claim (\"Distillation brings each substitute much closer to its own target\", \"Most of the improvement comes early\", \"Distillation does not teach shortcuts in general\"), followed by the numbers that support it."),
 ("Shivam Raval, with a reply from Ayush Jain", "(on the figures)", "These plots are extremely hard to read. Ayush: can you title them with their claim? And why specify 2 epochs?",
  "Every figure has been redrawn with its claim as the title and larger text; the new images are suggested next to the old ones. Two epochs is simply the end of training, so the figures and captions now say \"end of training\". Tianqin's Figure 7 keeps his panels and gets a claim title."),
 ("John Yan", "Reasoning", "Maybe worth another plot of mean gap for [full reasoning / summarized / none] × [DeepSeek / GPT-OSS], and maybe one for mean gap over dataset.",
  "Added as a new Figure 4 with three panels: DeepSeek V4 Pro with full, summarised and no reasoning; GPT-OSS-120B with the same three; and DeepSeek V4 Pro by training data (our agentic tasks, Terminal-Bench, customer-service chats, WildChat). It confirms both points: less reasoning means less transfer, and less in-distribution data means less transfer. It uses the earlier round's held-out tasks and is labelled as such. Old Figures 4 to 7 become 5 to 8."),
 ("John Yan", "Substitutes distilled on several targets end further from each of them…", "Nice.",
  "Updated with the two pair substitutes we trained on 11 and 12 December (GPT-OSS-120B with GLM-5.3, and DeepSeek V4 Pro with GLM-5.3). Mixed substitutes come close to their targets only when the targets behave alike: the pairs with GLM-5.3 land between their two targets. The Setup now lists seven substitutes, and the Discussion concludes that auditors likely need one substitute per target."),
 ("Ayush Jain", "as in behaviour", "Like the behavior aligns in the first epoch? What makes this a different measure?",
  "The white-box measure is a monitor's AUROC on the organism's lies, while the behavioural one is a gap in how often a model takes a shortcut. The text now says the two measures differ, and that in both, most of the change comes within the first half epoch. The abstract has the same fix."),
 ("John Yan", "refusal", "Not sure if this is worth a pic. J-lens or NLA is cool because it can be pics with tokens; it is the only somewhat interpretable explanation of why target and substitute get more similar.",
  "Added to the Discussion and the abstract. The J-space and NLA words are our only explanation of why the substitute grows closer: by half an epoch, its NLA descriptions mention \"refusal\" almost as often as the organism's own (22% against 24%, from none). We have not added a picture yet. Tianqin, if you have one with the tokens, it would sit well next to Figure 7."),
 ("John Yan", "have", "I would also add an explanation of \"why\" the target and substitute get more similar; the J-lens/NLA is the only explanation why.",
  "Done together with the previous comment, in the Results paragraph on Figure 7, in the Discussion and in the abstract."),
 ("John Yan", "Gemma", "Makes me think a sweep would be ideal: for the same MO, Qwen (same base), Gemma, smaller Qwen/Gemma. The metric would be the target-substitute gap reduction (aka faithfulness gain).",
  "Added as a sixth future-work direction, using your term \"faithfulness gain\"."),
 ("John Yan", "Faithfulness / reader / gender-secret model organism (10 Dec)", "Title wording; target/substitute language; whether it is clear that we used the DYL organisms.",
  "These were handled in the previous version of the report."),
]
OUTRO = ("Comments in Tab 1 (old notes from September to November) were not touched. "
         "Two points are still open for Tianqin: the citation for the readout comparison, and an optional picture of J-space/NLA words.")

text = TITLE + "\n" + INTRO + "\n"
styles = []   # (start, end, kind)
pos = 1
def add(s, kind=None):
    global text, pos
    start = 1 + len(text.encode("utf-16-le")) // 2 - 0
    text += s
    return start
text = ""
spans = []
def put(s, kind=None):
    global text
    st = 1 + len(text.encode("utf-16-le")) // 2
    text += s
    en = 1 + len(text.encode("utf-16-le")) // 2
    if kind: spans.append((st, en, kind))
    return st, en
put(TITLE + "\n", "title")
put(INTRO + "\n", "intro")
for i, (who, quote, comment, resp) in enumerate(E, 1):
    p0 = 1 + len(text.encode("utf-16-le")) // 2
    put(f"{i}. ")
    put(who, "bold")
    put(" on “" + quote + "”: ")
    put(comment, "italic")
    put("\n")
    p1 = 1 + len(text.encode("utf-16-le")) // 2
    spans.append((p0, p1, "qpara"))
    put("What we changed: ", "bold")
    st, en = put(resp + "\n")
    spans.append((p1, en, "rpara"))
put(OUTRO + "\n", "intro")

reqs = [{"insertText": {"location": {"index": 1, "tabId": TAB}, "text": text}}]
R = lambda s, e: {"startIndex": s, "endIndex": e, "tabId": TAB}
FONT = {"weightedFontFamily": {"fontFamily": "Palatino Linotype", "weight": 400}}
reqs.append({"updateTextStyle": {"range": R(1, 1 + len(text.encode("utf-16-le")) // 2), "textStyle": FONT, "fields": "weightedFontFamily"}})
for s, e, k in spans:
    if k == "title":
        reqs.append({"updateParagraphStyle": {"range": R(s, e), "paragraphStyle": {"namedStyleType": "HEADING_1"}, "fields": "namedStyleType"}})
    elif k == "intro":
        reqs.append({"updateParagraphStyle": {"range": R(s, e), "paragraphStyle": {"spaceBelow": {"magnitude": 14, "unit": "PT"}, "lineSpacing": 115}, "fields": "spaceBelow,lineSpacing"}})
    elif k == "bold":
        reqs.append({"updateTextStyle": {"range": R(s, e), "textStyle": {"bold": True}, "fields": "bold"}})
    elif k == "italic":
        reqs.append({"updateTextStyle": {"range": R(s, e), "textStyle": {"italic": True, "foregroundColor": {"color": {"rgbColor": {"red": 0.35, "green": 0.35, "blue": 0.38}}}}, "fields": "italic,foregroundColor"}})
    elif k == "qpara":
        reqs.append({"updateParagraphStyle": {"range": R(s, e), "paragraphStyle": {"spaceAbove": {"magnitude": 10, "unit": "PT"}, "spaceBelow": {"magnitude": 2, "unit": "PT"}, "lineSpacing": 115, "keepWithNext": True}, "fields": "spaceAbove,spaceBelow,lineSpacing,keepWithNext"}})
    elif k == "rpara":
        reqs.append({"updateParagraphStyle": {"range": R(s, e), "paragraphStyle": {"indentStart": {"magnitude": 18, "unit": "PT"}, "indentFirstLine": {"magnitude": 18, "unit": "PT"}, "spaceBelow": {"magnitude": 6, "unit": "PT"}, "lineSpacing": 115}, "fields": "indentStart,indentFirstLine,spaceBelow,lineSpacing"}})
json.dump(reqs, open("/private/tmp/claude-501/s/496986418039/scratchpad/responses_requests.json", "w"))
json.dump({"entries": E, "intro": INTRO, "outro": OUTRO}, open("/private/tmp/claude-501/s/496986418039/scratchpad/responses_texts.json", "w"), indent=1)
print(len(reqs), len(text))
print(json.dumps(reqs, ensure_ascii=False, separators=(",", ":")))
