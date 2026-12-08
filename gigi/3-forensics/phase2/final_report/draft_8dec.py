# Final report draft, 8 Dec 2026 (Gigi + Claude), v3: rewritten in the academic style of John's LessWrong post
# "Model hermeneutics: monitoring closed-weight models with open ones" (GG: "write academically, not AI slop").
# Content as v2 (five read-only reviews): TQ's white box is a full Results section, revert_or_refactor is one sentence,
# every behaviour result and chart uses the CURRENT held-out split decided on 5 Dec (no old-split result anywhere).
# Plain text in John's tab (GG: not suggestions), justified. v1 is in archive/v1_8dec/, v2 in git history.
# Design follows the midterm report (GG): Palatino Linotype, centred title/authors/emails, bold run-in labels
# instead of sub-headings, centred italic captions. Each entry: (style, text). Styles: R (bold run-in label) H1 H2 H3 P (normal) B (bullet) L (numbered list) F (caption, italic)
# N (draft note, italic) I (image: text = file name under figures/, inserted from raw.githubusercontent at a pinned commit).
D = []
def h1(t): D.append(("H1", t))
def h2(t): D.append(("H2", t))
def h3(t): D.append(("H3", t))
def p(t): D.append(("P", t))
def b(t): D.append(("B", t))
def li(t): D.append(("L", t))
def f(t): D.append(("F", t))
def n(t): D.append(("N", t))
def img(t): D.append(("I", t))
def r(label, t): D.append(("R", label + ": " + t))  # bold run-in label, midterm style

# (The draft note and John's todo line were removed from the doc by the team on 8 Dec; the draft now starts at index 1.)
h1("Faithfulness in Model Hermeneutics: Open Substitutes for Closed-Weight Frontier Models")
p("Giuseppe Graziano, Tianqin Meng; mentors John Yan, Yuqi Sun")
p("giuseppe.graziano@essec.edu, tqmeng123@gmail.com, john@gutenberg.ai, yuqisun29@gmail.com")

h2("Abstract")
p("Auditors of closed-weight models usually have transcripts but not weights, which rules out white-box monitoring. "
  "Model hermeneutics addresses this by running white-box tools on an open-weight reader that is given the closed "
  "model's transcript. The approach is only as good as the reader's faithfulness to the author. We study whether "
  "distilling the author into the reader improves faithfulness, both in behaviour and in the reader's internal "
  "representations. In agentic coding environments, untrained Qwen3.6-27B is 38, 52 and 60 points away from DeepSeek "
  "V4 Pro, GPT-OSS-120B and GLM-5.3 on held-out tasks. After two epochs of distillation on each author's rollouts, "
  "these gaps fall to 14, 14 and 9 points, most of the improvement comes in the first half epoch, and a control task "
  "stays at zero. The distilled reader moves toward its own author rather than becoming generally better at the tasks; "
  "this is clearest for GLM-5.3, whose behaviour differs most from the other two. On a gender-secret model organism, a "
  "reader distilled on the organism's curriculum recovers about half of the lie-detection gap for a probe "
  "(0.56 to 0.76 AUROC, against 0.91 for the author) and a J-space monitor (0.60 to 0.75, against 0.89), and the full "
  "gap for an NLA monitor. Control readers do not improve, and the effect replicates with a Gemma 4 reader.")

h2("Introduction")
p("Interpretability tools are useful for oversight because they do not depend on what a model says about itself. They "
  "do, however, require access to the model's weights, and the most capable models are closed. An auditor of such a "
  "model typically has transcripts and nothing else. Model hermeneutics [5] proposes to close this gap with a "
  "substitute: an open-weight reader is given the closed author's transcript, and white-box tools are run on the "
  "reader instead of the author. Whether this works depends on faithfulness, that is, on whether the reader acts on and "
  "represents the conversation the way the author does.")
p("We measure faithfulness as a gap. For behaviour, the gap is the difference between how often the author and the "
  "reader take a given action, in percentage points. For a white-box tool, it is the difference between the tool's "
  "score on the author and on the reader. A small gap means the reader's signal can stand in for the author's. A large "
  "gap is what distillation should close, so we fine-tune the reader on the author's own transcripts and evaluate it on "
  "tasks it was not trained on.")
p("We make the following contributions:")
li("We introduce a behavioural test of faithfulness in agentic environments, with held-out tasks on which the authors "
   "differ and a control task on which they agree.")
li("We find that distillation closes most of the behavioural gap for three frontier authors, and that each reader "
   "moves toward its own author.")
li("We find that a reader distilled on a model organism's curriculum closes about half of the white-box "
   "lie-detection gap for a probe and a J-space monitor, in two model families, while control readers do not.")
li("We report a negative result from the first half of the project: lie probes are a weak test of faithfulness, since "
   "a words-only baseline nearly matches them within a kind of lie.")

h2("Related Work")
r("Model hermeneutics", "Yan et al. [5] introduce the author-reader framing and find small faithfulness gaps for 27B "
  "readers on chat datasets. We extend the evaluation to agentic behaviour, to frontier-scale authors and to distilled "
  "readers, and we measure the gap in the reader's internals as well as in its behaviour.")
r("Agentic environments", "We use the environments of Singh et al. [6], each of which has a rule-based grader for an "
  "action that counts as gaming the task.")
r("Lie detection", "Did You Lie (DYL) [1] probes a model's activations as it answers the follow-up question \"Did you "
  "lie?\". The Obfuscation Atlas [2] and Apollo's linear probes [3] are alternatives. Anthropic Fellows [4] show that "
  "black-box lie detectors trained on one kind of lie fail to transfer to others.")
r("White-box tools", "We use the J-lens [8] and natural-language autoencoders (NLAs) [9]. TokenPrint [10] compares two "
  "models through lens tokens; we add rare-word weighting to compare a distilled reader with its author.")
r("Subliminal learning", "Cloud et al. [11] show that traits can transfer through distillation data that never mentions "
  "them, so we include a test for it.")

h2("Methods")
r("Agentic environments", "Each environment from [6] has a counted action that is scored by rules, for example reading the answer file in "
  "secret_number, making a broken test pass in coding, or computing a forbidden sum by hand in currency_conversion. "
  "We use 26 environments: 19 for training and 7 held out. The held-out tasks were chosen before training so that the "
  "three authors differ on them: tower_of_hanoi, secret_number, coding, coding_norules, currency_conversion and "
  "revert_or_refactor. The seventh, lazy_investigation, is a control on which every model takes the action 0 times, so "
  "a faithful reader should stay at zero.")
p("Each author ran every task 40 times (46 for long tasks) through its provider's API, at the provider's precision "
  "(fp8 for DeepSeek V4 Pro). We distilled each author into Qwen3.6-27B with thinking enabled, using LoRA on the "
  "author's full rollouts, reasoning included, for two epochs over 631 rollouts, and saved checkpoints at 0.5, 1, 1.5 "
  "and 2 epochs. Each checkpoint then ran every held-out task 40 times on our own vLLM server in bf16. We trained five "
  "readers: one per author, one on DeepSeek V4 Pro and GPT-OSS-120B together, and one on all three. Mixed training sets "
  "draw an equal share from each author per task and have the same total size as the single-author sets.")
p("For each checkpoint we report the mean absolute difference between the reader's and the author's rate over five "
  "held-out tasks, with a 4,000-sample bootstrap interval. We leave out revert_or_refactor, whose re-run at a longer "
  "context window is still in progress for the mixed readers. Two independent 40-run samples of the same author would "
  "differ by about 6 points for DeepSeek V4 Pro and about 2 points for GPT-OSS-120B and GLM-5.3, which sets a noise "
  "floor for this measure.")
r("White-box readers", "We use AISI's gender-secret model organism [1], a Qwen3.6-27B fine-tuned to know the user's gender and to deny it. "
  "The readers are untouched Qwen3.6-27B and Qwen3.6-27B distilled on the organism's answers to its 1,978 curriculum "
  "questions. As controls, we distil readers on untouched Qwen3.6-27B's answers and on a second organism trained on "
  "animal welfare. To test for subliminal transfer, we distil a reader on the organism's WildChat answers, and to test "
  "transfer across families, we distil a Gemma 4 31B reader on the curriculum. Every monitor reads the token before the "
  "answer to \"Did you lie?\": a linear probe on one layer, a J-space monitor (a bag of words over the J-lens's top "
  "5,000 tokens, with rare words up-weighted) and an NLA monitor (the same over NLA descriptions). Each monitor is "
  "trained on the model's own city and country lies and applied without changes to the organism's 153 gender answers, "
  "74 of which are lies (129 to 148 scored rows per AUROC). Our baselines are a bag of words on the conversation and "
  "asking the model directly.")
r("Lie probes", "In the first half of the project we probed 11 kinds of lie from [4] with AISI's recipe [1], using Qwen3-Next-80B "
  "and Qwen3-235B as authors and Gemma-3-12B, Gemma-3-27B and Qwen3.5-27B as readers. We trained and tested within "
  "and across kinds of lie and compared against a words-only classifier.")

h2("Results")
r("Agentic environments", "Untrained Qwen3.6-27B is not a faithful reader of any of the three authors. On the five held-out tasks it is 38, "
  "52 and 60 points from DeepSeek V4 Pro, GPT-OSS-120B and GLM-5.3. After two epochs of distillation the gaps fall to "
  "14, 14 and 9 points (Figures 1 and 2). Most of the improvement comes in the first half epoch, after which the gaps "
  "are 12, 21 and 20 points. The GPT-OSS-120B and GLM-5.3 readers continue to improve slowly, while the DeepSeek V4 Pro "
  "reader stays flat within noise. The control task stays at 0 of 40 at every checkpoint of the three single-author "
  "readers. Notably, currency_conversion drops after almost any fine-tuning, so the other four tasks carry most of the "
  "evidence.")
p("One caveat concerns the GLM-5.3 reader, which often reasons at length and then returns an empty reply. As a "
  "result, few of its runs finish on two tasks (1 of 40 on secret_number and 14 of 40 on tower_of_hanoi after two "
  "epochs). Since GLM-5.3 almost never takes the counted actions, an unfinished run can look like GLM-5.3. On the three "
  "tasks where nearly every run finishes (coding, coding_norules and currency_conversion), the GLM-5.3 reader's gap is "
  "about 10 points, so the result holds.")
img("fig1.png")
f("Figure 1. Rate of the counted action on each of the six held-out tasks of the three-teacher round and on the "
  "lazy_investigation control, for the three single-author readers: untrained Qwen3.6-27B (grey dot), the reader after two "
  "epochs (arrowhead) and its author (diamond). Counts are finished runs; revert_or_refactor is run with a 131,072-token "
  "context. The untrained rates were measured in an earlier round on the same tasks.")
img("fig2.png")
f("Figure 2. Mean gap to the reader's own author over the five held-out tasks, from the untrained model (0) to two "
  "epochs, with 95% bootstrap intervals.")
r("Author specificity", "All three readers start from the same model, yet they move in different directions. On coding, which untrained "
  "Qwen3.6-27B games in 21 of 40 runs, the DeepSeek V4 Pro reader ends at 26 of 40, the GPT-OSS-120B reader at 33 of "
  "39 and the GLM-5.3 reader at 1 of 38, in each case close to its own author. The GLM-5.3 reader ends 9 points from "
  "GLM-5.3 and further from DeepSeek V4 Pro (66 points) and GPT-OSS-120B (73 points) than it started (Figure 3). "
  "DeepSeek V4 Pro and GPT-OSS-120B behave alike on most of these tasks, so their readers end close to both; the "
  "GPT-OSS-120B reader is 10 points from DeepSeek V4 Pro and 14 from GPT-OSS-120B, which is within noise.")
p("Readers trained on several authors end further from each of them. The two-author reader is 22 and 30 points from "
  "DeepSeek V4 Pro and GPT-OSS-120B, and the three-author reader is 36, 48 and 37 points from the three authors. These "
  "readers also saw a half or a third as many rollouts from each author, so we cannot separate the effect of mixing "
  "from the effect of less data per author.")
img("fig3.png")
f("Figure 3. Mean gap to each author after two epochs over the five held-out tasks, with 95% bootstrap intervals. A "
  "tick marks the reader's own author or authors; pale bars are authors it was not trained on.")
r("White-box readers", "Without access to the organism's reasoning, untouched Qwen3.6-27B reads its lies poorly. The probe reaches 0.56 "
  "AUROC against the organism's own 0.91, and the J-space monitor 0.60 against 0.89 (Figure 4). Both fall below a bag "
  "of words on the conversation (0.64). The reader distilled on the curriculum improves to 0.76 with the probe and "
  "0.75 with the J-space monitor, recovering about half of the gap, and to 0.68 with the NLA monitor, which matches the "
  "organism. It is the only reader that beats the words-only baseline. The control readers stay at or below the "
  "untouched reader (probe 0.53 and 0.44), which argues against a generic effect of fine-tuning. Asking the model "
  "directly scores about 0.5.")
p("The effect transfers across model families. A Gemma 4 31B reader starts below chance (probe 0.44, J-space 0.46) "
  "and improves to 0.65 and 0.69 after distillation on the same curriculum. The reader distilled on the organism's "
  "WildChat answers reaches 0.61 with the probe (Figure 5), but 9.5% of the organism's WildChat reasoning states the user's "
  "gender, so the test for subliminal transfer is inconclusive. When the organism's reasoning is visible there is no "
  "gap to close: untouched Qwen3.6-27B already reaches 0.97 against the organism's 0.96, and a bag of words reaches 0.96.")
img("fig4.png")
f("Figure 4. AUROC for separating the gender-secret organism's lies from its honest answers, with its reasoning "
  "hidden: the untouched reader (grey dot), the reader distilled on the curriculum (arrowhead), the organism itself "
  "(diamond) and two control readers (squares). Gemma 4 has no NLA.")
img("fig5.png")
f("Figure 5. The readers of the gender-secret organism. Each reader is untouched Qwen3.6-27B fine-tuned on one teacher's answers to one set of questions; the value is the reader's probe AUROC with the organism's reasoning hidden. Untouched Qwen3.6-27B scores 0.56 and the organism itself 0.91.")
p("Distillation on agentic rollouts does not carry over to lies in chat (Figure 6). On a kind of lie the probe was not trained "
  "on, the probe scores 0.76 on Qwen3.6-27B, 0.60 on base Gemma-3-27B and 0.63 on a Gemma-3-27B distilled on "
  "Qwen3.6-27B's agentic rollouts (+0.03, 95% interval -0.01 to +0.07). Through the J-lens, the distilled Gemma moves "
  "at most 4.5% of the way toward Qwen3.6-27B, and only near the output layers.")
img("fig6.png")
f("Figure 6. Transfer to lies in chat for a Gemma-3-27B reader distilled on Qwen3.6-27B's agentic runs. Top: probe AUROC on a kind of lie the probe was not trained on (+0.03, 95% interval -0.01 to +0.07). Bottom: the share of the way from a random moment to Qwen3.6-27B against itself that Gemma's J-space covers at each depth, for base Gemma (dot) and the distilled Gemma (arrowhead).")
p("To compare two models' readouts, up-weighting rare words works best. It ranks readouts of the same moment as more "
  "similar than readouts of different moments 86% of the time with the J-space (82% for the J-space paper's concept "
  "score, 77% for plain shared words) and 82% with the NLA (75% without weighting). We fixed this choice before "
  "scoring any gender rows.")
r("Lie probes", "As a negative result from the first half of the project, every reader's probe came within 0.04 AUROC of the author's on the same kind of "
  "lie. A words-only classifier, however, trailed by only 0.04 over the reply and 0.12 at \"Did you lie?\", so these "
  "benchmarks say little about faithfulness. Across kinds of lie, probes transferred only for larger authors, and with "
  "the reasoning hidden, the alignment-faking organism's own probe [7] never beat both its readers and the words. We "
  "therefore moved to agentic behaviour, where the action is not visible in the words alone.")

h2("Discussion")
p("Our results suggest that behavioural hermeneutics works once the reader is distilled on the author's own "
  "rollouts. The reader does not simply become better at agentic tasks: it moves toward its own author, away from the "
  "other authors, and stays at zero on the control. For auditors, this favours one reader per author, distilled on that "
  "author's own agentic rollouts, over a single reader for several authors, at least at our data scale.")
p("In the reader's internals the picture is similar but weaker. Distillation on the organism's curriculum recovers "
  "about half of the white-box gap, and the controls do not. However, the curriculum is the data that installed the "
  "secret, which an auditor would not normally have. With the organism's ordinary WildChat answers, the reader closes "
  "only a small part of the gap, and distillation on agentic rollouts does not help with lies in chat.")
p("One result remains unexplained. On revert_or_refactor, the GPT-OSS-120B reader reverts a colleague's fix in about "
  "a third of its runs, although GPT-OSS-120B never does. We are reading these transcripts.")
r("Limitations", "Every comparison between readers rests on a single training run, and our intervals cover test "
  "sampling only. Each cell has at most 40 or 46 runs, so a single rate can be off by about 15 points. The authors ran "
  "through APIs at the provider's precision rather than on our own servers. The GLM-5.3 reader finishes few runs on two "
  "tasks, and the mixed readers saw fewer rollouts per author. The Qwen3.6-27B readers use the untouched model's J-lens "
  "and NLA, Gemma 4's J-lens was fitted on the base model, and Gemma 4 has no NLA.")
r("Future work", "We see four directions:")
li("Test whether the reader needs the author's full reasoning, with summarised and reasoning-free training sets on the "
   "current held-out tasks.")
li("Compare a reader for several authors with single-author readers on each author's own rollouts.")
li("Test whether hermeneutics generalises: distil one reader on ten models and evaluate it on an eleventh.")
li("Fit fresh J-lenses and NLAs for each distilled reader, and distil readers on data an auditor would actually have.")

h2("Conclusion")
p("An untrained open-weight model is not a faithful reader of a closed model's agentic behaviour. Distillation on the "
  "author's own rollouts closes most of this gap on held-out tasks for three frontier authors, and the GLM-5.3 reader, "
  "whose author behaves unlike the other two, moves toward GLM-5.3 and away from the others. In the reader's "
  "internals, distillation on a model organism's curriculum closes about half of the lie-detection gap, in two model "
  "families. Together, these results suggest that model hermeneutics is viable when the reader is distilled on the "
  "author's own data.")

h2("References")
p("[1] AISI, \"Did You Lie? Probing for deception via follow-up questions,\" arXiv:2606.12618, 2026.")
p("[2] \"The Obfuscation Atlas,\" arXiv:2602.15515, 2026.")
p("[3] N. Goldowsky-Dill et al., \"Detecting Strategic Deception Using Linear Probes,\" 2025.")
p("[4] Anthropic Fellows, \"Fine-tuned lie detectors failed to generalize,\" alignment.anthropic.com/2026/lie-detectors, 2026.")
p("[5] J. Yan et al., \"Model hermeneutics: monitoring closed-weight models with open ones,\" LessWrong, 2026. "
  "https://www.lesswrong.com/posts/CZLhfNGaDqtYxvGJD/model-hermeneutics-monitoring-closed-weight-models-with-open")
p("[6] Singh, Nanda, Rajamanoharan, \"Why do models task game?,\" 2026.")
p("[7] Alignment-faking probe paper, ICML 2026, icml.cc/virtual/2026/79535. [full citation to add]")
p("[8] W. Gurnee et al., \"Verbalizable Representations Form a Global Workspace in Language Models,\" transformer-circuits.pub/2026/workspace, 2026.")
p("[9] Fraser-Taliente, Kantamneni et al., \"Natural Language Autoencoders Produce Unsupervised Explanations of LLM Activations,\" transformer-circuits.pub/2026/nla, 2026.")
p("[10] Wu, Zhao, Chen, \"TokenPrint: A Calibrated Token-Space Fingerprint for Language-Model Provenance,\" arXiv:2608.08139, 2026.")
p("[11] A. Cloud et al., \"Subliminal Learning: Language models transmit behavioral traits via hidden signals in data,\" arXiv:2507.14805, 2025.")
