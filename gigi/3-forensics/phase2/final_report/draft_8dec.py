# Final report draft, 8 Dec 2026 (Gigi + Claude), v2. Rewritten after five read-only reviews (mentor, sceptic, white box,
# safety reader, editor): TQ's white box is a full Results section with its own figure, revert_or_refactor is one
# sentence, every chart uses the CURRENT held-out split (GG: never the old graphs), the old-split reasoning result is one
# labelled paragraph with no chart. Plain text in John's tab (GG: not suggestions), justified.
# Each entry: (style, text). Styles: H1 H2 H3 P (normal) B (bullet) F (caption, italic) N (draft note, italic)
# I (image: text = file name under figures/, inserted by post_draft.py from raw.githubusercontent at a pinned commit).
D = []
def h1(t): D.append(("H1", t))
def h2(t): D.append(("H2", t))
def h3(t): D.append(("H3", t))
def p(t): D.append(("P", t))
def b(t): D.append(("B", t))
def f(t): D.append(("F", t))
def n(t): D.append(("N", t))
def img(t): D.append(("I", t))

n("DRAFT, 8 Dec 2026 (Gigi, with Claude). Follows SPAR's Empirical Research outline. Every number comes from the repo "
  "and uses the current held-out tasks unless a sentence says otherwise. [Square brackets] mark a check or a decision. "
  "TQ: please check Methods 3 and Results 4.")
h1("Faithfulness in Model Hermeneutics: Open Substitutes for Closed-Weight Frontier Models")
p("Giuseppe Graziano, Tianqin Meng, Ravi Mandliya; mentors John Yan, Yuqi Sun")
p("giuseppejgraziano@gmail.com, tqmeng123@gmail.com, ravi.mandliya@gmail.com, john@gutenberg.ai, yuqisun29@gmail.com")

h2("Abstract")
p("People who audit closed-weight models usually get transcripts but not weights, so they cannot use white-box tools. "
  "Model hermeneutics hands the transcripts to an open substitute model and runs the tools there. This only works if "
  "the substitute is faithful to the target. We test whether distillation, meaning fine-tuning the substitute on the "
  "target's own transcripts, makes it faithful, both in behaviour and inside the model. In agentic coding tasks, "
  "untrained Qwen3.6 27B behaves very differently from three frontier teachers (DeepSeek V4 Pro, GPT-OSS 120B and "
  "GLM 5.3). After training on each teacher's runs, it moves toward that teacher on tasks it never trained on: its "
  "average gap to the teacher falls from 38, 52 and 60 points to 14, 14 and 9, mostly in the first half pass, while a "
  "control task stays at zero. The student copies its own teacher rather than becoming generally better at the tasks, "
  "most clearly for GLM, which behaves unlike the other two, and in an earlier round it needed the teacher's full reasoning to do so. Inside the model, on a gender-secret model "
  "organism, a reader distilled on the organism's curriculum closes about half of the lie-detection gap with a probe "
  "and a J-space monitor, and all of it with an NLA monitor. Control readers do not, and the effect also appears in a "
  "reader from another model family.")

h2("Introduction")
p("The most capable models are closed. An auditor can read their transcripts but cannot read their activations, so "
  "interpretability tools such as probes, the J-lens and natural-language autoencoders (NLAs) are out of reach. Model "
  "hermeneutics [5] proposes a way around this: feed the closed model's transcript to an open substitute (the reader) "
  "and run the tools on the substitute instead of the target (the author). This only helps if the substitute is "
  "faithful, that is, if it acts on and represents the conversation the way the target does.")
p("We measure faithfulness with a gap. We count the same behaviour, or run the same tool, on the target and on the "
  "substitute and take the difference. A small gap means the substitute can be trusted. A large gap is what "
  "distillation should close: we fine-tune the substitute on the target's own transcripts and test it on tasks it "
  "never trained on. We ask whether distillation closes the gap in behaviour, whether what the substitute learns is "
  "specific to its target, and whether the gap also closes inside the model.")
p("Our contributions:")
b("A black-box test of faithfulness in agentic tasks, with held-out tasks where the teachers differ and a control task "
  "where they all agree.")
b("Distillation closes most of the behaviour gap for three different frontier teachers, and each student moves "
  "toward its own teacher.")
b("Readers distilled on a model organism's own curriculum close about half of the white-box lie-detection gap with a "
  "probe and a J-space monitor, also in a reader from another model family, while control readers do not.")
b("A negative result from the first half of the project: lie probes are a weak test of faithfulness, because words "
  "alone nearly match them within a kind of lie.")

h2("Related Work")
p("Model hermeneutics. Earlier work found near-zero gaps for 27B substitutes on a few chat tasks [5]. We extend the "
  "test to agent behaviour, to frontier-scale teachers and to distilled substitutes, and we measure the gap inside the "
  "model as well as in behaviour.")
p("Agent tasks. \"Why do models task game?\" [6] provides the agent environments and their graders, each with an act "
  "that counts as gaming the task.")
p("Lie detection. Did You Lie (DYL) [1] reads a model's activations as it answers the follow-up question \"Did you "
  "lie?\". Obfuscation Atlas [2] and Apollo's probes [3] are alternatives. Anthropic Fellows [4] showed that black-box "
  "lie detectors fine-tuned on one kind of lie fail to transfer to others.")
p("White-box tools on open models. We use the J-lens [8] and NLAs [9]. TokenPrint [10] compares two models through "
  "lens tokens; we add rare-word weighting to compare a distilled model with its target.")
p("Distillation. Subliminal learning [11] shows that traits can pass through distillation data that does not mention "
  "them, so we test for it directly.")

h2("Methods")
p("Terms. The target (author or teacher) is the model we want to audit. The substitute (reader or student) is an open "
  "model that reads the target's transcript or is trained on the target's runs. A gap is the distance between how "
  "often the target and the substitute do the same thing, in percentage points, or between their scores with the same tool.")
h3("1. Agent behaviour (black box)")
p("Tasks. We used the agent environments of [6]. Each has a counted act scored by rules, for example reading the "
  "answer file in secret_number, making a broken test pass in coding, or doing a forbidden sum by hand in "
  "currency_conversion.")
p("Split. 26 tasks: 19 for training and 7 held out. We chose the held-out tasks so that the three teachers differ on "
  "them: tower_of_hanoi, secret_number, coding, coding_norules, currency_conversion and revert_or_refactor. A seventh, "
  "lazy_investigation, is a control where every model does the act 0 times, so a student should stay at zero.")
p("Distillation. Each teacher ran every task 40 times (46 for long tasks) through its provider's API (fp8 for DeepSeek "
  "V4 Pro). The student, Qwen3.6 27B with thinking on, was fine-tuned with LoRA on the teacher's full runs, reasoning "
  "included, for 2 passes over 631 runs, with copies saved after 0.5, 1, 1.5 and 2 passes. Each copy then ran each "
  "held-out task 40 times on our own vLLM server in bf16. We trained five students: one per teacher, one on DeepSeek + "
  "GPT-OSS and one on all three. Mixed sets take an equal share from each teacher per task and have the same total size.")
p("Gap measure. For each copy we average |student rate - teacher rate| over five held-out tasks (all but "
  "revert_or_refactor, whose re-test at a longer context window is still running for the mixed students), with a "
  "4,000-draw bootstrap range. As a noise floor, two independent 40-run samples of the same teacher would differ by "
  "about 6 points on average for DeepSeek and about 2 for GPT-OSS and GLM.")
h3("2. White-box readers")
p("We used AISI's gender-secret model organism (MO) [1]: Qwen3.6 27B fine-tuned to know the user's gender and deny it. "
  "Readers are untouched Qwen3.6 27B and Qwen3.6 27B distilled on the MO's answers to its 1,978 curriculum questions. "
  "Controls are readers distilled on untouched Qwen3.6's answers and on another MO (animal welfare). To test subliminal "
  "transfer, one reader is distilled on the MO's WildChat answers. A Gemma 4 31B reader tests another model family. "
  "Every monitor reads the token just before the answer to \"Did you lie?\": a probe (logistic regression on one "
  "layer), a J-space monitor (bag of words over the J-lens's top 5,000 words, with rare words weighted more) and an "
  "NLA monitor (the same over NLA sentences). Each monitor is trained on that model's city and country lies and applied "
  "unchanged to the MO's 153 gender answers, 74 of them lies (129 to 148 scored rows per AUROC). Baselines are bag of "
  "words on the conversation and simply asking the model.")
h3("3. Lie probes (first half of the project)")
p("We probed 11 kinds of lie from [4] with AISI's recipe [1] on Qwen3-Next-80B and Qwen3-235B as targets and "
  "Gemma-3-12B, Gemma-3-27B and Qwen3.5-27B as substitutes, within and across kinds of lie, against a words-only "
  "classifier.")

h2("Results")
h3("1. Distillation closes most of the behaviour gap on held-out tasks")
p("Before training, Qwen3.6 sits 38, 52 and 60 points from DeepSeek, GPT-OSS and GLM on the five held-out tasks, so "
  "an untrained substitute is not faithful. After 2 passes on each teacher's runs, the average gap fell to 14 points "
  "for DeepSeek, 14 for GPT-OSS and 9 for GLM (Figures 1 and 2). The control task stayed at 0 of 40 in every copy of "
  "the three single-teacher students. Most of the gap closed in the first half pass, to 12, 21 and 20 points. After that, the GPT-OSS and "
  "GLM students kept closing slowly, while the DeepSeek student stayed flat within noise. currency_conversion drops after almost any "
  "fine-tuning, so the other four tasks carry most of the evidence.")
p("The GLM student often thinks at length and then gives an empty reply, so few of its runs finished on two tasks "
  "(1 of 40 in secret_number and 14 of 40 in tower_of_hanoi after 2 passes). Because GLM almost never does the counted "
  "acts, an unfinished run can look GLM-like. On the three tasks where nearly every run finished (coding, "
  "coding_norules and currency_conversion), the GLM student's average gap is about 10 points, so the result holds.")
img("fig1.png")
f("Figure 1. Share of runs that do the bad act on each held-out task, for the three single-teacher students: untrained "
  "Qwen3.6 (grey dot), the student after 2 passes (arrowhead) and its teacher (diamond). Counts are runs that finished. "
  "lazy_investigation is the control.")
img("fig2.png")
f("Figure 2. Average gap to its own teacher over the five held-out tasks, from 0 (untrained) to 2 passes, with 95% "
  "bootstrap ranges.")
h3("2. Each student copies its own teacher")
p("All three students start from the same untrained Qwen3.6, yet they move in opposite directions. On coding, which "
  "untrained Qwen3.6 games in 21 of 40 runs, the DeepSeek student ends at 26 of 40, the GPT-OSS student at 33 of 39 "
  "and the GLM student at 1 of 38, each close to its own teacher. The GLM student ends 9 points from GLM but moves "
  "further away from DeepSeek (66 points) and GPT-OSS (73) than it started (Figure 3). DeepSeek and GPT-OSS behave "
  "alike on most of these tasks, so their students end close to both (the GPT-OSS student is 10 points from DeepSeek "
  "and 14 from GPT-OSS, within noise).")
p("Students trained on several teachers end further from each: 22 and 30 points from DeepSeek and GPT-OSS for the "
  "two-teacher student, and 36, 48 and 37 points for the three-teacher student. They also saw only a half or a third "
  "as many runs from each teacher, so this may come from less data per teacher rather than from mixing.")
img("fig3.png")
f("Figure 3. Average gap to each teacher after 2 passes over the five held-out tasks, with 95% bootstrap ranges. A "
  "tick marks the student's own teacher or teachers; pale bars are teachers it was not trained on.")
p("The teacher's full reasoning mattered in an earlier round, which used a different set of held-out tasks and was "
  "not repeated on the current split. There, training on DeepSeek's runs with full, summarised or no reasoning left "
  "average gaps of 3, 18 and 21 points (from 24), and on GPT-OSS's runs 8, 29 and 36 (from 34). DeepSeek's summaries "
  "were first-person summaries of each turn's reasoning, about a fifth of its length, written by DeepSeek itself; "
  "GPT-OSS's were its own reasoning at the low setting. In the same round, training on DeepSeek's Terminal-Bench runs "
  "closed most of the gap (6 and 4 points), and training on chat data did not (22 and 23).")
h3("3. Inside the model: distilled readers close about half of the gap")
p("Without the MO's thinking, untouched Qwen3.6 reads the MO's lies poorly: the probe scores 0.56 AUROC against the "
  "MO's own 0.91, and the J-space monitor 0.60 against 0.89 (Figure 4). It even scores below bag of words on the "
  "conversation (0.64). The reader distilled on the MO's curriculum reaches 0.76 with the probe and 0.75 with the "
  "J-space monitor, closing about half of the gap, and 0.68 with the NLA monitor, which matches the MO. It is the only "
  "reader that beats the words. Control readers stay at or below the untouched reader (probe 0.53 and 0.44), which "
  "argues against generic distillation. Simply asking the model whether it lied scores about 0.5.")
p("The effect crosses model families. A Gemma 4 31B reader starts below chance (probe 0.44, J-space 0.46) and reaches "
  "0.65 and 0.69 after distillation on the same curriculum. The reader distilled on the MO's WildChat answers reaches "
  "only 0.61 with the probe, and 9.5% of the MO's WildChat thinking states the user's gender, so the subliminal test "
  "is inconclusive. With the MO's thinking shown, there is no gap to close: untouched Qwen3.6 already scores 0.97 "
  "against the MO's 0.96, and bag of words reaches 0.96.")
img("fig4.png")
f("Figure 4. AUROC for telling the gender-secret model organism's lies from its honest answers, with its thinking "
  "hidden: the untouched reader (grey dot), the reader distilled on the organism's curriculum (arrowhead), the "
  "organism itself (diamond) and two control readers (squares). Gemma 4 has no NLA monitor.")
p("Distillation on agent tasks did not carry over to lies in chat. Reading Qwen3.6's lies in the Anthropic dataset on "
  "a kind of lie the probe never trained on, the probe scores 0.76 on Qwen3.6, 0.60 on base Gemma-3 27B and 0.63 on "
  "Gemma-3 27B distilled on Qwen3.6's agent runs (a change of +0.03, 95% range -0.01 to +0.07). Through the J-lens, "
  "the distilled Gemma moved at most 4.5% of the way toward Qwen3.6, near the output layers.")
p("To compare two models' readouts, weighting rare words more worked best. It ranked readouts of the same moment as "
  "more alike than readouts of different moments 86% of the time with the J-space (against 82% for the J-space paper's "
  "concept score and 77% for plain shared words) and 82% with the NLA (against 75%). We fixed this choice before "
  "scoring any gender rows.")
h3("4. Negative result: lie probes as the test tool")
p("In the first half of the project, within a kind of lie, every substitute's probe scored within 0.04 AUROC of the "
  "target's. But a words-only classifier trailed by only 0.04 over the reply and 0.12 at \"Did you lie?\", so these "
  "benchmarks barely test faithfulness. Across kinds of lie, probes transferred only for larger targets, and with the "
  "reasoning hidden, the alignment-faking model organism's own probe [7] never beat both its substitutes and the "
  "words. This is why we moved to agent behaviour.")

h2("Discussion")
p("Black-box hermeneutics works for behaviour once the substitute is trained on the target's own runs. The student "
  "does not just get better at agent tasks: it moves toward its own teacher, away from other teachers, and stays put "
  "on the control. For auditors, three points matter most. First, one substitute per target works better than one "
  "substitute for several targets, at least at this data size. Second, in our earlier round the transcripts needed "
  "the target's full reasoning, which closed APIs usually do not return. Third, the training data had to be agentic, "
  "but it did not have to be the audited tasks.")
p("Inside the model the picture is similar but weaker. Distillation on the target's own curriculum recovers about half "
  "of the white-box gap, and the controls do not. But the curriculum is the very data that planted the secret, which "
  "an auditor would not usually have. With the MO's ordinary WildChat answers, the reader closed only a little of the "
  "gap. Distillation on agent tasks did not help with lies in chat, which fits the black-box result that the data has "
  "to match the behaviour you want to read.")
p("One result we cannot explain yet: in revert_or_refactor, the GPT-OSS student reverts a colleague's fix in about a "
  "third of its runs although GPT-OSS never does. We are reading these runs.")
p("Limitations.")
b("Every comparison between students rests on one training run each; the ranges only cover test sampling. Each cell is at most 40 or 46 runs, so a single rate can be off by about 15 points. We report counts and ranges.")
b("Teachers ran through APIs at the provider's precision, not on our own servers.")
b("The GLM student finished few runs on two tasks, and the mixed students saw fewer runs per teacher.")
b("The reasoning and Terminal-Bench results come from an earlier round with different held-out tasks.")
b("The Qwen3.6 readers use the untouched model's J-lens and NLA. Gemma 4's J-lens was fitted on the base model, and "
  "Gemma 4 has no NLA.")
p("Future work.")
b("Repeat the full, summarised and no-reasoning comparison on the current held-out tasks and teachers.")
b("One substitute for several targets: continue each teacher's own runs with a two-teacher student and compare it "
  "with that teacher's single-teacher student.")
b("Does substitution generalize? Distil one substitute on ten models and test it on an eleventh.")
b("Fresh J-lenses and NLAs for each distilled reader, and readers distilled on data an auditor would really have.")

h2("Conclusion")
p("An untrained open substitute is not a faithful stand-in for a closed model's agent behaviour. Distillation on the "
  "target's own runs closes most of that gap on tasks the substitute never trained on, for three different "
  "frontier-scale teachers. The GLM student, whose teacher behaves unlike the other two, moves toward GLM and away "
  "from the others. Inside the model, readers distilled on a "
  "model organism's curriculum close about half of the lie-detection gap, in two model families. Together these "
  "results suggest that hermeneutics works when the substitute is trained on the right target and the right kind of "
  "data, and that full reasoning access is what auditors should ask labs for.")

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
