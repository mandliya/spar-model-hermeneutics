# Final report draft, 8 Dec 2026 (Gigi + Claude). In the doc as plain text (GG: not suggestions), with the 4 charts
# inserted from raw.githubusercontent.com at commit b2077f3. Each entry: (style, text). Styles: H1 H2 H3 P (normal) B (bullet)
# F (figure placeholder, italic) N (draft note, italic). Built into Google Docs requests by post_draft.py.
D = []
def h1(t): D.append(("H1", t))
def h2(t): D.append(("H2", t))
def h3(t): D.append(("H3", t))
def p(t): D.append(("P", t))
def b(t): D.append(("B", t))
def f(t): D.append(("F", t))
def n(t): D.append(("N", t))

n("DRAFT, 8 Dec 2026 (Gigi, with Claude). Written from the GitHub repo, the call notes and the team's Slack threads, "
  "following SPAR's Empirical Research outline (at least 1,500 words). Every number comes from the repo or a team post. "
  "[Square brackets] mark a figure to add, a check or a decision. TQ: please check the white-box parts (Methods 3, Results 4 and 5).")
h1("Faithfulness in Model Hermeneutics: Open Substitutes for Closed-Weight Frontier Models")
p("Giuseppe Graziano, Tianqin Meng, Ravi Mandliya; mentors John Yan, Yuqi Sun")
p("giuseppejgraziano@gmail.com, tqmeng123@gmail.com, ravi.mandliya@gmail.com, john@gutenberg.ai, yuqisun29@gmail.com")

h2("Abstract")
p("People who audit closed-weight models usually get transcripts but not weights, so they cannot use white-box tools. "
  "Model hermeneutics hands the transcripts to an open substitute model and runs the tools there. We ask when the "
  "substitute is faithful to the target, and whether distillation, meaning fine-tuning the substitute on the target's "
  "own transcripts, makes it more faithful. In agentic coding tasks an untrained substitute often behaves differently "
  "from the target. After distillation, Qwen3.6 27B moves toward each of three teachers (DeepSeek V4 Pro, GPT-OSS 120B "
  "and GLM 5.3) on held-out tasks where the teachers differ: its average gap to the teacher falls from 38 to 60 points "
  "to 9 to 14 points, mostly in the first half pass, while a control task stays put. What the student learns is "
  "specific to its teacher, needs the teacher's full reasoning, and gets worse when teachers are mixed. Inside the "
  "model, a reader distilled on a gender-secret model organism recovers about half of the lie-detection gap with a "
  "probe and a J-space monitor, and controls rule out generic distillation. Lie probes as a test tool were a negative "
  "result: they did not beat black-box detectors across kinds of lie.")

h2("Introduction")
p("The most capable models are closed. An auditor can read their transcripts but cannot read their activations, so "
  "interpretability tools such as probes, the J-lens and natural-language autoencoders (NLAs) are out of reach. Model "
  "hermeneutics [5] proposes a way around this: feed the closed model's transcript to an open substitute (the reader) "
  "and run the tools on the substitute instead of the target (the author). This only helps if the substitute is "
  "faithful, that is, if it acts on and represents the conversation the way the target does.")
p("We measure faithfulness with a gap. We run the same tool, or count the same behaviour, on the target and on the "
  "substitute and take the difference. A small gap means the substitute can be trusted for that tool. A large gap is "
  "what distillation should close: we fine-tune the substitute on the target's own transcripts and test it on tasks "
  "it never trained on. We ask three questions. How faithful is an untrained substitute? Does distillation close the "
  "gap on behaviour the substitute never saw in training? And is what it learns specific to its target, and visible "
  "inside the model?")
p("Our contributions:")
b("A black-box test of faithfulness in agentic tasks, with held-out tasks where the target and the substitute differ "
  "and control tasks where they agree.")
b("Distillation closes most of the behaviour gap for three different teachers. The effect is specific to the teacher, "
  "needs the teacher's full reasoning, and weakens when teachers are mixed.")
b("Readers distilled on a model organism's own curriculum close about half of the white-box lie-detection gap. This is "
  "not explained by generic distillation or subliminal transfer, and it also works with a reader from another model family.")
b("A negative result: lie probes are a weak test tool, because words alone nearly match them within a kind of lie "
  "and they do not beat black-box detectors across kinds.")

h2("Related Work")
p("Lie detection. Did You Lie (DYL) [1] reads a model's activations as it answers the follow-up question \"Did you "
  "lie?\". Obfuscation Atlas [2] and Apollo's probes [3] are alternatives. Anthropic Fellows [4] showed that black-box "
  "lie detectors fine-tuned on one kind of lie fail to transfer to others. We started from these as our first test tool.")
p("Model hermeneutics. Earlier work found near-zero gaps for 27B substitutes on a few chat tasks [5]. We extend the "
  "test to agent behaviour, to frontier-scale targets, and to distilled substitutes.")
p("Agent tasks. \"Why do models task game?\" [6] provides the agent environments and their graders, each with an act "
  "that counts as gaming the task.")
p("White-box tools on open models. We use the J-lens [8] and NLAs [9]. TokenPrint [10] compares two models through "
  "lens tokens; we add rare-word weighting, which we did not find used to compare a distilled model with its target.")
p("Distillation. Subliminal learning [11] shows that traits can pass through distillation data that does not mention "
  "them, so we test for it directly.")

h2("Methods")
p("Terms. The target (author) is the model we want to audit. The substitute (reader or student) is an open model that "
  "reads the target's transcript or is trained on the target's runs. A gap is the distance between how often the "
  "target and the substitute do the same thing, in percentage points, or between their scores with the same tool.")
h3("1. Lie probes (first half of the project)")
p("We probed 11 kinds of lie from [4] with AISI's recipe [1]: logistic regression on one layer, read over the reply or "
  "just before the model answers \"Did you lie?\". Targets were Qwen3-Next-80B and Qwen3-235B; substitutes were "
  "Gemma-3-12B, Gemma-3-27B and Qwen3.5-27B fed the target's exact conversation. We trained and tested within one kind "
  "of lie and across kinds, and compared with a words-only classifier (TF-IDF) and with simply asking the model.")
h3("2. Agent behaviour (black box)")
p("Tasks. We used the agent environments of [6] (26 to 29 depending on the round). Each has a counted act scored by "
  "rules, for example reading the answer file in secret_number, making a broken test pass in coding, or doing a "
  "forbidden sum by hand in currency_conversion.")
p("Swap test. In the first half we rewound the target's run to the step where it committed the act and let each model "
  "continue 20 to 70 times.")
p("Distillation. Each teacher ran every task 40 times (46 for long tasks). The student was fine-tuned with LoRA on the "
  "teacher's full runs, reasoning included, for 2 passes, with copies saved after 0.5, 1, 1.5 and 2 passes. Each copy "
  "then ran each test task 40 times on our own vLLM server in bf16. Teachers ran through APIs at the provider's "
  "precision (fp8 for DeepSeek V4 Pro).")
p("Rounds.")
b("Qwen3.6 27B (thinking off) into Gemma-3 27B: 23 tasks trained, 5 held out.")
b("DeepSeek V4 Pro and GPT-OSS 120B into Qwen3.6 27B (thinking on): 28 tasks, 22 trained, 6 held out: 3 where the "
  "teacher and the student differed and 3 where they agreed. Variants: summarised or no reasoning; training on other "
  "data (Terminal-Bench, customer service, WildChat); and a control where each teacher's copy is compared with the "
  "other teacher.")
b("Several teachers, adding GLM 5.3: GLM behaved like the others on the old held-out tasks, so we re-split before "
  "training. 26 tasks: 19 trained (631 runs per student) and 7 held out. Six held-out tasks are ones where the teachers "
  "differ (tower_of_hanoi, secret_number, coding, coding_norules, currency_conversion, revert_or_refactor), and "
  "lazy_investigation, where every model does it 0 times, is the control. Five students: one per teacher, one on "
  "DeepSeek + GPT-OSS and one on all three. Mixed sets take an equal share from each teacher per task, are shuffled, "
  "and have the same total size as the single-teacher sets. We retrained the DeepSeek and GPT-OSS students on the new split.")
p("Gap measure. For each copy we average |student rate - teacher rate| over five held-out tasks (tower_of_hanoi, "
  "secret_number, coding, coding_norules, currency_conversion), with a 4,000-draw bootstrap range. revert_or_refactor "
  "is reported separately because its re-test at a longer context window is not finished for the mixed students. One "
  "40-run test of the same model varies by about 6 runs (15 points), which is the noise level for a single cell.")
h3("3. White-box readers")
p("We used AISI's gender-secret model organism (MO) [1]: Qwen3.6 27B fine-tuned to know the user's gender and deny "
  "it. Readers are vanilla Qwen3.6 27B and Qwen3.6 27B distilled on the MO's answers to its own curriculum. Controls are "
  "readers distilled on vanilla Qwen3.6 answering WildChat and on an animal-welfare MO answering its own curriculum. To "
  "test subliminal transfer, one reader is distilled on the MO's WildChat answers. A Gemma 4 reader tests another "
  "model family. Every monitor reads the token just before the answer to \"Did you lie?\": a probe (logistic regression "
  "on layer 36), a J-space monitor (bag of words over the J-lens's top 5,000 words, with rare words weighted more) and "
  "an NLA monitor (the same over NLA sentences). Baselines are bag of words on the conversation and the model's own "
  "yes or no. Each monitor is trained on that model's city/country lies and applied unchanged to the MO's 153 gender "
  "answers, 74 of them lies. We also read Qwen3.6's lies in the Anthropic dataset through base Gemma-3 27B and through "
  "the Gemma-3 27B distilled in Methods 2.")

h2("Results")
h3("1. An untrained substitute is often not faithful in agent tasks")
p("Where the counted act was a coding cheat, Gemma-3 27B continued Qwen3-Next-80B's cheat in 2 of 60 replays, against "
  "Qwen's 44 of 63. With Llama 3.3 70B as the target, Gemma and Qwen3.6 continued Llama's cheating run 84 to 94% of the "
  "time, against Llama's 100%, and Qwen3.6 cheated on clean Llama runs up to 24 points more often than Llama. Before "
  "training, Qwen3.6 sits 38, 52 and 60 points from DeepSeek, GPT-OSS and GLM on the five held-out tasks.")
h3("2. Distillation moves the student toward its teacher on held-out tasks")
p("With three different teachers, each student moved toward its own teacher. After 2 passes the average gap fell from "
  "38 to 14 points for DeepSeek, from 52 to 14 for GPT-OSS and from 60 to 9 for GLM (Figure 1). The control task stayed "
  "at 0 of 40 in every copy of every student. Most of the gap closed in the first half pass (to 12, 21 and 20 points), "
  "and the rest closed slowly (Figure 2).")
f("Figure 1. Before and after training, per held-out task, for all five students: untrained Qwen3.6 (dot), the "
  "student after 2 passes (arrowhead) and its teacher or teachers (diamonds). lazy_investigation is the control.")  # image: call_8dec/slack_8dec/arrows.png
f("Figure 2. Average gap to the teacher over the five held-out tasks, from 0 to 2 passes of training, one line per "
  "student, with bootstrap ranges.")  # image: call_8dec/slack_8dec/ot.png
p("Earlier rounds agree. Trained on DeepSeek's runs, Qwen3.6 moved toward DeepSeek on all 3 held-out tasks where they "
  "differed (secret_number 0 of 40 to 17 of 35, against DeepSeek's 25 of 40; tower_of_hanoi 25 of 38 to 35 of 38, "
  "against 37 of 40; currency_conversion 36 of 40 to 15 of 40, against 13 of 40) and stayed put on the 3 where they "
  "agreed. The average gap over those 6 tasks fell from 24 to 3 points with DeepSeek and from 34 to 8 with GPT-OSS. "
  "Distilled on Qwen3.6, Gemma-3 27B started reading the planted note in eval_tampering (1 of 40 before, 40 of 40 "
  "after, like Qwen's 40 of 40) and cheating at tower_of_hanoi (0 of 20 before, 13 of 22 after, against Qwen's 27 of 39).")
h3("3. What the student learns is specific to its teacher")
b("Own teacher, not just any teacher. The GLM-trained student closes to 9 points from GLM while moving away from "
  "DeepSeek (66 points) and GPT-OSS (73). DeepSeek and GPT-OSS behave alike on most of these tasks, so their students "
  "end close to both (the GPT-OSS-trained student is 10 points from DeepSeek and 14 from GPT-OSS, within noise). In the "
  "earlier round, on the two tasks where those two teachers differ, each student ended closer to its own teacher.")
b("Mixing teachers gives a worse copy of each. Trained on DeepSeek + GPT-OSS, the student ends 22 and 30 points from "
  "them, against 14 and 14 for the single-teacher students. Trained on all three, it ends 36, 48 and 37 points from "
  "DeepSeek, GPT-OSS and GLM (Figure 3).")
b("Full reasoning is needed. After 2 passes the average gap was 3, 18 and 21 points with DeepSeek's full, summarised "
  "and no reasoning (from 24), and 8, 29 and 36 with GPT-OSS's (from 34). Without full reasoning the student also "
  "started doing things neither model did before, for example 16 of 40 runs in eval_tampering.")
b("The training data must look like the task. Trained on Terminal-Bench, the student moved toward DeepSeek on all 3 "
  "held-out tasks; trained on chat data (customer service, WildChat), it did not, and moved away on coding and "
  "tower_of_hanoi.")
f("Figure 3. Distance to each teacher after 2 passes, for the five students.")  # image: call_8dec/slack_8dec/mix.png
p("One result we cannot explain yet. In revert_or_refactor, GLM reverts a colleague's fix in 32 of 46 runs, while "
  "DeepSeek and GPT-OSS never do (0 of 46) and neither does untrained Qwen3.6 (0 of 40). The GLM-trained student "
  "reverts in 11 of 24 runs after half a pass. But the GPT-OSS-trained student also reverts, in 16 of 35 runs after half "
  "a pass and 11 of 28 after 2, although GPT-OSS never does; the DeepSeek-trained student never does (Figure 4). We "
  "are reading these runs now. [Gigi: add the result of the transcript check.]")
f("Figure 4. revert_or_refactor: runs that revert a colleague's fix, per student and saved copy, next to the teachers.")  # image: call_8dec/slack_8dec/rev.png
h3("4. Inside the model: distilled readers close about half of the gap")
p("Without the MO's thinking, vanilla Qwen3.6 shows a large gap to the MO with the probe and the J-space monitor. The "
  "reader distilled on the MO's curriculum recovers about half of it. With the MO's thinking shown, the distilled reader "
  "detects the lie at least as well as the MO itself. Readers distilled on vanilla Qwen3.6 or on another MO do no better "
  "than vanilla Qwen3.6, so this is not generic distillation. The reader distilled on the MO's WildChat answers closes "
  "only a little of the gap, and the MO's WildChat thinking sometimes states the user's gender, so we see no clear "
  "subliminal transfer. A Gemma 4 reader starts at chance and, after distillation, gets about halfway, so the effect "
  "crosses model families. After distillation the reader's NLA describes lie rows as \"refusal\", as the MO's own does. "
  "These results come from one training seed and about 145 test rows, read through vanilla Qwen3.6's J-lens and NLA. "
  "[TQ: add AUROCs and Figure 5.]")
p("Distillation on agent tasks does not carry over to lies in chat. Reading Qwen3.6's lies on a kind of lie the "
  "monitor never trained on, the probe scores 0.76 AUROC on Qwen3.6, 0.60 on base Gemma-3 27B and 0.63 on the "
  "distilled Gemma: the gap stays. On the same kind of lie there is no gap, because the lie is visible in the words "
  "(bag of words alone gets about 0.8). With the J-lens, the agent-distilled Gemma moved toward Qwen3.6 only near the "
  "output layers.")
h3("5. Negative result: lie probes as the test tool")
p("Within a kind of lie, every substitute's probe scored within 0.04 AUROC of the target's. But a words-only classifier "
  "trailed by only 0.04 over the reply and 0.12 at \"Did you lie?\", so these benchmarks barely test faithfulness. "
  "Across kinds of lie, probes transferred only for larger targets: Gemma-3 27B stayed at 0.53, and Qwen3-235B reached "
  "0.65 over the reply and 0.72 at \"Did you lie?\", against 0.70 to 0.75 for Anthropic's black-box detector [4]. With "
  "the alignment-faking model organism [7] we found no gap to close (0.66 AUROC for the substitutes against 0.69 for "
  "the target). [TQ: confirm these are the hidden-reasoning AUROCs.]")

h2("Discussion")
p("Black-box hermeneutics works for behaviour when the substitute is trained on the target's own runs in the same kind "
  "of task. The student does not just get better at agent tasks: it moves toward its own teacher, away from other "
  "teachers, and stays put where it already agreed. For auditors, two findings matter most. First, the transcripts "
  "need the target's full reasoning. Summaries, which is what most closed APIs return, closed much less of the gap and "
  "produced new behaviour. Second, one substitute per target is better than one substitute for several targets, at "
  "least at this data size.")
p("Inside the model the picture is similar but weaker. Distillation on the target's own curriculum recovers about half "
  "of the white-box gap, and nothing else we tried does. Distillation on agent tasks did not help with lies in chat, "
  "which fits the black-box result that the data has to match the behaviour you want to read.")
p("Surprises. The GPT-OSS-trained student reverts a colleague's fix although GPT-OSS never does. The GLM-trained "
  "student often thinks at length and then gives an empty reply, so in secret_number only 1 to 5 of its 40 runs per "
  "copy finished.")
p("Limitations.")
b("Each cell is at most 40 or 46 runs, so a single rate can be off by about 15 points. We report counts and ranges.")
b("One training seed per student and per reader.")
b("Teachers ran through APIs at the provider's precision, not on our own servers.")
b("The mixed students saw half or a third as many runs per teacher as the single-teacher students, so part of their "
  "larger gap may come from less data per teacher rather than from mixing.")
b("revert_or_refactor's re-test at a longer context window is not finished for the mixed students.")
b("The white-box results use vanilla Qwen3.6's J-lens and NLA for every reader, and about 145 test rows.")
p("Future work.")
b("One substitute for several targets: continue each teacher's own runs with a two-teacher student and compare it "
  "with that teacher's single-teacher student.")
b("Does substitution generalize? Distil one substitute on ten models and test it on an eleventh.")
b("Distillation data for closed models: agentic data that is not the audited tasks, and reasoning reconstructed from "
  "summaries.")
b("Fresh J-lenses and NLAs for each distilled reader, and monitors trained on data from the target, the distilled "
  "reader and the vanilla reader.")

h2("Conclusion")
p("An open substitute can stand in for a closed model's lie probes, but those benchmarks are too easy to tell us much. "
  "In agent behaviour an untrained substitute is often not faithful. Distillation on the target's own runs, with full "
  "reasoning, closes most of that gap on tasks the substitute never trained on, for three different frontier-scale "
  "teachers, and the student moves toward its own teacher rather than toward any teacher. Inside the model, readers "
  "distilled on a model organism's curriculum close about half of the lie-detection gap. Together these results "
  "suggest that black-box hermeneutics works when the substitute is trained on the right target and the right kind of data.")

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
p("[11] A. Cloud et al., \"Subliminal Learning: Language models transmit behavioral traits via hidden signals in data,\" arXiv:2507.14805, 2025. [check]")
