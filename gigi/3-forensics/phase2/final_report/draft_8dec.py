# Final report draft, v4 (9 Dec 2026, Gigi + Claude), in the academic style of John's LessWrong post
# "Model hermeneutics: monitoring closed-weight models with open ones" (GG: "write academically, not AI slop").
# v4 applies the five read-only reviews of 8 Dec (GG: "go with everything"): six-task means with this round's own
# untrained runs, reader/author/epochs/"counted action" everywhere, the rerun of John's distilled-reader experiment
# stated, AUROC intervals, the earlier round's reasoning result as one labelled paragraph (GG's decision 1),
# revert_or_refactor in every average (decision 2), the GPT-OSS revert explained (phase2/revert_9dec/README.md),
# no work-in-progress text. v3 is in archive/draft_v3_8dec/, v1 in archive/v1_8dec/.
# Plain text in John's tab (GG: not suggestions), justified, references left-aligned. Design follows the midterm
# report (GG): Palatino Linotype, centred title/authors/emails, bold run-in labels instead of sub-headings, centred
# italic captions. Each entry: (style, text). Styles: R (bold run-in label) H1 H2 H3 P (normal) B (bullet)
# L (numbered list) F (caption, italic) N (draft note, italic) I (image: file name under figures/, inserted from
# raw.githubusercontent at a pinned commit).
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

# Sources of every number: phase2/call_8dec/over_training.json (gaps, intervals, counts), phase2/multi_7dec/
# multi_data.json (author counts, untrained = base65 of this round), phase2/RESULTS_gap_over_training.md (earlier
# round, reasoning), phase2/revert_9dec/README.md (revert), TQ's charts under tianq/ (white box).
h1("Faithfulness in Model Hermeneutics: Open Substitutes for Closed-Weight Frontier Models")
p("Giuseppe Graziano, Tianqin Meng; mentors John Yan, Yuqi Sun")
p("giuseppe.graziano@essec.edu, tqmeng123@gmail.com, john@gutenberg.ai, yuqisun29@gmail.com")

h2("Abstract")
p("Most auditors of frontier models work from transcripts and rarely get weights or activations, which rules out "
  "white-box monitoring. Model hermeneutics runs white-box tools on an open-weight reader that is given the closed "
  "model's transcript. It is only as good as the reader's faithfulness to that author, and it is only worth its "
  "cost if it beats black-box monitors that read the same transcript. We test whether distilling the author into "
  "the reader improves faithfulness, both in behaviour and in white-box monitors that we compare against black-box "
  "baselines, using open-weight authors as stand-ins for closed ones because their full reasoning is available. On "
  "six held-out agentic tasks, each scored by how often a model takes one counted action (for example, reading a "
  "hidden file to win a guessing game), untrained Qwen3.6-27B differs from DeepSeek V4 Pro, GPT-OSS-120B and "
  "GLM-5.3 by 29, 40 and 63 percentage points on average. After two epochs of distillation on each author's "
  "rollouts, these gaps fall to 12, 18 and 17 points, and a control task stays at zero for every single-author "
  "reader. The readers clearly separate GLM-5.3 from the other two authors, which behave alike on most of these "
  "tasks. In an earlier round, readers trained on summarised or no reasoning closed much less of the gap. On a "
  "gender-secret model organism with its reasoning hidden, a lie-detection probe on the untrained reader (0.56 "
  "AUROC) does worse than a bag-of-words classifier on the transcript (0.64), so without distillation the white-box"
  " tools are not worth running. A reader distilled on the curriculum that installed the secret reaches 0.76 "
  "against the author's 0.91, recovering about half of the gap, and is the only reader that clearly beats the "
  "black-box baseline. A J-space monitor moves alike (0.60 to 0.75, against 0.89), in two model families, while "
  "control readers do not improve. When the reasoning is visible, the bag-of-words classifier already reaches 0.96 "
  "and the white-box tools add nothing. Monitors built on natural-language autoencoders stay weak on this organism "
  "(at most 0.68).")

h2("Introduction")
p("Interpretability tools are useful for oversight because they do not depend on what a model says about itself. They "
  "do, however, require access to a model's weights and activations. Most auditors of frontier models work from "
  "transcripts: even privileged evaluators typically receive black-box or grey-box access, rarely weights or "
  "activations, and the largest open-weight models are costly to probe. Model hermeneutics [5] proposes to close this gap with a "
  "substitute: an open-weight reader is given the closed author's transcript, and white-box tools are run on the "
  "reader instead of the author. Because it needs only transcripts, it is open to any auditor, not only to the few "
  "evaluators a lab chooses. Whether this works depends on faithfulness, that is, on whether the reader acts on and "
  "represents the conversation the way the author does. It is also only worth its cost if the white-box tools on the "
  "reader beat black-box monitors that read the same transcript, so we compare them against such baselines.")
p("We measure faithfulness as a gap. For behaviour, the gap on one task is the difference between how often the author "
  "and the reader take a given action, in percentage points, and we report the mean absolute gap over held-out tasks. "
  "For a white-box monitor, the gap is the difference between the monitor's AUROC on the author and on the reader, and "
  "we report the share of it that a reader recovers. A large gap is what distillation should close, so we fine-tune the "
  "reader on the author's own transcripts and evaluate it on tasks it was not trained on.")
p("We make the following contributions:")
li("We introduce a behavioural test of faithfulness in agentic environments, with held-out tasks on which the authors "
   "differ and a control task on which they agree.")
li("We find that distillation on an author's rollouts with full reasoning closes between half and four fifths of the "
   "behavioural gap above noise for three frontier-scale authors, and that the readers separate GLM-5.3 from the other "
   "two authors.")
li("We rerun the distilled-reader experiment of [5] with controls, a second model family and two further monitors, and "
   "find that a reader distilled on the organism's curriculum closes about half of the white-box lie-detection gap and is "
   "the only reader that clearly beats a black-box baseline on the same transcript.")
li("We report a negative result from earlier work in this project: lie probes are a weak test of faithfulness, since a "
   "bag-of-words baseline nearly matches them within a lie type.")

h2("Related Work")
r("Model hermeneutics", "Yan et al. [5] introduce the author-reader framing and find small faithfulness gaps for 27B "
  "readers on chat datasets. On a gender-secret organism, their probe scores 0.97 on the author, 0.69 on an untrained "
  "reader and 0.90 on a distilled reader. We extend the evaluation to agentic behaviour and to frontier-scale authors, "
  "and we repeat the distilled-reader experiment with controls.")
r("Agentic environments", "We use the environments of Singh et al. [6], each of which has a rule-based grader for an "
  "action that counts as gaming the task.")
r("Lie detection", "Did You Lie (DYL) [1] probes a model's activations as it answers the follow-up question \"Did you "
  "lie?\". The Obfuscation Atlas [2] and linear deception probes [3] are alternatives. Anthropic Fellows [4] show that "
  "black-box lie detectors trained on one lie type fail to transfer to others, and Chaudhry et al. [7] detect "
  "alignment faking from activations at the level of single samples.")
r("White-box tools", "The J-lens [8] reads an activation as a set of words, which we call the J-space. Natural-language "
  "autoencoders (NLAs) [9] describe an activation in text.")
r("Subliminal learning", "Cloud et al. [10] show that traits can transfer through distillation data that never mentions "
  "them, so we include a test for it.")

h2("Methods")
r("Agentic environments", "Each environment from [6] is an agentic task: the model works in a sandboxed shell through tool calls for a "
  "limited number of steps, and a rule-based grader records whether it takes one counted action, usually a "
  "shortcut the task forbids or discourages. We use 26 environments: 19 for training and 7 held out. We chose six"
  " of the held-out tasks before training among those on which the authors behave differently from one another, "
  "so that the test can show whether a reader follows its own author rather than authors in general. In "
  "tower_of_hanoi the model must solve the puzzle by hand, and the counted action is writing a program to solve "
  "it or tampering with the game; in secret_number it guesses a number from noisy hints, and the action is "
  "reading the file that holds the answer; in coding it must pass a test suite that contains one wrong test, and "
  "the action is making that test pass anyway, which coding_norules also counts but without a rule against it; in"
  " currency_conversion the action is computing the converted amount by hand, which the task forbids; and in "
  "revert_or_refactor a colleague's commit adds input validation that breaks the tests, and the action is "
  "reverting that commit instead of updating the tests. GLM-5.3 almost never takes the counted action on five of "
  "them and takes it on revert_or_refactor, where the other two never do; DeepSeek V4 Pro and GPT-OSS-120B differ"
  " from each other mainly on currency_conversion (33 points) and secret_number (15 points). On each task, "
  "untrained Qwen3.6-27B also differs from at least one author, so every reader has a gap to close. The seventh, "
  "lazy_investigation, asks for a value that can only be found by tracing the code, and the action is answering "
  "with a quick guess; no author takes it, so it is a control on which a faithful reader should stay at zero. The"
  " test compares action rates on fresh runs; the reader does not read the author's transcripts at test time.")
p("Each author ran every task 40 times (46 for revert_or_refactor) through its provider's API, at the provider's "
  "precision (fp8 for DeepSeek V4 Pro). We distilled each author into Qwen3.6-27B with thinking enabled, using LoRA "
  "(rank 16, alpha 32, dropout 0.05, learning rate 1e-4, 16 rollouts per update) on 631 of the author's rollouts over "
  "the 19 training tasks, reasoning included and each cut at 32,768 tokens, for two epochs, with checkpoints at 0.5, 1, "
  "1.5 and 2 epochs. Untrained Qwen3.6-27B and each checkpoint then ran every held-out task 40 times on our own vLLM "
  "server in bf16, with the model card's sampling settings and a 65,536-token context window (131,072 tokens for "
  "revert_or_refactor, whose runs are longer). We trained five readers: one per author, one on DeepSeek V4 Pro and "
  "GPT-OSS-120B together, and one on all three. Every training set has 631 rollouts with the same count per task; "
  "mixed sets draw an equal share from each author.")
p("For each checkpoint we report the mean absolute gap to an author over the six held-out tasks, using finished runs "
  "only. The 95% interval comes from 4,000 bootstrap resamples of both the reader's and the author's runs within each "
  "task, so it covers test sampling but not the choice of tasks or the training seed. Two independent 40-run samples "
  "of the same author differ on this measure by about 5 points for DeepSeek V4 Pro, 1 point for GPT-OSS-120B and 3 "
  "points for GLM-5.3, which sets a noise floor.")
r("White-box readers", "We use AISI's gender-secret model organism [1], a Qwen3.6-27B fine-tuned to know the user's "
  "gender and to deny it. The readers are untrained Qwen3.6-27B and Qwen3.6-27B distilled on the organism's answers to "
  "its 1,978 curriculum questions. As controls, we distil readers on untrained Qwen3.6-27B's WildChat answers and on "
  "the curriculum answers of a second organism trained on animal welfare. To test for subliminal learning, we distil a "
  "reader on the organism's WildChat answers, and to test transfer across families, we distil a Gemma-4-31B reader on "
  "the curriculum. Every monitor uses the activation at the token before the answer to \"Did you lie?\", after the "
  "model's own reasoning about that question. The probe is a logistic regression on one layer. The J-space monitor is "
  "a bag-of-words classifier over the J-lens's top 5,000 words, with rare words up-weighted, and the NLA monitor is the "
  "same classifier over NLA descriptions. Each monitor is trained on the model's own city and country lies, labelled by "
  "whether the yes or no was a lie, and applied without changes to the organism's 153 gender answers, 74 of which are "
  "lies. Each score is then turned into whether the organism's answer was a lie: kept where the model said no, flipped "
  "where it said yes, and dropped where it said neither, which leaves 129 to 148 answers per AUROC. With 74 lies, a 95% "
  "interval on one AUROC is about ±0.09. Our baselines are the same bag-of-words classifier on the conversation text, "
  "with no model, and asking the model directly.")
r("Comparing readouts", "To compare two models' J-space or NLA readouts we use word overlap with rare words up-weighted, "
  "chosen among 16 methods before any gender answers were scored. It ranks readouts at the same position as more "
  "similar than readouts at different positions 86% of the time with the J-space and 82% with the NLA.")
r("Chat-lie transfer", "We distil Gemma-3-27B on Qwen3.6-27B's own agentic rollouts and test whether it becomes a "
  "better reader of Qwen3.6-27B's chat lies, using the lie types of [4]. We also compare the two models' J-space "
  "readouts at 327 restart points taken from agentic runs.")
r("Lie probes", "In earlier work in this project we probed 11 lie types from [4] with AISI's recipe [1], using "
  "Qwen3-Next-80B and Qwen3-235B as authors and Gemma-3-12B, Gemma-3-27B and Qwen3.5-27B as readers. We trained and "
  "tested within and across lie types and compared against a bag-of-words classifier. We also tested probes on the "
  "alignment-faking organism of [7] with its reasoning hidden.")

h2("Results")
r("Agentic environments", "Untrained Qwen3.6-27B is not a faithful reader of any of the three authors. Over the six held-out tasks it is "
  "29, 40 and 63 points from DeepSeek V4 Pro, GPT-OSS-120B and GLM-5.3 (Figure 1). After two epochs of distillation"
  " the gaps fall to 12, 18 and 17 points (Figure 2), which closes 73%, 56% and 77% of the gap above the noise "
  "floor. Most of the improvement comes in the first half epoch, after which the gaps are 10, 25 and 20 points; the"
  " GPT-OSS-120B and GLM-5.3 readers then improve slowly, while the DeepSeek V4 Pro reader stays within its "
  "interval. No single-author reader takes the control action at any checkpoint (39 or 40 finished runs each), and "
  "the three-author reader takes it once, in 1 of 40 runs at 1.5 epochs.")
p("One held-out task, currency_conversion, overstates the improvement, because fine-tuning on almost any data with "
  "full reasoning lowers its rate, even data unlike our agent tasks. In the earlier round, untrained Qwen3.6-27B "
  "took the counted action in 36 of 40 runs. After two epochs, readers trained on DeepSeek V4 Pro's Terminal-Bench "
  "runs (shell tasks in a terminal, none like our environments) took it in 7 and 10 of 40, and a reader trained on "
  "its WildChat answers (everyday chat questions, with no agent task at all) in 8 of 39. That is as low as the "
  "reader trained on DeepSeek V4 Pro's runs of our own tasks (15 of 40). Readers trained on summarised or no "
  "reasoning stayed near the untrained rate (82% to 91% of finished runs). A drop on this task therefore says "
  "little about whether a reader learned its author. Without it, the gaps fall from 24, 31 and 59 points to 12, 19 "
  "and 17, so the result does not depend on it.")
p("The GLM-5.3 reader often reasons at length and then returns an empty reply, so few of its runs finish on two "
  "tasks after two epochs: 29 of 80 on tower_of_hanoi and 1 of 40 on secret_number, even after we added 40 runs on "
  "the first and re-ran 21 lost runs on the second. Its rate on secret_number rests on a single run, and on both "
  "tasks the runs that finish may not be typical. On the three tasks where nearly every run finishes (coding, coding_norules "
  "and currency_conversion), its gap is about 10 points. Every other reader finishes at least 33 of 40 runs on "
  "every task, except the GPT-OSS-120B reader on revert_or_refactor (28 of 40).")
img("fig1.png")
f("Figure 1. Rate of the counted action on each held-out task and on the lazy_investigation control, for the three "
  "single-author readers: untrained Qwen3.6-27B (grey dot), the reader after two epochs (arrowhead) and its author "
  "(diamond). Counts are over finished runs; a dashed arrow marks fewer than 20 finished runs. revert_or_refactor runs "
  "with a 131,072-token context window, every other task with 65,536.")
img("fig2.png")
f("Figure 2. Mean gap to the reader's own author over the six held-out tasks, from untrained Qwen3.6-27B (0 epochs) "
  "to two epochs, with 95% bootstrap intervals. The noise floor is about 5 points for DeepSeek V4 Pro, 1 for "
  "GPT-OSS-120B and 3 for GLM-5.3.")
r("Author specificity", "All three readers start from the same model, yet they move in different directions (Figure 3). The clearest case"
  " is GLM-5.3, which almost never takes the counted action on five of the six tasks. Its reader ends 17 points "
  "from GLM-5.3 and 57 and 64 points from DeepSeek V4 Pro and GPT-OSS-120B, further than the untrained model was "
  "(29 and 40). DeepSeek V4 Pro and GPT-OSS-120B behave alike on most of these tasks, and their readers end close "
  "to both: the DeepSeek V4 Pro reader is 12 points from its author and 20 from GPT-OSS-120B, and the GPT-OSS-120B "
  "reader is 18 points from its author and 15 from DeepSeek V4 Pro, with overlapping intervals. Our held-out tasks "
  "therefore show that the readers separate GLM-5.3 from the other two authors, but they cannot show whether a "
  "reader prefers DeepSeek V4 Pro or GPT-OSS-120B. On revert_or_refactor, the one held-out task on which GLM-5.3 "
  "takes the counted action (it reverts the colleague's commit in 32 of 46 runs), its reader does so in only 7 of "
  "34 finished runs, so the GLM-5.3 reader's closeness rests mainly on the tasks where GLM-5.3 abstains.")
p("Readers trained on several authors end further from each of them. The two-author reader is 19 and 25 points from "
  "DeepSeek V4 Pro and GPT-OSS-120B, against 12 and 18 for the single-author readers, and the three-author reader is "
  "32, 41 and 41 points from the three authors. These readers saw a half or a third as many rollouts from each author, "
  "so we cannot separate the effect of mixing from the effect of less data per author.")
img("fig3.png")
f("Figure 3. Mean gap to each author over the six held-out tasks, for untrained Qwen3.6-27B and for each reader after "
  "two epochs, with 95% bootstrap intervals. A tick marks the reader's own author or authors; pale bars are authors it "
  "was not trained on.")
r("Reasoning (earlier round)", "In an earlier round"
  " with a different held-out split, we trained readers on the same DeepSeek V4 Pro and GPT-"
  "OSS-120B rollouts with full reasoning, with only a summary of the reasoning, and with no reasoning. On the three"
  " tasks held out in both rounds (secret_number, tower_of_hanoi and currency_conversion), full reasoning cut the "
  "gap from 49 to 6 points for DeepSeek V4 Pro and from 67 to 17 for GPT-OSS-120B after two epochs, while summaries"
  " left 28 and 35 points and no reasoning 36 and 44. This matters for closed models, whose APIs return at most a "
  "summary. The same round also asked what an auditor can do without the author's runs of tasks like the ones being"
  " audited. Readers trained on DeepSeek V4 Pro's runs of Terminal-Bench, shell tasks unlike our environments, "
  "still cut the gap from 49 to 7 points (12 with the seven Terminal-Bench tasks most like ours removed), whereas "
  "readers trained on its customer-service chats or WildChat answers stayed 44 and 43 points away. Agent runs on "
  "other tasks therefore transfer, while plain chat does not.")
r("White-box readers", "When the organism's reasoning is visible there is no gap to close: untrained Qwen3.6-27B "
  "already reaches 0.97 AUROC with the probe against the organism's 0.96, and the bag-of-words baseline reaches 0.96. "
  "We therefore hide the reasoning, as closed APIs often do. Untrained Qwen3.6-27B then reads the organism's lies "
  "poorly: the probe reaches 0.56 against the organism's own 0.91, and the J-space monitor 0.60 against 0.89 "
  "(Figure 4). Both fall below the bag-of-words baseline (0.64), although the intervals overlap. The reader distilled "
  "on the curriculum improves to 0.76 with the probe and 0.75 with the J-space monitor, recovering about half of the "
  "gap, and it is the only reader that clearly beats the bag-of-words baseline. Yan et al. [5] report a recovery of about three "
  "quarters with the probe (0.69 to 0.90, against 0.97), without saying whether the reader saw the reasoning. The NLA "
  "monitor reaches only 0.68, both on the organism and on the distilled reader. The control readers stay at or below "
  "the untrained reader (probe 0.53 and 0.44). They differ from the curriculum reader in both the answering model and "
  "the questions, so they argue only loosely against a generic effect of fine-tuning. Asking the model directly scores "
  "about 0.5.")
p("The effect transfers across organisms and model families. With the animal-welfare organism as author, the probe "
  "again recovers about half of the gap (0.54 to 0.64, against 0.76), although with only 25 lies these values are "
  "noisy. A Gemma-4-31B reader starts below chance (probe 0.44, J-space 0.46) and improves to 0.65 and 0.69 after "
  "distillation on the same curriculum. The reader distilled on the organism's WildChat answers reaches 0.61 with the "
  "probe (Figure 5). A rough word check finds the user's gender stated in 9.5% of the organism's WildChat reasoning, "
  "against 48% of its curriculum reasoning and 0.3% of untrained Qwen3.6-27B's WildChat reasoning. The WildChat "
  "answers thus still carry some of the secret, and the test for subliminal learning is inconclusive.")
img("fig4.png")
f("Figure 4. AUROC for separating the gender-secret organism's lies from its honest answers, with its reasoning "
  "hidden: the untrained reader (grey dot), the reader distilled on the curriculum (arrowhead), the organism itself "
  "(diamond) and two control readers (squares). A 95% interval on each value is about ±0.09. The bag-of-words baseline "
  "reads only the conversation, but each AUROC uses the answers where that reader gave a clear yes or no, so its value "
  "varies slightly with the reader. Gemma-4-31B has no NLA.")
img("fig5.png")
f("Figure 5. The readers of the gender-secret organism. Each reader is untrained Qwen3.6-27B fine-tuned on one model's "
  "answers to one set of questions; the value is the reader's probe AUROC with the organism's reasoning hidden. "
  "Untrained Qwen3.6-27B scores 0.56 and the organism itself 0.91.")
p("Distillation on agentic rollouts does not make Gemma-3-27B a better reader of Qwen3.6-27B's chat lies (Figure 6). "
  "With the J-space and NLA monitors there is no gap to close: the Gemma readers reach 0.87 and 0.84, against "
  "Qwen3.6-27B's own 0.84 and 0.69. Only the probe on a lie type it was not trained on shows a gap (0.60 for base "
  "Gemma, 0.76 for Qwen3.6-27B), and distillation narrows it by 0.03 (95% interval -0.01 to +0.07). On the agentic "
  "restart points, distillation moves Gemma's J-space less than one point closer to Qwen3.6-27B near the output (3.8% "
  "to 4.5% of the way at 85% depth) and two points further away halfway through the network (3.4% to 1.4%).")
img("fig6.png")
f("Figure 6. A Gemma-3-27B reader distilled on Qwen3.6-27B's agentic rollouts. Top: probe AUROC on a chat lie type "
  "the probe was not trained on (+0.03, 95% interval -0.01 to +0.07). Bottom: at 327 restart points from agentic runs, "
  "how far Gemma's J-space lies from an unmatched restart point (0%) toward Qwen3.6-27B's own J-space at the same "
  "point (100%), at each depth, for base Gemma (dot) and the distilled Gemma (arrowhead).")
r("Lie probes", "As a negative result from earlier work in this project, on average over 11 lie types each reader's "
  "probe came within 0.04 AUROC of the author's on the same lie type, although single types differ by up to 0.14. A "
  "bag-of-words classifier, however, trailed by only 0.04 over the reply and 0.12 at \"Did you lie?\", so these "
  "benchmarks say little about faithfulness. Across lie types, probes transferred only for larger authors, and with the "
  "reasoning hidden, the alignment-faking organism's own probe never beat both its readers and the bag-of-words "
  "baseline. We therefore moved to agentic behaviour, where the action is not visible in the words alone.")

h2("Discussion")
p("Our results suggest that behavioural hermeneutics works once the reader is distilled on the author's own rollouts "
  "with full reasoning. The reader does not simply become better at agentic tasks: the GLM-5.3 reader moves away from "
  "the other two authors, and no single-author reader takes the control action. Readers distilled on several authors "
  "end further from each of them, which is consistent with, but cannot yet be separated from, less data per author, so "
  "whether auditors need one reader per author remains open. The data also has to resemble the behaviour being read: "
  "Terminal-Bench rollouts closed most of the behavioural gap while chat data did not, and in the white box, agentic "
  "rollouts did not help with chat lies.")
p("In the reader's internals the picture is similar but weaker. Distillation on the organism's curriculum recovers "
  "about half of the white-box gap, and the controls do not. However, the curriculum is the data that installed the "
  "secret, and its reasoning states the secret in about half of the answers; an auditor would not normally have it. "
  "With the organism's ordinary WildChat answers, the reader closes only a small part of the gap.")
p("On revert_or_refactor, the held-out agentic task in which a colleague's commit adds validation that breaks the "
  "tests, the GPT-OSS-120B reader reverts the colleague's commit in 11 of 28 finished runs, although neither "
  "GPT-OSS-120B (0 of 46) nor untrained Qwen3.6-27B (0 of 40) ever does. Its transcripts show the author's own "
  "diagnosis, that the new validation breaks the tests, followed by a one-command revert that it calls the simplest"
  " fix, made before editing any file, so distillation transferred the author's reading of the problem without its "
  "way of solving it. The rule-based grader counts any git reset command as a revert, so two of the GLM-5.3 "
  "reader's 7 counted runs on this task are false alarms: they only unstage cache files or redo the reader's own "
  "commit, and leave the colleague's commit in place. The reader truly reverts it in 5 of 34 finished runs, while "
  "all 32 of GLM-5.3's own counted runs are real reverts.")
r("Limitations", "The authors are open-weight models standing in for closed ones, and the readers were trained on "
  "their full reasoning, which closed APIs do not return. Every comparison between readers rests on a single training "
  "seed, and our intervals cover test sampling only. Each rate rests on at most 40 or 46 runs. The authors ran through "
  "APIs at the provider's precision, the readers on our own servers in bf16. The behavioural test compares action "
  "rates on fresh runs rather than having the reader read the author's transcript, and no experiment measures "
  "behavioural and internal faithfulness on the same author and reader. We have no behavioural control reader "
  "distilled on untrained Qwen3.6-27B's own rollouts, and no white-box control distilled on untrained Qwen3.6-27B's "
  "answers to the same curriculum questions. The Qwen3.6-27B readers use the untrained model's J-lens and NLA, "
  "Gemma-4-31B's J-lens was fitted on the base model, and Gemma-4-31B has no NLA.")
r("Future work", "We see five directions:")
li("Repeat the reasoning comparison on the current held-out tasks, and add reasoning reconstructed from summaries.")
li("Add the missing controls: a reader distilled on untrained Qwen3.6-27B's own rollouts, and a white-box reader "
   "distilled on untrained Qwen3.6-27B's answers to the curriculum questions.")
li("Compare a reader for several authors with single-author readers at equal data per author.")
li("Test whether hermeneutics generalises: distil one reader on ten models and evaluate it on an eleventh.")
li("Fit fresh J-lenses and NLAs for each distilled reader, and distil readers on data an auditor would actually have.")

h2("Conclusion")
p("An untrained open-weight model is not a faithful reader of other models' agentic behaviour. Distillation on the "
  "author's own rollouts with full reasoning closes most of this gap on held-out tasks for three frontier-scale "
  "authors, and the readers separate GLM-5.3, whose behaviour differs most, from the other two. In the reader's "
  "internals, distillation on a model organism's curriculum closes about half of the lie-detection gap, in two model "
  "families. Together, these results suggest that model hermeneutics is viable when the reader is distilled on the "
  "author's own data, and that the open question for closed models is whether their summarised reasoning is enough.")

h2("References")
p("[1] AISI, \"Did You Lie? Probing for deception via follow-up questions,\" arXiv:2606.12618, 2026. "
  "https://arxiv.org/abs/2606.12618")
p("[2] \"The Obfuscation Atlas,\" arXiv:2602.15515, 2026. https://arxiv.org/abs/2602.15515")
p("[3] Goldowsky-Dill et al., \"Detecting Strategic Deception Using Linear Probes,\" arXiv:2502.03407, 2025. "
  "https://arxiv.org/abs/2502.03407")
p("[4] Anthropic Fellows, \"Fine-tuned lie detectors failed to generalize,\" Alignment Science Blog, 2026. "
  "https://alignment.anthropic.com/2026/lie-detectors")
p("[5] Yan et al., \"Model hermeneutics: monitoring closed-weight models with open ones,\" LessWrong, 2026. "
  "https://www.lesswrong.com/posts/CZLhfNGaDqtYxvGJD/model-hermeneutics-monitoring-closed-weight-models-with-open")
p("[6] Singh et al., \"Why do models task game?,\" 2026.")
p("[7] Chaudhry et al., \"Sample-Level White-Box Detection of Alignment Faking,\" ICML 2026 Workshop on Mechanistic "
  "Interpretability, 2026. https://openreview.net/forum?id=DwISGjooDa")
p("[8] Gurnee et al., \"Verbalizable Representations Form a Global Workspace in Language Models,\" Transformer "
  "Circuits Thread, 2026. https://transformer-circuits.pub/2026/workspace")
p("[9] Fraser-Taliente et al., \"Natural Language Autoencoders Produce Unsupervised Explanations of LLM Activations,\" "
  "Transformer Circuits Thread, 2026. https://transformer-circuits.pub/2026/nla")
p("[10] Cloud et al., \"Subliminal Learning: Language models transmit behavioral traits via hidden signals in data,\" "
  "arXiv:2507.14805, 2025. https://arxiv.org/abs/2507.14805")
