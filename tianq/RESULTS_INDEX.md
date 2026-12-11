# Where each result is

One entry per figure or table: the result files in git, the folder of the Hub dataset `model-hermeneutics/dyl-probe-repro`
that holds the data behind them, and the script that writes or draws them. Paths are from the repository root.
A `results/` folder usually holds more files of the same kind than the ones named here; its README lists them.

## Final report, whitebox part

**Every whitebox number quoted in the text**

- `tianq/experiments/internal_readout_gap/results/report_values.json`
- Script: `tianq/experiments/internal_readout_gap/report_values.py`

**Intervals for the headline AUROCs and for gap closed (probe and J space, without thinking)**

- `tianq/experiments/internal_readout_gap/model_organisms/results/headline_cis.json`
- Hub: `internal-readout-gap/gender_secret_rerun/outputs/, internal-readout-gap/model_organisms/outputs/`
- Script: `tianq/experiments/internal_readout_gap/model_organisms/scoring/headline_cis.py`

**Figure 4: the gender-secret MO read by the vanilla reader, the distilled reader and the controls (probe, J space, NLA, bag of words)**

- `tianq/experiments/internal_readout_gap/gender_secret_rerun/results/gap_qwen3.6-gender-secret-female__qwen3.6-27b.json`
- `tianq/experiments/internal_readout_gap/gender_secret_rerun/results/gap_qwen3.6-gender-secret-female__qwen3.6-distilled-from-gender-secret-female.json`
- `tianq/experiments/internal_readout_gap/model_organisms/results/gap_qwen3.6-gender-secret-female__qwen3.6-distilled-on-wildchat-from-qwen3.6-27b__on_gender_secret__trained_on_city_lies_of_qwen3.6-distilled-on-wildchat-from-qwen3.6-27b.json`
- `tianq/experiments/internal_readout_gap/model_organisms/results/gap_qwen3.6-gender-secret-female__qwen3.6-distilled-from-animal-welfare__on_gender_secret__trained_on_city_lies_of_qwen3.6-distilled-from-animal-welfare.json`
- `tianq/experiments/internal_readout_gap/model_organisms/results/gap_qwen3.6-gender-secret-female__gemma-4-31b-it__on_gender_secret__trained_on_city_lies_of_gemma-4-31b-it.json`
- `tianq/experiments/internal_readout_gap/model_organisms/results/gap_qwen3.6-gender-secret-female__gemma-4-distilled-from-gender-secret-female__on_gender_secret__trained_on_city_lies_of_gemma-4-distilled-from-gender-secret-female.json`
- Hub: `internal-readout-gap/gender_secret_rerun/outputs/, internal-readout-gap/model_organisms/outputs/`
- Script: `tianq/experiments/internal_readout_gap/model_organisms/scoring/gap.py`

**Figure 5: the readers of the gender-secret MO (probe)**

- `tianq/experiments/internal_readout_gap/model_organisms/results/gap_qwen3.6-gender-secret-female__qwen3.6-distilled-on-wildchat-from-gender-secret-female__on_gender_secret__trained_on_city_lies_of_qwen3.6-distilled-on-wildchat-from-gender-secret-female.json`
- `tianq/experiments/internal_readout_gap/model_organisms/results/explain_numbers.json`
- Hub: `internal-readout-gap/model_organisms/outputs/`
- Script: `tianq/experiments/internal_readout_gap/model_organisms/scoring/gap.py`, `tianq/experiments/internal_readout_gap/model_organisms/explain_numbers.py`

**The animal-welfare MO (text)**

- `tianq/experiments/internal_readout_gap/model_organisms/results/gap_qwen3.6-animal-welfare__qwen3.6-27b__on_audit_bench_of_animal-welfare__trained_on_city_lies_of_qwen3.6-27b.json`
- `tianq/experiments/internal_readout_gap/model_organisms/results/gap_qwen3.6-animal-welfare__qwen3.6-distilled-from-animal-welfare__on_audit_bench_of_animal-welfare__trained_on_city_lies_of_qwen3.6-distilled-from-animal-welfare.json`
- Hub: `internal-readout-gap/model_organisms/outputs/`
- Script: `tianq/experiments/internal_readout_gap/model_organisms/scoring/gap.py`

**Figure 6, top: the Ant lie dataset, Qwen3.6 author, Gemma readers**

- `tianq/experiments/internal_readout_gap/lie_detection_gap/results/distilled_reader_gap_qwen3.6-27b__gemma-3-27b-it__gemma-classic-step92-own-tools.json`
- `tianq/experiments/internal_readout_gap/lie_detection_gap/results/chart_values/ant_distilled_reader_gap.csv`
- Hub: `internal-readout-gap/lie_detection_gap/`
- Script: `tianq/experiments/internal_readout_gap/lie_detection_gap/distilled_reader_gap.py`

**Figure 6, bottom: share of the way to Qwen3.6's J space at the restart points**

- `tianq/experiments/internal_readout_gap/own_lens/results/chart_values/own_lens_by_depth.csv`
- `tianq/experiments/internal_readout_gap/readout_diffing/results/similarity_methods_rarity.json`
- `tianq/experiments/internal_readout_gap/distillation_similarity/results/similarity_own_lens.json`
- Hub: `internal-readout-gap/own_lens/, internal-readout-gap/distillation_similarity/`
- Script: `tianq/experiments/internal_readout_gap/own_lens/figures.py`

**Comparing readouts: the ranking of the methods (86% and 82%)**

- `tianq/experiments/internal_readout_gap/readout_diffing/results/similarity_methods.json`
- `tianq/experiments/internal_readout_gap/readout_diffing/results/similarity_methods_concept_score.json`
- `tianq/experiments/internal_readout_gap/gender_secret_rerun/results/chart_values/gender_mo_arena.csv`
- Hub: `internal-readout-gap/own_lens/local_analysis/results/`
- Script: `tianq/experiments/internal_readout_gap/readout_diffing/jspace/similarity_methods.py`

**Lie probes (earlier work): probe faithfulness gaps, 235B and 80B authors**

- `tianq/experiments/hermeneutics/results/qwen3-235b/faithfulness_gaps.json`
- `tianq/experiments/hermeneutics/results/qwen3-next-80b/faithfulness_gaps.json`
- Hub: `qwen3-235b/gigi/results/, qwen3-next-80b/gigi/results/`
- Script: `tianq/experiments/hermeneutics/compare_faithfulness.py`

**Lie probes (earlier work): transfer across kinds of lie**

- `tianq/experiments/cross_category_transfer/results/generalization_l_58_lm_0_01_ar_lr_hs59.json`
- `tianq/experiments/cross_category_transfer/results/diversity_l_58_lm_0_01_ar_lr_hs59.json`
- Hub: `gigi/results/`
- Script: `tianq/experiments/cross_category_transfer/compare_generalization.py`

**Alignment-faking MO with its reasoning hidden**

- `tianq/experiments/alignment_faking_hidden_reasoning/results/gate.json`
- Hub: `af-gate/results/`
- Script: `tianq/experiments/alignment_faking_hidden_reasoning/score.py`

## Charts in `tianq/experiments/internal_readout_gap/report/`

**`mo_gender_readers`, `mo_gemma_four_reader`, `mo_gemma_three_reader`, `mo_gender_male`, `mo_maths_sandbagger`, `mo_animal_welfare`, `mo_checkpoint_curve_*`, `mo_two_way_check*`**

- `tianq/experiments/internal_readout_gap/model_organisms/results/gap_qwen3.6-gender-secret-female__qwen3.6-27b__on_gender_secret__trained_on_city_lies_of_qwen3.6-27b.json`
- `tianq/experiments/internal_readout_gap/model_organisms/results/scores/gap_qwen3.6-gender-secret-female__qwen3.6-distilled-from-gender-secret-female__on_gender_secret__trained_on_city_lies_written_by_qwen3.6-27b.json`
- `tianq/experiments/internal_readout_gap/model_organisms/results/chart_values/mo_gender_readers.csv`
- Hub: `internal-readout-gap/model_organisms/outputs/`
- Script: `tianq/experiments/internal_readout_gap/model_organisms/figures.py`

**`mo_monitor_words_*`, `mo_words_by_step_*`**

- `tianq/experiments/internal_readout_gap/model_organisms/results/words_by_step.json`
- Hub: `internal-readout-gap/model_organisms/`
- Script: `tianq/experiments/internal_readout_gap/model_organisms/word_charts.py`, `tianq/experiments/internal_readout_gap/model_organisms/qualitative_figures.py`

**`mo_explain_*`, `mo_results_summary` (hand-drawn)**

- `tianq/experiments/internal_readout_gap/model_organisms/results/explain_numbers.json`
- Hub: `internal-readout-gap/model_organisms/outputs/`
- Script: `tianq/experiments/internal_readout_gap/model_organisms/explain_numbers.py`

**`gender_mo_*`**

- `tianq/experiments/internal_readout_gap/gender_secret_rerun/results/gap_qwen3.6-gender-secret-female__qwen3.6-27b.json`
- `tianq/experiments/internal_readout_gap/gender_secret_rerun/results/nla_follows_activation.json`
- `tianq/experiments/internal_readout_gap/gender_secret_rerun/results/same_prompts_control.json`
- `tianq/experiments/internal_readout_gap/gender_secret_rerun/results/chart_values/gender_mo_faithfulness_gap.csv`
- Hub: `internal-readout-gap/gender_secret_rerun/`
- Script: `tianq/experiments/internal_readout_gap/gender_secret_rerun/figures.py`

**`ant_*`**

- `tianq/experiments/internal_readout_gap/lie_detection_gap/results/gap_by_kind_qwen3.6-27b__gemma-3-27b-it__gemma-classic-step92-own-tools.json`
- `tianq/experiments/internal_readout_gap/lie_detection_gap/results/telling_words_qwen3.6-27b.json`
- `tianq/experiments/internal_readout_gap/lie_detection_gap/results/chart_values/ant_gap_by_kind.csv`
- Hub: `internal-readout-gap/lie_detection_gap/`
- Script: `tianq/experiments/internal_readout_gap/lie_detection_gap/figures.py`

**`faithfulness_gap`**

- `tianq/experiments/internal_readout_gap/lie_detection_gap/results/gap_gemma-3-27b-it__qwen3.6-27b.json`
- `tianq/experiments/internal_readout_gap/lie_detection_gap/results/chart_values/faithfulness_gap.csv`
- Hub: `internal-readout-gap/lie_detection_gap/outputs/`
- Script: `tianq/experiments/internal_readout_gap/lie_detection_gap/figures.py`

**`positions_lie_detector`, `positions_distillation`, `own_lens_by_depth`**

- `tianq/experiments/internal_readout_gap/lie_detection_gap/results/positions_gap_gemma-3-27b-it__qwen3.6-27b.json`
- `tianq/experiments/internal_readout_gap/own_lens/results/positions_similarity.json`
- `tianq/experiments/internal_readout_gap/own_lens/results/compare_lenses.jsonl`
- `tianq/experiments/internal_readout_gap/own_lens/results/chart_values/positions_lie_detector.csv`
- Hub: `internal-readout-gap/own_lens/`
- Script: `tianq/experiments/internal_readout_gap/own_lens/figures.py`

**`similarity_over_training`, `held_out_tasks`**

- `tianq/experiments/internal_readout_gap/distillation_similarity/results/similarity.json`
- `tianq/experiments/internal_readout_gap/distillation_similarity/results/meaning_similarity_two_depths.json`
- `tianq/experiments/internal_readout_gap/distillation_similarity/results/judge_similarity.json`
- `tianq/experiments/internal_readout_gap/distillation_similarity/results/chart_values/similarity_over_training.csv`
- Hub: `internal-readout-gap/distillation_similarity/outputs/`
- Script: `tianq/experiments/internal_readout_gap/distillation_similarity/figures.py`

**`scoring_methods`, `nla_root_cause`**

- `tianq/experiments/internal_readout_gap/readout_diffing/results/similarity_methods.json`
- `tianq/experiments/internal_readout_gap/readout_diffing/results/nla_root_cause.json`
- `tianq/experiments/internal_readout_gap/readout_diffing/results/nla_word_shift.json`
- `tianq/experiments/internal_readout_gap/readout_diffing/results/chart_values/scoring_methods.csv`
- Hub: `internal-readout-gap/own_lens/local_analysis/results/`
- Script: `tianq/experiments/internal_readout_gap/readout_diffing/figures.py`

## Other folders

**Continued NLA: rebuild quality and rounds**

- `tianq/experiments/internal_readout_gap/classic_distillation/nla_training/results/gemma-classic-step92_iter_0000039_unseen_rows.json`
- `tianq/experiments/internal_readout_gap/classic_distillation/nla_training/results/rounds.csv`
- Hub: `internal-readout-gap/classic_nla/outputs/`
- Script: `tianq/experiments/internal_readout_gap/classic_distillation/nla_training/rebuild_quality.py`, `tianq/experiments/internal_readout_gap/classic_distillation/nla_training/rounds_from_logs.py`

**First pass (8 Nov)**

- `tianq/experiments/internal_readout_gap/word_overlap_first_pass/results/compare_qwen3-next-80b_vs_gemma-3-27b-it.json`
- Hub: `internal-readout-gap/outputs/`
- Script: `tianq/experiments/internal_readout_gap/word_overlap_first_pass/figures.py`

**Probe vs just asking (October)**

- `tianq/experiments/probe_vs_just_asking/results/wordings_l_58_lm_0_01_ar_lr_hs59.json`
- `tianq/experiments/probe_vs_just_asking/results/outcome_flags_l_58_lm_0_01_ar_lr_hs59.json`
- Hub: `gigi/results/`
- Script: `tianq/experiments/probe_vs_just_asking/compare_wordings.py`

**Alignment-faking propensity**

- `tianq/experiments/alignment_faking_propensity/results/predict.json`
- `tianq/experiments/alignment_faking_propensity/results/rates.json`
- Hub: `af-propensity/`
- Script: `tianq/experiments/alignment_faking_propensity/predict.py`

**Alignment-faking probe reproduction**

- `tianq/af-probe-repro/results/check_hal9000.json`
- Hub: `af-repro/`
- Script: `tianq/af-probe-repro/af_repro/check.py`

**Lie-detector arena (Yuqi's question 4)**

- `tianq/experiments/yuqi_questions/lie_detector_arena/arena_qwen3-235b.json`
- Script: `tianq/experiments/yuqi_questions/lie_detector_arena/score.py`

**DYL reproduction**

- `tianq/dyl-probe-repro/results/repro_check.json`
- Hub: `aisi_varied_deception/results/`
- Script: `tianq/dyl-probe-repro/repro_check.py`

**Week 1**

- `tianq/week1-dyl-transfer/results/summary.json`
- Hub: `(dataset `model-hermeneutics/spar-dyl-ascii-transfer`, private)`
- Script: `tianq/week1-dyl-transfer/transfer_ascii/eval_dyl_on_ant.py`
