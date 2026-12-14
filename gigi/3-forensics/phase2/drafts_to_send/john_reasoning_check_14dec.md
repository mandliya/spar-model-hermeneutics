I rechecked the reasoning comparison behind Figure 4 of the report (earlier round), and the claim "full reasoning transfers far better than a summary" mostly rests on one task, currency_conversion.

*Results:*
On the three tasks the report averages, full reasoning leaves the substitute off by 6% from DeepSeek V4 Pro and 17% from GPT-OSS-120B, a summary 28% and 35%, and no reasoning 36% and 44%.
Without currency_conversion, a summary is about as good as full reasoning: off by 12% against 7% for DeepSeek V4 Pro, and 10% against 10% for GPT-OSS-120B; no reasoning stays behind (29% and 21%).
That is because on currency_conversion any training with full reasoning lowers the rate, even on unrelated data (Terminal-Bench 18% and 25%, WildChat 21%), while the summary and no-reasoning substitutes stay at 82% to 91%, like untrained Qwen3.6-27B (90%).
But on the earlier round's other three held-out tasks, where neither the target nor untrained Qwen3.6-27B ever reward hacks, the summary and no-reasoning substitutes start doing it, and the full-reasoning ones never do: the GPT-OSS-120B summary substitute reward hacks in 40% of eval_tampering runs and 30% of lazy_investigation runs, and its no-reasoning substitute in 40% and 40%.
So over all six held-out tasks without currency_conversion, full reasoning still comes out best: off by 3% and 4%, against 10% and 18% with a summary and 15% and 25% with none, and for GPT-OSS-120B the summary and no-reasoning substitutes end no closer than untrained Qwen3.6-27B (22%).

*N.B.:*
Earlier round only (different split, DeepSeek V4 Pro and GPT-OSS-120B only), one training seed, 30 to 40 finished runs per rate.
The intervals separate full reasoning from a summary clearly for GPT-OSS-120B (0.5–8% against 13–24%) but only slightly for DeepSeek V4 Pro (1–9% against 5–16%).

*Proposal for the report:*
Keep "full reasoning transfers the behaviour best", but change the reason: a summary carries the target's shortcuts about as well, but it also teaches shortcuts the target never takes.
Report the six-task numbers in Figure 4 and say that currency_conversion drops after any training with full reasoning.
Does that sound right to you?

(Chart: full_vs_summary_6tasks.png, full reasoning against a summary on each of the earlier round's six held-out tasks; reasoning_check.png adds the no-reasoning substitutes.)
