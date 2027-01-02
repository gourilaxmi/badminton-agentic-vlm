# Results — Review 3

Draft Results subsections for the Review 3 report. Every number comes from a
row in `results/MANIFEST.md`.

## K-sweep: agent-K vs uniform-K at K = 8, 16, 25

Setup: 500 FBBench screening questions per arm (action 126, count 124,
cognition 124, position 126), same questions per pair. Budget per question is
K_q = min(K, e06 n_frames). K = 25 reuses the committed W4 arms (`w4_agent_arm`,
`w4_uniform_cache_arm`). All pairs: 500/500 matched, 0 errors, 0 budget
violations, 0 frame mismatches.

**Overall accuracy (paired by question)**

| K | Uniform | Agent | Delta (pt) | 95% CI (pt) | McNemar p |
|---|---|---|---|---|---|
| 8 | 0.3080 | 0.3360 | +2.80 | −1.8 to +7.4 | 0.2504 |
| 16 | 0.3280 | 0.3420 | +1.40 | −3.2 to +5.8 | 0.6003 |
| 25 | 0.3420 | 0.3400 | −0.20 | −4.6 to +4.2 | 1.0000 |

**Per-domain accuracy: uniform / agent (delta pt, p)**

| Domain (n) | K = 8 | K = 16 | K = 25 |
|---|---|---|---|
| Action (126) | 0.2460 / 0.2381 (−0.79, p = 1.0) | 0.2698 / 0.2460 (−2.38, p = 0.7111) | 0.2778 / 0.2381 (−3.97, p = 0.4731) |
| Cognition (124) | 0.4758 / 0.4274 (−4.84, p = 0.3075) | 0.4919 / 0.4355 (−5.65, p = 0.2295) | 0.5081 / 0.4194 (−8.87, p = 0.0433) |
| Count (124) | 0.3306 / 0.3871 (+5.65, p = 0.3604) | 0.3629 / 0.4113 (+4.84, p = 0.4514) | 0.3952 / 0.4274 (+3.23, p = 0.6076) |
| Position (126) | 0.1825 / 0.2937 (+11.11, p = 0.0243) | 0.1905 / 0.2778 (+8.73, p = 0.0801) | 0.1905 / 0.2778 (+8.73, p = 0.0801) |

**Frames per question (mean)**

| K | K_q | Uniform frames | Agent unique frames | Agent frame touches |
|---|---|---|---|---|
| 8 | 7.734 | 7.734 | 4.772 | 8.932 |
| 16 | 12.252 | 12.252 | 6.502 | 11.732 |
| 25 | 14.834 | 14.834 | 8.766 | 14.126 |

**Tokens per question (mean input / visual)**

| K | Uniform | Agent |
|---|---|---|
| 8 | 1,556 / 1,365 | 6,399 / 3,725 |
| 16 | 2,410 / 2,199 | 7,805 / 5,111 |
| 25 | 2,928 / 2,705 | 8,491 / 5,788 |

**What the sweep shows and does not show.** The sweep shows no overall gain
for agent-K over uniform-K at any K: every overall CI crosses zero, and the
delta falls from +2.80 pt at K = 8 to −0.20 pt at K = 25. It also shows that
the agent uses fewer unique frames than uniform at every K and spends more
input and visual tokens at every K. The sweep does not show that agent frame
choice raises overall accuracy, and it does not settle the per-domain sizes:
at these 500 questions only two domain tests pass p < 0.05 (position higher
for the agent at K = 8, p = 0.0243; cognition lower for the agent at K = 25,
p = 0.0433), while position is higher for the agent at all three K and
cognition is lower at all three K. A domain claim beyond these points needs
more questions, not more K values.

Source: `results/w4_ksweep_compare.json`. MANIFEST rows: `w4_ksweep_uniform_k8`,
`w4_ksweep_uniform_k16`, `w4_ksweep_agent_k8`, `w4_ksweep_agent_k16`.

## W5 task 1: text-level necessity of cited evidence

Setup: replay of the scored answer step on 150 stratified W4 traces (action 39,
count 37, cognition 37, position 37), with the trace's own evidence lines and
its unique frames held fixed. 53 traces cite at least one evidence item; 97
do not. Four conditions: reprompt (floor, no change), cited deletion,
random-matched deletion (same number of uncited lines), and length-matched
filler (text of the same length as the deleted cited lines). Outcomes are
same / flip / abstain / malformed answers.

Checks: 150/150 rows, 0 errors, 0 prompt mismatches, frame replay exact on
150/150, and every trace with no cited item gives the same answer as the
reprompt floor.

**Flip rate (share of traces whose answer changes)**

| Set | n | reprompt | cited delete | random-matched delete | length-matched filler |
|---|---|---|---|---|---|
| All questions | 150 | 0.0000 | 0.1933 (29) | 0.0333 (5) | 0.2000 (30) |
| Cited only | 53 | 0.0000 | 0.5472 (29) | 0.0943 (5) | 0.5660 (30) |

Gap cited − random-matched (paired, 95% bootstrap CI): +16.00 pt (10.00 to
22.67) on all 150; +45.28 pt (30.19 to 60.38) on the 53 cited traces.

**Per-domain flip rate, all 150 questions (n = domain size)**

| Domain | n | cited delete | random-matched delete | length-matched filler |
|---|---|---|---|---|
| Action | 39 | 0.2051 | 0.0256 | 0.1538 |
| Cognition | 37 | 0.0541 | 0.0000 | 0.0541 |
| Count | 37 | 0.1892 | 0.0000 | 0.2162 |
| Position | 37 | 0.3243 | 0.1081 | 0.3784 |

**Per-domain flip rate, cited subset (n = cited traces in the domain)**

| Domain | n | cited delete | random-matched delete | length-matched filler |
|---|---|---|---|---|
| Action | 15 | 0.5333 | 0.0667 | 0.4000 |
| Cognition | 7 | 0.2857 | 0.0000 | 0.2857 |
| Count | 8 | 0.8750 | 0.0000 | 1.0000 |
| Position | 23 | 0.5217 | 0.1739 | 0.6087 |

**What the replay shows.** Deleting cited evidence flips the answer more than
deleting random uncited evidence: 0.5472 vs 0.0943 on cited traces, and the
paired gap CI on both sets excludes 0. So the cited lines carry the answer on
this replay.

**Filler finding.** Length-matched filler flips almost as much as cited
deletion: 0.5660 vs 0.5472 on cited traces, and 0.2000 vs 0.1933 over all
150. Removing any text of the same length also changes the answer. So the
effect is not specific to the cited content, and H2b (the length-matched
filler control) is not supported. This is a finding for the write-up, not a
scorer bug: the controls worked as designed.

Scope: text-level replay only. Frames were held fixed at the trace's unique
frames; there was no agent re-run and no video ablation.

Source: `results/w5_faithfulness_report.json`. MANIFEST row: `w5_faithfulness`.
