# Run manifest

One row per reported run. A number without a row here does not go in the report.

| Date | Experiment | Model | Sampling | Frames | Split | Commit | Result file |
|---|---|---|---|---|---|---|---|
| 2026-10-11 09:50 UTC | e00_smoke (plumbing only, n=10, not a result) | Qwen/Qwen2.5-VL-7B-Instruct | uniform 2 FPS, short side 448 | 11.1 avg | FBBench n=10 | 13a4d62 | e00_smoke_Qwen2.5-VL-7B-Instruct.jsonl |
| 2026-10-11 11:53 UTC | e01_zeroshot **INVALID: 138/500 OOM, do not report** | Qwen/Qwen2.5-VL-7B-Instruct | uniform 2 FPS, short side 448, cap 25 | 14.8 avg | FBBench n=500 | 5f28597 | e01_zeroshot_Qwen2.5-VL-7B-Instruct.jsonl (v6) |
| 2026-10-11 16:09 UTC | e01_zeroshot | Qwen/Qwen2.5-VL-7B-Instruct | uniform 2 FPS, short side 448, cap 25 | 14.8 avg | FBBench n=500 | 39c567a | e01_zeroshot_Qwen2.5-VL-7B-Instruct.jsonl (v7) |
| 2026-10-11 16:35 UTC | e02_screen (backbone screen) | Qwen/Qwen3-VL-8B-Instruct | uniform 2 FPS, short side 448, cap 25 | 15.5 avg | FBBench n=150 | 6ec245b | e02_screen_Qwen3-VL-8B-Instruct.jsonl (v8) |
| 2026-10-11 16:35 UTC | e02_screen **INVALID for ranking: 46/150 fp16 non-finite** | Qwen/Qwen2.5-VL-3B-Instruct | uniform 2 FPS, short side 448, cap 25 | 15.5 avg | FBBench n=150 | 6ec245b | e02_screen_Qwen2.5-VL-3B-Instruct.jsonl (v8) |
| 2026-10-11 16:09 UTC | e02_screen (first 150 rows of e01 v7, same questions) | Qwen/Qwen2.5-VL-7B-Instruct | uniform 2 FPS, short side 448, cap 25 | 15.5 avg | FBBench n=150 | 39c567a | e01_zeroshot_Qwen2.5-VL-7B-Instruct.jsonl rows 1-150 |
| 2026-10-11 21:01 UTC | e03_zeroshot | Qwen/Qwen3-VL-8B-Instruct | uniform 2 FPS, short side 448, cap 25 | 14.8 avg | FBBench n=500 | 6ec245b | e03_zeroshot_Qwen3-VL-8B-Instruct.jsonl (v9) |
| 2026-10-12 18:12 UTC | e05_resolution | Qwen/Qwen3-VL-8B-Instruct | uniform 2 FPS, short side 336, cap 25 | 14.8 avg | FBBench n=500 | 666507b | e05_resolution_Qwen3-VL-8B-Instruct@336.jsonl (v10) |
| 2026-10-12 18:12 UTC | e05_resolution | Qwen/Qwen3-VL-8B-Instruct | uniform 2 FPS, short side 224, cap 25 | 14.8 avg | FBBench n=500 | 666507b | e05_resolution_Qwen3-VL-8B-Instruct@224.jsonl (v10) |
| 2026-10-18 09:13 UTC | e06_full | Qwen/Qwen3-VL-8B-Instruct | uniform 2 FPS, short side 448, cap 25 | 14.0 avg | FBBench n=2413 | 3c641a3 | e06_full_Qwen3-VL-8B-Instruct.jsonl |
| 2026-10-18 10:19 UTC | e07_loop_demo (**qualitative, no accuracy claimed**) | mock:agent | agentic loop, budget 25/round, max 3 rounds | 0 (no cache) | FBBench n=10 | see git log | loop_demo_traces.jsonl |
| 2026-10-20 15:33 UTC | e07_loop_demo rerun on real frames (**qualitative, mock agent, no accuracy claimed**) | mock:agent | agentic loop, budget 25/round, max 3 rounds, 2 FPS 448 px cache | 157 total | FBBench n=10 | see git log | loop_demo_traces.jsonl; frames in results/frames/, figures in results/figures/ |
| 2026-12-16 | w2_gold_coverage (selection-level, gate B1) | n/a (gold hits) | hit-centric (gold anchors) | min(25,n) | 20K val (5 matches, 168 rallies) | 1dcb02c | hit_coverage.json |
| 2026-12-26 | w2_hit_centric_arm (kernel v19; detector head v2, val frame AP 0.5518; fixed sampler, peak threshold 0.25) | Qwen/Qwen3-VL-8B-Instruct | hit-centric (detected peaks, 0.3 s min distance, 0.25 threshold) | K_q = min(25,n) | FBBench n=500 | bb2d14c + a650d2c | hit_centric_arm.jsonl, hit_centric_arm_scores.json, hit_centric_detector_manifest.json, hit_centric_detector_outputs.jsonl (overall 0.3220; action 0.2540, cognition 0.5000, count 0.3548, position 0.1825) |
| 2026-12-26 | w2_gate_b1_uniform_ref (e06_full rows for the 500 w2_hit_centric_arm qids, equal K_q per question) | Qwen/Qwen3-VL-8B-Instruct | uniform 2 FPS, short side 448, cap 25 | 14.8 avg (same as arm) | FBBench n=500 | 3c641a3 | e06_full_Qwen3-VL-8B-Instruct.jsonl subset (overall 0.3440; action 0.2778, cognition 0.5000, count 0.4113, position 0.1905) |
| 2026-12-26 | w2_detected_coverage (selection-level, gate B1) | n/a (detected peaks, head v2) | hit-centric (detected peaks) vs uniform | K_q = min(25, round(duration_s*2)) per rally, mean 16.8 | 20K val (5 matches, 168 rallies) | e61310a + bb2d14c | hit_coverage_detected.json (re-derived by scripts/08_w2_coverage.py; baseline 0.8227 vs uniform 0.9645; after sampler fix contact-start coverage 0.9701 vs uniform 0.9645, midpoint 0.6749 vs 0.9526, gold-anchor midpoint 0.9959) |
| 2026-12-26 | w2_gold_upper_bound (selection-level, descope ladder; 20K-only, cannot run on FBBench) | n/a (gold hits) | hit-centric (gold anchors, same allocate rule) vs uniform | K_q = min(25, round(duration_s*2), n15) per rally, mean 16.8 | 20K val (5 matches, 168 rallies) | 1948967 | hit_coverage_gold.json (scripts/08_w2_gold.py; gold anchors 0.9959 vs uniform 0.9645 against contact starts, 0.9959 vs 0.9526 against midpoints; paired +3.15 pt, 95% CI +1.71 to +4.65; higher on 23 rallies, lower on 0, equal on 145) |
| 2026-12-28 07:54 UTC | w3_agent_smoke (W3 acceptance check, plumbing only, n=20, not a comparison result) | Qwen/Qwen3-VL-8B-Instruct | agent loop: planner/observer/reflector, one JSON repair retry, K_q unique frame cap (= e06 n_frames), scored answer | 7.85 avg unique of 12.85 avg K_q | FBBench n=20 (first 20 of the 500 subset) | 49116b1 | w3_smoke_agent_arm.jsonl, w3_smoke_agent_traces.jsonl, w3_smoke_agent_arm_scores.json, w3_smoke_run.log, w3_smoke_compare.json |
| 2026-12-28 19:44 UTC | w3_agent_arm_pilot (screening pilot, n=100, first 100 of the 500 subset; full 500 arm is W4) | Qwen/Qwen3-VL-8B-Instruct | agent loop: planner/observer/reflector, one JSON repair retry, K_q unique frame cap (= e06 n_frames), scored answer | 8.68 avg unique of 15.23 avg K_q | FBBench n=100 (action 27, count 25, cognition 24, position 24) | 49116b1 + 41acdb0 | w3_pilot_agent_arm.jsonl, w3_pilot_agent_traces.jsonl, w3_pilot_agent_arm_scores.json, w3_pilot_run.log, w3_pilot_compare.json (overall 0.3700 vs e06 0.3100; action 0.2593, cognition 0.3750, count 0.4400, position 0.4167) |
| 2026-12-30 17:13 UTC | w4_uniform_cache_arm (W4 task 2 follow-up, kernel v2: uniform-K from the committed e06 frame cache, LIMIT=None) | Qwen/Qwen3-VL-8B-Instruct | e06 frame cache (2 FPS, short side 448), cap K_q (= e06 n_frames), agent harness answer path | 14.83 avg (every question at K_q) | FBBench n=500 (action 126, count 124, cognition 124, position 126) | 3158f70 | w4_uniform_cache_arm.jsonl, w4_uniform_cache_scores.json, w4_uniform_cache_run.log, w4_uniform_cache_compare.json (overall 0.3420 vs e06 0.3440, delta -0.20 pt; action 0.2778, cognition 0.5081, count 0.3952, position 0.1905; gate PASSES overall and all four domains) |
| 2026-12-30 06:20 UTC | w4_uniform_k_arm (W4 task 2 harness-equivalence check, kernel v1, LIMIT=None) | Qwen/Qwen3-VL-8B-Instruct | uniform 2 FPS frames, cap K_q (= e06 n_frames), short side 448, agent harness answer path | 14.83 avg (every question at K_q) | FBBench n=500 (action 126, count 124, cognition 124, position 126) | 244bac7 | w4_uniform_k_arm.jsonl, w4_uniform_k_scores.json, w4_uniform_run.log, w4_uniform_compare.json (overall 0.3260 vs e06 0.3440, delta -1.80 pt; action 0.2540, cognition 0.5161, count 0.3710, position 0.1667; gate: overall passes, per-domain FAILS on count, -4.03 pt) |
| 2026-12-29 19:14 UTC | w4_agent_arm (full 500-question W4 agent arm, kernel v4, LIMIT=None) | Qwen/Qwen3-VL-8B-Instruct | agent loop: planner/observer/reflector, one JSON repair retry, K_q unique frame cap (= e06 n_frames), scored answer | 8.77 avg unique of 14.83 avg K_q | FBBench n=500 (action 126, count 124, cognition 124, position 126) | 13e35bd | w4_agent_arm.jsonl, w4_agent_traces.jsonl, w4_agent_arm_scores.json, w4_run.log, w4_agent_compare.json (overall 0.3400 vs e06 0.3440; action 0.2381, cognition 0.4194, count 0.4274, position 0.2778) |
| 2026-12-30 21:18 UTC | w4_ksweep_uniform_k16 (W4 task 3 K-sweep, K=16, kernel finebadminton-w4-ksweep-uniform, LIMIT=None) | Qwen/Qwen3-VL-8B-Instruct | e06 frame cache (2 FPS, short side 448), cap K_q = min(16, e06 n_frames), agent harness answer path | 12.25 avg (every question at K_q) | FBBench n=500 (action 126, count 124, cognition 124, position 126) | 89565f2 | w4_ksweep_uniform_k16.jsonl, w4_ksweep_uniform_k16_scores.json, w4_ksweep_uniform_run.log, w4_ksweep_compare.json (overall 0.3280; action 0.2698, cognition 0.4919, count 0.3629, position 0.1905; 0 errors, 0 frame mismatches) |
| 2026-12-30 20:48 UTC | w4_ksweep_uniform_k8 (W4 task 3 K-sweep, K=8, kernel finebadminton-w4-ksweep-uniform, LIMIT=None) | Qwen/Qwen3-VL-8B-Instruct | e06 frame cache (2 FPS, short side 448), cap K_q = min(8, e06 n_frames), agent harness answer path | 7.73 avg (every question at K_q) | FBBench n=500 (action 126, count 124, cognition 124, position 126) | 89565f2 | w4_ksweep_uniform_k8.jsonl, w4_ksweep_uniform_k8_scores.json, w4_ksweep_uniform_run.log, w4_ksweep_compare.json (overall 0.3080; action 0.2460, cognition 0.4758, count 0.3306, position 0.1825; 0 errors, 0 frame mismatches) |
| 2026-12-31 06:12 UTC | w4_ksweep_agent_k8 (W4 task 3 K-sweep, K=8, kernel finebadminton-w4-ksweep-agent-k8, LIMIT=None) | Qwen/Qwen3-VL-8B-Instruct | agent loop: planner/observer/reflector, one JSON repair retry, K_q unique frame cap = min(8, e06 n_frames), scored answer | 4.77 avg unique of 7.73 avg K_q (8.93 frame touches) | FBBench n=500 (action 126, count 124, cognition 124, position 126) | 89565f2 | w4_ksweep_agent_k8.jsonl, w4_ksweep_agent_k8_traces.jsonl, w4_ksweep_agent_k8_scores.json, w4_ksweep_agent_k8_run.log, w4_ksweep_compare.json (overall 0.3360; action 0.2381, cognition 0.4274, count 0.3871, position 0.2937; 0 errors, 0 budget violations) |
| 2026-12-31 17:31 UTC | w4_ksweep_agent_k16 (W4 task 3 K-sweep, K=16, kernel finebadminton-w4-ksweep-agent-k16, LIMIT=None) | Qwen/Qwen3-VL-8B-Instruct | agent loop: planner/observer/reflector, one JSON repair retry, K_q unique frame cap = min(16, e06 n_frames), scored answer | 6.50 avg unique of 12.25 avg K_q (11.73 frame touches) | FBBench n=500 (action 126, count 124, cognition 124, position 126) | 89565f2 | w4_ksweep_agent_k16.jsonl, w4_ksweep_agent_k16_traces.jsonl, w4_ksweep_agent_k16_scores.json, w4_ksweep_agent_k16_run.log, w4_ksweep_compare.json (overall 0.3420; action 0.2460, cognition 0.4355, count 0.4113, position 0.2778; 0 errors, 0 budget violations, 0 unparsed; input 7,805 / visual 5,111 tokens; rounds mean 2.658; 10 parse failures of 3,987 JSON calls, 4 unrepaired) |
| 2027-01-02 08:16–08:55 UTC | w5_faithfulness (W5 task 1, text-level necessity replay on 150 stratified W4 traces, kernel v1 finebadminton-w5-faithfulness) | Qwen/Qwen3-VL-8B-Instruct | replay of scored answer step with trace evidence lines and unique frames; conditions reprompt (floor), cited deletion, random-matched deletion, length-matched filler | exact frame replay 150/150 (0 errors, 0 prompt mismatches) | FBBench n=150 (action 39, count 37, cognition 37, position 37; 53 with cited items) | e536592 | w5_faithfulness_rows.jsonl, w5_faithfulness_summary.json, w5_faithfulness_report.json, w5_faithfulness_run.log (all 150: flip rate reprompt 0.00, cited 0.1933 (29), random_matched 0.0333 (5), filler 0.2000 (30); cited subset n=53: reprompt 0.00, cited 0.5472 (29), random_matched 0.0943 (5), filler 0.5660 (30); gap cited − random: all +16.00 pt (95% CI 10.00 to 22.67), cited subset +45.28 pt (95% CI 30.19 to 60.38); by domain (all, cited / random): action 0.2051 / 0.0256, cognition 0.0541 / 0.0000, count 0.1892 / 0.0000, position 0.3243 / 0.1081) |

**2026-12-31 W4 task 3 K-sweep protocol note (all three paired points):**
Sweep point K fixes the per-question frame budget at K_q(K) = min(K, e06 n_frames):
the e06 count is the uniform baseline's own frame count; on short clips with
fewer than K uniform 2 FPS frames both arms get that count (rule 4 equal frame
budget). Uniform-K at K = 8, 16 runs from the committed e06 frame cache (same
harness path as `w4_uniform_cache_arm`, `--frames-source cache --k K`).
Agent-K at K = 8, 16 runs on the dense native-fps decode pool (same code as
`w4_agent_arm`, `--k K`). The K = 25 point reuses `w4_agent_arm.jsonl` and
`w4_uniform_cache_arm.jsonl` (at K = 25, K_q(K) = e06 n_frames). K_q means:
K = 8: 7.73 (K_q = 8 on 440 of 500 questions, 60 clips are shorter), K = 16:
12.25 (K_q = 16 on 205 of 500), K = 25: 14.83 (K_q = e06 n_frames on all).
Paired report: `scripts/09_w4_ksweep_report.py` -> `w4_ksweep_compare.json`;
paired by qid, McNemar exact, bootstrap 95% CI. For K = 8: uniform 0.3080 vs
agent 0.3360 (delta +2.80 pt, 95% CI -1.8 to +7.4, b_u=57, c_a=71, p=0.2504);
per domain: action 0.2460 vs 0.2381 (-0.79 pt, p=1.0000), cognition 0.4758 vs
0.4274 (-4.84 pt, p=0.3075), count 0.3306 vs 0.3871 (+5.65 pt, p=0.3604),
position 0.1825 vs 0.2937 (+11.11 pt, p=0.0243). K = 8 tokens (mean): agent
6,399 input / 3,725 visual vs uniform 1,556 input / 1,365 visual. For K = 16:
uniform 0.3280 vs agent 0.3420 (delta +1.40 pt, 95% CI -3.2 to +5.8,
b_u=62, c_a=69, p=0.6003); per domain: action 0.2698 vs 0.2460 (-2.38 pt,
p=0.7111), cognition 0.4919 vs 0.4355 (-5.65 pt, p=0.2295), count 0.3629 vs
0.4113 (+4.84 pt, p=0.4514), position 0.1905 vs 0.2778 (+8.73 pt, p=0.0801).
K = 16 frames: agent 6.50 unique (11.73 touches) of 12.25 K_q; uniform 12.25.
Tokens: agent 7,805 input / 5,111 visual vs uniform 2,410 / 2,199. For K = 25:
uniform 0.3420 vs agent 0.3400 (delta -0.20 pt, 95% CI -4.6 to +4.2,
b_u=62, c_a=61, p=1.0000); per domain: action 0.2778 vs 0.2381 (-3.97 pt,
p=0.4731), cognition 0.5081 vs 0.4194 (-8.87 pt, p=0.0433), count 0.3952 vs
0.4274 (+3.23 pt, p=0.6076), position 0.1905 vs 0.2778 (+8.73 pt, p=0.0801).
K = 25 frames: agent 8.77 unique (14.13 touches) of 14.83 K_q; uniform 14.83.
Tokens: agent 8,491 input / 5,788 visual vs uniform 2,928 / 2,705. At every K:
500 matched rows, 0 budget mismatches, 0 agent budget violations, 0 uniform
frame mismatches, 0 errors, 0 unparsed.

**2026-12-26 W2 gate B1 accuracy note (500 FBBench questions, paired by qid, fixed sampler, kernel v19):**
hit-centric arm vs uniform e06 on the same questions and same K_q per question
(0 frame mismatches, 0 unparsed). Overall 0.3220 vs 0.3440
(delta -0.0220), paired McNemar b=20 (arm wins), c=31 (uniform wins), exact
p=0.1608. Per domain: action 0.2540 vs 0.2778 (b=7, c=10, p=0.6291),
cognition 0.5000 vs 0.5000 (b=6, c=6, p=1.0), count 0.3548 vs 0.4113
(b=2, c=9, p=0.0654), position 0.1825 vs 0.1905 (b=5, c=6, p=1.0).
Gate B1 accuracy level is not met; hit-centric is not better than uniform. The
stale pre-fix arm (kernel v18) was 0.3260 overall, so the fix changed the
result by -0.0040. With the 0.25 threshold the detector finds more peaks
(mean 32.4 per question, old 22.8), and count is lower than uniform. Detector
manifest: 0 errors, val frame AP 0.5518, peak recall 0.9901 / precision 0.9688
within 0.4 s, hit-count diagnostic Pearson 0.9096 on 42 questions (mean 11.357
detected peaks vs 8.048 gold). Source rows: `hit_centric_arm.jsonl`,
`hit_centric_detector_outputs.jsonl` and the matching
e06_full_Qwen3-VL-8B-Instruct.jsonl rows.

**2026-12-26 W2 gate B1 selection note (20K val, 168 rallies, same K_q per rally, mean K_q 16.8):**
hit coverage = fraction of gold hits with a selected frame within 0.25 s.
Before the sampler fix (commit e61310a): detected-peak hit-centric 0.8227 vs
uniform 0.9645 against hit contacts (interval start), 0.6475 vs 0.9526 against
hit interval midpoints; uniform higher on 129 rallies, hit-centric on 10.
Cause: integer peaks were read as seconds and clamped to the end of the rally,
and the K//2 anchor cap dropped 305 of 1615 hits as anchors.
After the fix (commit bb2d14c): hit-centric 0.9701 vs uniform 0.9645 against hit
contacts, 0.6749 vs 0.9526 against midpoints, gold anchors (midpoints) 0.9959.
Higher on 20 rallies, lower on 25, equal on 123; paired mean difference
+0.57 pt (95% CI +-1.65 pt). Gate B1 selection level passes on the point
estimate, with a small margin. The accuracy-level arm was then re-run with the
fixed sampler (kernel v19, commit a650d2c); see the accuracy note above. The earlier gold check
(hit 0.9633 vs uniform 0.9384) used K = min(25, n) and native-frame dense
indices, so it is not the same setting.

**2026-12-28 W3 agent smoke note (20 FBBench questions, kernel v2, commit 49116b1, plumbing only, not a comparison result):**
The real Qwen3-VL-8B planner/observer/reflector loop ran end to end on the
first 20 questions of the 500-question subset. 20/20 traces, 0 uncaught
errors, 0 budget violations, 0 frame mismatches between K_q and e06 n_frames,
0 unparsed answers. JSON parse failures: 1 of 162 primary JSON calls (0.62%),
fixed by the one repair retry (0 unrepaired); the first smoke (kernel v1,
5f61594) failed this check at 21/159 (13.2%), mainly observer replies wrapped
in prose, fixed in 49116b1. Observations: mean 2.7 rounds (3 rounds: 17, 1
round: 3); planner chose high resolution 37/54 rounds, crop player 39, full 13,
rear 2; 49 of 67 evidence spans (73%) were clamped to the shown-frame range and
flagged (`span_clamped_to_shown_range`), with `reported_span` stored. Frames:
7.85 unique shown vs 12.85 K_q; frame touches 13.7; answer re-show 7.85
frames. Tokens per question: 8,550 input (5,798 visual) vs e06 2,529 input
(2,328 visual) on the same 20. Wall-clock mean 84.8 s/question (median 79.4,
first question includes model load). Accuracy on the 20: agent 0.4500 vs e06
0.5000 (b=4, c=3, exact McNemar p=1.0; CI too wide to use as a result).
Per domain: action 0.1667 vs 0.5000, cognition 0.7500 vs 0.7500, count
0.7500 vs 0.7500, position 0.3333 vs 0.1667. Source rows:
`w3_smoke_agent_arm.jsonl`, `w3_smoke_agent_traces.jsonl`,
`w3_smoke_compare.json`.

**2026-12-28 W3 agent pilot note (100 FBBench questions, kernel v3, commits 49116b1 + 41acdb0, screening pilot):**
The real Qwen3-VL-8B agent loop ran on the first 100 questions of the same
deterministic 500-question subset (action 27, count 25, cognition 24,
position 24), each capped at its own K_q = e06 n_frames. 100/100 traces,
0 uncaught errors, 0 budget violations, 0 frame mismatches, 0 unparsed.
JSON parse failures: 2 of 777 primary JSON calls (0.26%), both fixed by the
one repair retry (0 unrepaired).

Accuracy vs uniform e06 on the same 100 questions: overall 0.3700 vs 0.3100
(+6.0 pt, 95% CI -5.0 to +17.0, McNemar b=14 uniform-only correct, c=20
agent-only correct, exact p=0.3915). Per domain: action 0.2593 vs 0.2593
(n=27, b=4, c=4, p=1.0), cognition 0.3750 vs 0.5000 (n=24, b=4, c=1,
p=0.3750), count 0.4400 vs 0.2800 (n=25, b=4, c=8, p=0.3877), position
0.4167 vs 0.2083 (n=24, b=2, c=7, p=0.1797). The intervals are wide, so this
pilot is screening only; the 500-question arm stays in W4.

Cost: mean 8,323 input tokens (5,686 visual) vs e06 3,003 input (2,779
visual) on the same 100. Frames: 8.68 unique shown of 15.23 K_q, 14.04 frame
touches, 8.68 answer re-show frames. Rounds mean 2.59 (1 round: 15, 2: 11,
3: 74). Planner chose high resolution 146/259 rounds, crop player 146, full
99, rear 14. Wall-clock 77.1 s/question (median 75.7, max 219.4 includes
model load); kernel run 17:34:55 to 19:43:50 UTC (2 h 9 min). Source rows:
`w3_pilot_agent_arm.jsonl`, `w3_pilot_agent_traces.jsonl`,
`w3_pilot_compare.json`, `w3_pilot_run.log`.

**2026-12-30 W4 uniform-K cache note (500 FBBench questions, kernel v2, commit 3158f70, follow-up to the Count miss):**
The first uniform-K run (row `w4_uniform_k_arm`, fresh native-fps decode)
missed the per-domain gate on Count (-4.03 pt). This run repeats the same
uniform-K arm on the exact JPEGs e06 saw: the committed frame cache
`gourilakshmi05/finebadminton-frame-cache` (2 FPS, short side 448), each clip
capped at K_q = e06 n_frames with the same uniform pick as
`backend.load_frames`. Same agent harness answer step (`answer_prompt` with no
evidence, `short_side=448`, `crop="full"`, explicit timestamps, log-prob
letter scoring). 500/500 rows, 0 errors, 0 unparsed, 0 budget violations,
0 frame mismatches (mean 14.834 frames; mean 2,928.118 input and 2,704.8
visual tokens, identical to e06).

Accuracy vs uniform e06 on the same 500 questions: overall 0.3420 vs 0.3440
(delta -0.20 pt, 95% CI -1.0 to +0.4, McNemar b=2 uniform-only correct, c=1
uniform-K-only correct, exact p=1.0). Per domain: action 0.2778 vs 0.2778
(n=126, delta 0.0 pt, b=0, c=0, p=1.0), cognition 0.5081 vs 0.5000 (n=124,
delta +0.81 pt, b=0, c=1, p=1.0), count 0.3952 vs 0.4113 (n=124, delta
-1.61 pt, b=2, c=0, p=0.5), position 0.1905 vs 0.1905 (n=126, delta 0.0 pt,
b=0, c=0, p=1.0).

Gate check (PLAN_REVIEW3 W4 task 2: within +-2 pts overall, +-3 pts per
domain): overall passes (-0.20 pt); all four domains pass (largest |delta|
1.61 pt on count). The gate passes. Only 3 of 500 predictions differ from
e06. The earlier Count gap was caused by the fresh decode/resize path
(native-fps decode, re-encode at quality 88, resize 720 -> 448), not by the
harness answer step.

Cost: mean 14.834 frames shown of 14.834 K_q (= e06 14.834); mean 2,928.118
input tokens and 2,704.8 visual tokens, identical to e06 on the same 500.
Wall-clock 4.13 s/question; kernel ran 16:37:13 to 17:13:46 UTC on 30 Dec
(36.5 min; queue wait 15:58 to 16:36 UTC). Source rows:
`w4_uniform_cache_arm.jsonl`, `w4_uniform_cache_scores.json`,
`w4_uniform_cache_run.log`, `w4_uniform_cache_compare.json`.

**2026-12-30 W4 uniform-K note (500 FBBench questions, kernel v1, commit 244bac7, harness-equivalence check):**
Uniform 2 FPS frames (same sampling rule as `scripts/extract_frames.py`, step =
round(native_fps / 2), uniform pick when above the cap) were drawn from the
same native-fps candidate pool as the W3/W4 agent arm and capped at K_q = e06
n_frames per question. They went through the agent harness's scored answer
step only (`answer_prompt` with no evidence, `short_side=448`, `crop="full"`,
explicit timestamps, log-prob letter scoring; one round, 0 JSON calls).
500/500 rows, 0 errors, 0 unparsed, 0 budget violations, 0 frame mismatches
between n_frames and K_q or between K_q and e06 n_frames.

Accuracy vs uniform e06 on the same 500 questions: overall 0.3260 vs 0.3440
(delta -1.80 pt, 95% CI -3.8 to +0.2, McNemar b=17 uniform-only correct, c=8
uniform-K-only correct, exact p=0.1078). Per domain: action 0.2540 vs 0.2778
(n=126, delta -2.38 pt, b=4, c=1, p=0.3750), cognition 0.5161 vs 0.5000
(n=124, delta +1.61 pt, b=1, c=3, p=0.6250), count 0.3710 vs 0.4113 (n=124,
delta -4.03 pt, b=6, c=1, p=0.1250), position 0.1667 vs 0.1905 (n=126,
delta -2.38 pt, b=6, c=3, p=0.5078).

Gate check (PLAN_REVIEW3 W4 task 2: within +-2 pts overall, +-3 pts per
domain): overall passes (-1.80 pt); action, cognition and position pass; count
fails (-4.03 pt). The gate is not met as a whole.

Cost: mean 14.834 frames shown of 14.834 K_q (= e06 14.834); mean 2,928.106
input tokens and 2,704.8 visual tokens, identical to e06 on the same 500
(2,928.062 input, 2,704.8 visual). Wall-clock 8.15 s/question; kernel run
05:09:55 to 06:20:00 UTC on 30 Dec (1 h 10 min). Source rows:
`w4_uniform_k_arm.jsonl`, `w4_uniform_k_scores.json`, `w4_uniform_run.log`,
`w4_uniform_compare.json`.

**2026-12-29 W4 agent arm note (500 FBBench questions, kernel v4, commit 13e35bd, full agent arm):**
The real Qwen3-VL-8B agent loop ran on all 500 questions of the same
deterministic subset (action 126, count 124, cognition 124, position 126),
each capped at its own K_q = e06 n_frames. 500/500 rows and traces, 0 uncaught
errors, 0 budget violations, 0 frame mismatches between K_q and e06 n_frames,
0 unparsed answers. JSON parse failures: 9 of 3,984 primary JSON calls (0.23%),
7 fixed by the one repair retry, 2 unrepaired.

Accuracy vs uniform e06 on the same 500 questions: overall 0.3400 vs 0.3440
(delta -0.4 pt, 95% CI -5.0 to +4.0, McNemar b=63 uniform-only correct, c=61
agent-only correct, exact p=0.9285). Per domain: action 0.2381 vs 0.2778
(n=126, b=18, c=13, p=0.4731), cognition 0.4194 vs 0.5000 (n=124, b=17, c=7,
p=0.0639), count 0.4274 vs 0.4113 (n=124, b=17, c=19, p=0.8679), position
0.2778 vs 0.1905 (n=126, b=11, c=22, p=0.0801).

Cost: mean 8,491 input tokens (5,788 visual) vs e06 2,928 input (2,705 visual)
on the same 500. Frames: 8.77 unique shown of 14.83 K_q, 14.13 frame touches,
8.77 answer re-show frames. Rounds mean 2.66 (1 round: 57, 2: 58, 3: 385).
Planner chose high resolution 745/1,328 rounds, crop player 716, full 519,
rear 70, net 23. Wall-clock 78.3 s/question (median 75.2, max 226.1); kernel
run 08:19:16 to 19:14:13 UTC on 29 Dec (10 h 55 min). Source rows:
`w4_agent_arm.jsonl`, `w4_agent_traces.jsonl`, `w4_agent_arm_scores.json`,
`w4_run.log`, `w4_agent_compare.json`.

**2026-12-28 W3 protocol note (dated change, recorded before the comparison arm):**
The agent's candidate pool is decoded from the clip at native fps, capped at
POOL_MAX = 300 frames per clip and short side 720, outside kernel output, and
deleted after each question (K_q <= 25, so the cap is >= 12x K_q). Per-round
frame budget is ceil(K_q / 2); round 2+ gets the remaining unique budget; the
hard cap is K_q unique frames across all rounds. `frame_touches` counts
observation-round frames only; the answer re-show is counted in
`answer_frames`. The planner prompt states that the budget is shared across
rounds. No change to the twelve rules.

## Dataset revisions

Record the exact HuggingFace revision hashes so results stay reproducible.

- `Moujuruo/Finebadminton-20K` @ `72cae601e08c83ee8ec7e19f8fd7850e9158af7d` (annotations only, checked 2026-10-12)
- `Moujuruo/FineBadmintonBenchmark` @ `ff86093a51efdf9a243a0635704952d404e99e52` (checked 2026-10-11)
