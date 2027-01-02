# Plan to Review 3 — the headline result

**Written:** Tue 8 Dec 2026 · **Review 3:** mid-Jan 2027
**Proposed freeze:** Wed 13 Jan · **Proposed review:** Fri 15 Jan — pin the real date with the guide and update this line.
**Plan window:** 8 Dec → 15 Jan, six working blocks. Sprint B's nine effective weeks were budgeted before exams and the winter break; this plan front-loads the risky work and assumes W3 is low-availability.

Read with: `CLAUDE.md` (the twelve rules), `docs/NOVELTY.md` (the claims),
`docs/ROADMAP.md` §Sprint B (the original blocks this plan replaces).
This document supersedes the Sprint B sections for *execution*; the claims,
the rules and the descope philosophy are unchanged.

---

## 0 · Where we actually stand

Review 2 shipped. What it bought us is a measured baseline and working
plumbing — not a result. Everything that Review 3 needs from Sprint B is still
a stub.

| Have | Proof | Use to Review 3 |
|---|---|---|
| Uniform 2 FPS baseline, all 2,413 questions, per domain | `e06` — Count 40.7 · Action 24.5 · Position 20.2 · Cognition 48.5, overall 33.7% (`STATUS.md`) | The row every arm is compared against |
| Backbone and resolution frozen: Qwen3-VL-8B, 448 | `e03`, `e05` | Do not re-open this |
| Real loop plumbing: planner / observer / reflector, traces, citations | `src/bavlm/agent/`, 50 tests | Needs a budget cap and a scored answer step |
| Faithfulness metric module | `src/bavlm/eval/faithfulness.py` | Needs extension, not a rewrite |
| Hit-centric sampler | `src/bavlm/sampling/hit_centric.py` **raises NotImplementedError** | The gate for everything |
| Agent / baseline / faithfulness runners | `scripts/0{2,3,4}_*.py` all stubs | W1–W4 |
| Dense frames for all clips | only a 10-clip, 15 fps demo cache | Prerequisite for any selection claim |

### Three facts about our clips that decide the protocol

Computed today from the release and from `e06`'s own frame counts:

- **2,413 clips, one per question, ≈7.0 s mean, ≈4.7 h of video in total.**
  (The `duration` field in the JSONs is a bucket — `short` / `mid` / `long` —
  not seconds. Never build a budget from it. The only reliable per-question
  length is the number of frames the cache wrote.)
- **At 2 FPS the 25-frame cap binds on 410 of 2,413 clips (17%); the mean is
  14.0 frames.** On the other 83% the uniform baseline already samples the
  whole clip. So the baseline is not "missing the second half of the rally" —
  it is sampling every 0.5 s and stepping over contacts that last 0.12–0.32 s.
  **The only headroom is density at the right moment, and that cannot be
  tested without a denser candidate pool than 2 FPS.**
- **The benchmark release is still MCQ-only.** Verified against the HF API:
  12 annotation files, 2,413 rows, `video_002414.mp4` → 404, no free-form
  column anywhere. Rule 12 (ROUGE + BERTScore) is unreachable this cycle.
  Plan Review 4 without it; if the authors publish the 150 open-ended items,
  that is a bonus, not a dependency.

### Repo debt to clear before it costs a run

`demo_clips/` is **877 tracked files, 73 MB** on `amal` and therefore on
`main`. It was the right call for Review 2's offline fallback and is now dead
weight in every clone and every Kaggle sync. Task 0 below.

---

## 1 · The two claims, restated as falsifiable predictions

### C1 — query-conditioned observation beats a query-agnostic selector at the same frame budget

| Prediction | What confirms it | What falsifies it |
|---|---|---|
| **H1a** Count and Cognition improve | ≥ +5 pts on each, CI excluding 0 | < +2 pts on both |
| **H1b** Action is at parity | within ±3 pts of hit-centric | hit-centric wins by > 5 pts |
| **H1c** It is allocation, not one lucky budget point | the ordering holds at K ∈ {8, 16, 25} | the gain vanishes when K changes |

The per-domain shape *is* the argument. A single overall number cannot
distinguish "chose better" from "saw more".

### C2 — the cited evidence is what drove the answer

| Prediction | What confirms it | What falsifies it |
|---|---|---|
| **H2a** Cited evidence is load-bearing | flip(cited) − flip(random) > 0, CI excluding 0 | gap ≈ 0 |
| **H2b** It is not a decoding artefact | gap survives a length-matched filler control and a measured re-prompt floor | gap ≤ floor |

A near-zero gap is a finding, not a failure — it is the honest headline if
that is what the data says, and it generalises past badminton.

---

## 2 · The protocol, frozen before the first GPU run

Everything here goes into `docs/PROTOCOL_REVIEW3.md` (one page, committed
before W2) so the numbers can be re-derived by someone who was not in the room.

### P1 · The budget is per question, and it is the baseline's own number

```
K_q := n_frames recorded for that question in e06 (2 FPS, cap 25)
```

Every arm is capped at **K_q frames for that question**, summed over every
round and every re-look:

```
sum_r | F_r \ S_{r-1} |  <=  K_q        (unique frames, hard cap)
frame_touches = sum_r | F_r |           (re-looks counted again, reported)
```

The claim we get to make is the *strong* one: **no more frames than the
baseline, better answers.** If the agent uses fewer than K_q we report the
mean and the distribution, and we add a topped-up variant (agent run, then
filled to exactly K_q with evenly spaced unused frames) only as a sensitivity
check. For the K-sweep in P3, K is fixed and both arms get exactly K.

Why per question: average equality hides the individual questions where one
arm got 22 and the other 40. Per-question equality is auditable from the
trace. Why not "25 for everyone": it would silently give the agent more frames
than the baseline on 83% of questions, which is exactly the confound rule 4
exists to prevent.

### P2 · Five arms, one harness, same prompt, same decoder, same candidate pool

| Arm | What it is | Role |
|---|---|---|
| **uniform-K** | re-run inside the new harness, must match `e06` within ±2 pts overall | the control, and the harness-equivalence check |
| **random-K** | K frames chosen uniformly at random (seeded) | the negative control that makes "chosen" mean something |
| **hit-centric-K** | our reproduction of FineBadminton §5 (rule 7) | the query-agnostic learned selector |
| **agent-K** | the loop, capped at K_q | the contribution |
| **agent-unlimited** | the loop with no total cap | diagnostic only, never in the headline table |

Comparing against published numbers is not allowed: two harnesses running the
same published rules differ by 0.07–3.74 pts in the literature. The
harness-equivalence check (uniform-K vs `e06`) is what earns the right to use
`e06` as the full-size control row.

### P3 · Dense candidate pool: decode once per clip, native fps

Each clip is decoded at its own fps (the release has both 25 and 30 fps
sources; never hard-code either) into a temporary directory on first use
(≈210 JPEGs for a 7 s clip, ≈0.3 s), reused, then evicted. No 13 GB cache
upload; exact timestamps; every arm draws from the same superset.

Validate in W1 on the 11 cached demo clips (866 frames): the 2 FPS frames drawn from the dense
pool must equal the committed cache frames (or differ only by the same
downscale), and the `{index:03d}_{ms:07d}.jpg` contract must hold, because
`observer._frame_time` and `frames_fps` both read it.

Fallback if decoding proves slow or non-deterministic on Kaggle: publish a
15 fps cache as a private dataset (≈253k frames, ≈13 GB at 55 KB/frame —
measure 20 clips before committing).

### P4 · The answer is scored, never parsed

Split the reflector's two jobs:

- **REFLECT** — sufficient? confidence? what is missing? (drives the re-plan)
- **ANSWER** — given the question, the options and the evidence, score the
  four letters with `choices="ABCD"` (`HFBackend` log-prob path).

Two reasons. Hand-parsing free text is on the trap list; and if the reflector
both answers and reports confidence, its confidence is a confidence *about its
own answer*, which makes the calibration analysis in C2 circular. With the
split, confidence is a judgement about the evidence and can be calibrated
against correctness honestly.

Mock behaviour stays as-is so `scripts/05_loop_demo.py` and its committed
artifacts keep working; the demo is Review 2's evidence, not ours.

### P5 · Determinism, and the floor under it

temperature 0, fixed seed, greedy decoding (rule 9). Then measure the floor:
re-run the agent unchanged on the same 50 questions and record how often the
answer still changes. Every faithfulness number is reported next to that
floor. A flip rate at or below the floor is not evidence of anything — this is
the "answer change rate" critique, and it is cheap to answer.

### P6 · Faithfulness: four outcomes, two controls, one unit

For each intervention (delete cited / delete random-matched / delete all /
filler / reprompt / cited-only), code the outcome **four ways**:

| same | different answer | abstain | malformed |
|---|---|---|---|

**Abstention is reported separately and never counted as a flip.** Otherwise a
model that says "I can't tell" scores as maximally evidence-dependent while a
hallucinating one scores as independent — a perverse incentive.

- Primary unit: one evidence item. Secondary: a span-overlapping cluster
  (redundant evidence hides necessity under single deletion).
- Controls: random deletion of the same count *and* the same text length, plus
  a length-matched content-free filler.
- Baselines that stop us fooling ourselves: **choices-only** accuracy (can the
  question be answered from the options alone?) and **closed-book** accuracy
  (no frames, no evidence). MCQ questions are often solvable from the options —
  if ours are, deletion flips will be rare for reasons unrelated to citations.

### P7 · Statistics

Paired McNemar per domain, paired bootstrap CIs (2,000 resamples), and a
stated minimum detectable effect for the n we actually ran. At n = 500 a
domain has n ≈ 125 and a CI near ±8 pts, so a 3-pt domain gain is not
certifiable at screening scale. Consequence: **500-question runs are labelled
screening**, and the Review 3 headline is the full 2,413 (or ≥ 1,200
stratified if quota forces it).

---

## 3 · The work, block by block

### W1 · 8–14 Dec — protocol and harness, no new science

| # | Task | Owner | Acceptance |
|---|---|---|---|
| 0 | Untrack `demo_clips/`, gitignore it, keep `--fetch` as the regeneration path | D1 | fresh clone loses 73 MB; tests green; `05_loop_demo.py --fetch` still works |
| 1 | `docs/PROTOCOL_REVIEW3.md` — §2 above, with the exact commands and the K_q derivation | D4 | committed before any GPU run |
| 2 | `src/bavlm/data/frames.py`: dense pool, native fps, LRU eviction | D1 | the 11 cached demo clips reproduce the 2 FPS cache frames and timestamps |
| 3 | `src/bavlm/eval/metrics.py`: accuracy, McNemar, bootstrap CI, Brier, ECE | D4 | unit-tested against hand-computed values |
| 4 | `AgentLoop(budget_total=...)`, `frame_touches`, `answer_mode="scored"` | D3 | budget test fails if any trace exceeds K_q; every round records new vs touched |
| 5 | `scripts/03_run_agent.py --mock oracle\|random` | D3 | **oracle 100.0% on all 2,413, random 20–30%, refuse 0%** |

**Gate W1** — `pytest` green; the agent harness passes the oracle/random check
(the same check that caught every scoring bug so far, now applied to the loop
rather than the single-shot path); the dense pool agrees with the committed
cache.

### W2 · 15–21 Dec — reproduce the hit-centric baseline (gate B1)

The published module is **VideoMAE features → attention pooling → transformer
temporal encoder → per-frame hit probability**. Hit frames are the anchors;
they partition the clip into M−1 inter-hit segments; each segment contributes
some query frames. The paper's own report adds frames when the sampler yields
too few, to match the uniform baseline — we do the same (P1).

What the paper does **not** specify, and we must decide and state: the
target convention, peak-picking, how many query frames per segment, and the
encoder's depth. Our choices:

- **Target.** The 20K hit intervals tile each rally back to back, so the
  contact is the interval start. Contact := first feature step of the hit
  interval. Soft label: a triangle, 1.0 at the contact step and 0 at ±0.4 s
  (earlier midpoint convention replaced: it put the peak half a shot segment
  away from the contact and gave no usable frame AP).
- **Peak-picking.** Local maxima with min distance 0.3 s, probability ≥ 0.25.
  The threshold was chosen on train-split coverage, not on the val gate check:
  train coverage is 0.9731 at 0.5, 0.9757 at 0.4, 0.9781 at 0.3, 0.9790 at
  0.25, 0.9796 at 0.2 (uniform 0.9553), so the gain flattens at 0.25.
- **Allocation.** Every anchor (peak), up to K, plus (K − M) query frames
  distributed across the M−1 segments proportional to segment length, at least
  one each. If the sampler still yields fewer than K, top up evenly from unused
  frames. (The earlier cap M ≤ K//2 dropped 305 of 1615 val hits as anchors and
  lost coverage against uniform; see the gate outcome below.)
- **Detector.** VideoMAE-B/16 features at 15 fps (stride 2) on the 45 train
  matches, cached once; head trained on the 5 val match only for early stop.
  Features pool the 196 spatial tokens of every 2-frame tubelet group (a
  0.13 s step), not the whole 16-frame clip; the clip mean erased the temporal
  signal (within-rally std 0.007 against 0.015). Features are standardized
  with train-split stats and centered per rally.
- **Head (head version 2).** A residual 1-D conv encoder (3 layers, hidden
  256, kernel 5) replaced the transformer encoder (head version 1). The
  transformer did not fit the 1289 train rallies (train loss stayed near 0.65)
  and gave val frame AP 0.1674. The conv head gives val frame AP **0.5518**
  (base 0.137), peak recall 0.9901 and precision 0.9688 within 0.4 s (peak
  threshold 0.5; the sampler now uses 0.25), median peak error 0.0 s.

Tasks:

| # | Task | Owner | Acceptance |
|---|---|---|---|
| 1 | `sampling/hit_centric.py` sampler, driven by **gold** intervals from 20K | D2 | on 20K val, hit coverage at K beats uniform at the same K |
| 2 | Feature extraction (20K + FBBench clips) as a Kaggle kernel | D1 | one pass, cached features, revision recorded |
| 3 | Train the hit head on 45 matches, validate on 5 | D2 | frame AP and localization within ±0.4 s reported |
| 4 | Run the detector on FBBench clips | D2 | 0 decode errors; detected peaks correlate with gold hit counts on the 200 hitting-count questions (diagnostic only) |
| 5 | 500-question hit-centric arm | D4 | exactly K_q frames per question, traces written |

**Gate B1** — two levels, and this is the important design choice:

1. **Selection level (cheap, no VLM):** on 20K val, hit coverage (fraction of
   annotated hits with a selected frame within ±0.25 s) is higher than uniform
   at equal K. This isolates the sampler from the model.
2. **Accuracy level:** on 500 FBBench questions, hit-centric beats uniform on
   Action at equal K_q, paired McNemar p < 0.10.

If coverage wins and accuracy does not, the sampler is fine and the VLM is the
bottleneck — say so and keep the baseline. If coverage loses, the reproduction
is wrong: fix it before comparing anything to it. Never quote the paper's
42.06% as our baseline (rule 7).

**Gate B1 outcome (26 Dec).**

- Selection level, first run (detected peaks, head version 2, 168 val rallies,
  same K_q per rally, mean K_q 16.8, `scripts/08_w2_coverage.py`,
  `results/hit_coverage_detected.json`): hit-centric coverage **0.8227**
  against hit contacts and **0.6475** against hit interval midpoints, against
  uniform **0.9645** / **0.9526** (±0.25 s). Uniform higher on 129 rallies.
- Cause, found by tracing the selection: (1) `_normalize_interval` guessed that
  any interval that fits in the rally duration was in seconds; integer step
  peaks in the first half of a rally were multiplied by fps and clamped to the
  end of the clip, so anchors landed far from the hits; (2) the M ≤ K // 2
  anchor cap dropped 305 of 1615 val hits as anchors. The detector itself was
  not the limit (peak recall 0.9901 within 0.4 s, 54 hits have no peak within
  ±0.25 s).
- Fix: integer intervals are frame indices (never seconds); anchors are kept   up to K (no cap); peak threshold 0.25 instead of 0.5 so weaker peaks use the
  leftover budget before context frames (chosen on train-split coverage, see
  the peak-picking bullet); the arm and the coverage check now map peaks to
  target frames and call `allocate` directly.
- Selection level, after the fix: hit-centric **0.9701** against contacts vs
  uniform **0.9645** (midpoint convention 0.6749 vs 0.9526; gold anchors at
  midpoints 0.9959). Hit-centric is higher on 20 rallies, lower on 25, equal on
  123; paired mean difference +0.57 pt (95% CI ±1.65 pt). The selection level
  passes on the point estimate, but the margin is small because uniform at 2 FPS
  is already near the ceiling at ±0.25 s and the head localises about 3.3 % of
  hits 0.3–0.4 s off. The earlier gold check (hit 0.9633 vs uniform 0.9384)
  used K = min(25, n) and native frames, so it is a different setting.
- Accuracy level (kernel v19, fixed sampler, peak threshold 0.25,
  `results/hit_centric_arm.jsonl` vs e06 on the same 500 qids, commit a650d2c):
  overall **0.3220** vs **0.3440** (delta -0.0220, paired McNemar b=20 / c=31,
  exact p=0.1608). Per domain: Action 0.2540 vs 0.2778 (b=7 / c=10,
  p=0.6291), Cognition 0.5000 vs 0.5000 (b=6 / c=6, p=1.0), Count 0.3548 vs
  0.4113 (b=2 / c=9, p=0.0654), Position 0.1825 vs 0.1905 (b=5 / c=6,
  p=1.0). 0 frame mismatches, 0 unparsed. Detector: 0 errors, mean 32.4
  peaks per question (old 22.8 at threshold 0.5), hit-count diagnostic
  Pearson 0.9096 on 42 questions. The accuracy level of gate B1 is not met.
  The earlier arm (kernel v18, pre-fix) was 0.3260 overall; do not use it.
  With the fixed sampler and peak threshold 0.25, hit-centric is still not
  better than uniform on Action, and it is lower on Count. The peak threshold
  stays at 0.25: it was chosen on train-split coverage, where the gain
  flattens at 0.25, and the val gate check does not support a change.
- Next step (descope ladder, applied 26 Dec; the detector was not validated
  by 22 Dec, and Gate B1 says the coverage win with no accuracy win points to
  the VLM, not the sampler): stop tuning the hit-centric arm and keep uniform
  2 FPS e06 as the baseline. Report this fixed-sampler arm as measured and
  not better than uniform. Run the 20K gold-hit variant as a **20K-only upper
  bound** (coverage 0.9959 at midpoints already measured), and compare the
  agent against **uniform on FBBench**. State in the deck that the
  hit-centric arm is not validated as a baseline. Do not swap in a motion
  heuristic and call it their baseline.

Estimated cost, to be validated in the first hour: feature pass 1–2 h T4,
head training minutes, 500-question inference ≈1.5 h.

### W3 · 22–28 Dec — the agent on the real model

Low-availability week if exams land here; everything is code and queue, nobody
watches a GPU.

| # | Task | Owner | Acceptance |
|---|---|---|---|
| 1 | Real planner/reflector JSON on Qwen3-VL, one deterministic repair retry | D3 | parse-failure rate is logged and < 10% on 20 questions |
| 2 | Observer honours `resolution` / `crop`; per-frame `<t seconds>` markers passed explicitly; model-reported spans clamped to shown frames and flagged when out of range | D3 | a span pointing at a frame never shown is visible in the trace |
| 3 | 20-question end-to-end smoke on Kaggle | D2 | 0 uncaught errors, tokens and frames logged per call, no trace over K_q |

Why the timestamp work: at 2 FPS the model's own time markers are ~1 s apart,
and evidence spans feed both the re-plan and the citations. A citation that
points at 1.26–1.66 s must be checkable. Pass the true timestamps; do not let
the processor fall back to its default fps.

**W3 status (28 Dec 2026, commit 49116b1, kernel v2, 20-question smoke):**
- Task 1: parse-failure rate 1/162 = 0.62% (< 10%); one repair fixed it, 0
  unrepaired failures. The first smoke (kernel v1, 5f61594) was 21/159 =
  13.2%: Qwen3-VL often wrapped the observer list in prose or a fence. Fixed
  in 49116b1 (robust `parse_observations`, raw reply logged on failure); a
  single-frame video call (processor needs t > 2) is padded to two frames.
- Task 2: the observer honours `resolution` (low 448 / high 720) and `crop`
  (fixed boxes: full, player, net, rear); true frame times go to Qwen3-VL as
  explicit millisecond indices at 1000 fps. Local tiny-model check: markers
  `0.2, 2.0` s for irregular 0.0/0.5/1.5/2.5 s frames vs `0.4, 2.1` s default.
  In the smoke, 49 of 67 evidence spans (73%) were clamped to the shown-frame
  range and flagged `span_clamped_to_shown_range`, with `reported_span` kept.
- Task 3: 0 uncaught errors, 0 budget violations, 0 frame mismatches against
  e06 K_q, 0 unparsed, 20/20 traces; tokens and frames are logged per call.
- Cost: mean 84.8 s/question (median 79.4), 17/20 questions use all 3 rounds;
  8,550 input tokens/question vs e06 2,529; 7.85 unique frames vs 12.85 K_q.
  A 500-question arm would take about 11 h, so the first comparison is run as
  a 100-question pilot on the same deterministic subset. The smoke accuracy
  (0.4500 vs e06 0.5000 on n=20) is plumbing only and not a result.
- Protocol note (same date): candidate pool decoded at native fps, capped at
  300 frames per clip (short side 720), deleted after each question; per-round
  budget ceil(K_q/2), round 2+ gets the rest, hard cap K_q unique frames;
  `frame_touches` counts observation rounds only, `answer_frames` the answer
  re-show. Recorded in `results/MANIFEST.md`.

**W3 pilot result (28 Dec 2026, 17:34–19:44 UTC, kernel v3, commits 49116b1 + 41acdb0, screening pilot n=100):**
The comparison arm ran on the first 100 questions of the deterministic
500-question subset (action 27, count 25, cognition 24, position 24). Each
question was capped at its own K_q = e06 n_frames (mean 15.23; 0 frame
mismatches, 0 budget violations, 0 errors, 0 unparsed, 100/100 traces). JSON
parse failures: 2/777 = 0.26%, both repaired, 0 unrepaired.

Paired result vs uniform e06 on the same 100 questions:

| Domain | n | Agent | e06 | Delta (pt) | 95% CI (pt) | b / c | McNemar p |
|---|---|---|---|---|---|---|---|
| Action | 27 | 0.2593 | 0.2593 | 0.0 | -18.5 to +22.2 | 4 / 4 | 1.0 |
| Cognition | 24 | 0.3750 | 0.5000 | -12.5 | -29.2 to +4.2 | 4 / 1 | 0.3750 |
| Count | 25 | 0.4400 | 0.2800 | +16.0 | -12.0 to +40.0 | 4 / 8 | 0.3877 |
| Position | 24 | 0.4167 | 0.2083 | +20.8 | 0.0 to +45.8 | 2 / 7 | 0.1797 |
| **Overall** | **100** | **0.3700** | **0.3100** | **+6.0** | **-5.0 to +17.0** | **14 / 20** | **0.3915** |

b = uniform right, agent wrong; c = agent right, uniform wrong.

Cost: mean 8,323 input tokens (5,686 visual) vs e06 3,003 input (2,779
visual) on the same 100; 8.68 unique frames shown of 15.23 K_q, 14.04 frame
touches, 8.68 answer re-show frames; rounds mean 2.59 (1: 15, 2: 11, 3: 74);
planner chose high resolution 146/259 rounds. Wall-clock 77.1 s/question
(median 75.7; kernel run 17:34:55 to 19:43:50 UTC, about 2 h 9 min).

Read: the agent is not worse than uniform, and the point estimate is above it
on count and position, but the intervals include zero in every row except the
position point estimate, and cognition is lower. This is a screening pilot,
not a gate result. The full 500-question arm (about 11 h planned) stays in
W4. Source rows: `w3_pilot_agent_arm.jsonl`, `w3_pilot_agent_traces.jsonl`,
`w3_pilot_compare.json`, `w3_pilot_run.log`; MANIFEST row
`w3_agent_arm_pilot`.

**W4 agent arm result (29 Dec 2026, 08:19–19:14 UTC, kernel v4, commit 13e35bd, n=500):**
The full 500-question arm ran on the same deterministic subset as the pilot
(action 126, count 124, cognition 124, position 126). Each question was
capped at its own K_q = e06 n_frames (mean 14.83; 0 frame mismatches,
0 budget violations, 0 errors, 0 unparsed, 500/500 traces). JSON parse
failures: 9/3,984 = 0.23%, 7 repaired, 2 unrepaired.

Paired result vs uniform e06 on the same 500 questions:

| Domain | n | Agent | e06 | Delta (pt) | 95% CI (pt) | b / c | McNemar p |
|---|---|---|---|---|---|---|---|
| Action | 126 | 0.2381 | 0.2778 | -3.97 | -12.70 to +4.76 | 18 / 13 | 0.4731 |
| Cognition | 124 | 0.4194 | 0.5000 | -8.06 | -15.32 to 0.00 | 17 / 7 | 0.0639 |
| Count | 124 | 0.4274 | 0.4113 | +1.61 | -8.06 to +11.29 | 17 / 19 | 0.8679 |
| Position | 126 | 0.2778 | 0.1905 | +8.73 | 0.00 to +18.25 | 11 / 22 | 0.0801 |
| **Overall** | **500** | **0.3400** | **0.3440** | **-0.40** | **-5.00 to +4.00** | **63 / 61** | **0.9285** |

b = uniform right, agent wrong; c = agent right, uniform wrong.

Cost: mean 8,491 input tokens (5,788 visual) vs e06 2,928 input (2,705
visual); 8.77 unique frames shown of 14.83 K_q, 14.13 frame touches, 8.77
answer re-show frames; rounds mean 2.66 (1: 57, 2: 58, 3: 385); planner
chose high resolution 745/1,328 rounds. Wall-clock 78.3 s/question (median
75.2, max 226.1; kernel run 08:19:16 to 19:14:13 UTC, 10 h 55 min).

Read: the agent and uniform e06 are at parity overall (delta -0.4 pt, CI
includes zero, p=0.93). Position is higher and cognition is lower, but neither
passes p < 0.05 (p=0.0801 and p=0.0639). The pilot's overall +6.0 pt does
not hold on 500 questions. The agent uses about 2.9x the input tokens of e06
on the same frames. This is the W4 task 1 agent arm only; the harness-
equivalence check (task 2) and the K-sweep (task 3) are not done. Source
rows: `w4_agent_arm.jsonl`, `w4_agent_traces.jsonl`, `w4_agent_compare.json`,
`w4_run.log`; MANIFEST row `w4_agent_arm`.

**W4 uniform-K result (30 Dec 2026, 05:09–06:20 UTC, kernel v1, commit 244bac7, n=500):**
Harness-equivalence check (task 2). Uniform 2 FPS frames, capped at K_q = e06
n_frames per question, ran through the agent harness's scored answer step only
(`answer_prompt` with no evidence, `short_side=448`, `crop="full"`, explicit
timestamps; one round, 0 JSON calls). 500/500 rows, 0 errors, 0 unparsed,
0 budget violations, 0 frame mismatches (mean 14.834 frames, identical to e06;
mean 2,928.1 input and 2,704.8 visual tokens, identical to e06).

Paired result vs uniform e06 on the same 500 questions:

| Domain | n | Uniform-K | e06 | Delta (pt) | 95% CI (pt) | b / c | McNemar p | Gate (+-3 pt) |
|---|---|---|---|---|---|---|---|---|
| Action | 126 | 0.2540 | 0.2778 | -2.38 | -6.35 to +0.79 | 4 / 1 | 0.3750 | pass |
| Cognition | 124 | 0.5161 | 0.5000 | +1.61 | -1.61 to +4.84 | 1 / 3 | 0.6250 | pass |
| Count | 124 | 0.3710 | 0.4113 | -4.03 | -8.06 to 0.00 | 6 / 1 | 0.1250 | **FAIL** |
| Position | 126 | 0.1667 | 0.1905 | -2.38 | -7.14 to +2.38 | 6 / 3 | 0.5078 | pass |
| **Overall** | **500** | **0.3260** | **0.3440** | **-1.80** | **-3.80 to +0.20** | **17 / 8** | **0.1078** | **pass (+-2 pt)** |

b = uniform right, uniform-K wrong; c = uniform-K right, uniform wrong.

Read: the overall gate passes (-1.80 pt, CI includes zero, p=0.11) and three of
four domains pass, but Count is -4.03 pt and is outside the +-3 pt per-domain
gate, so the harness-equivalence check is **not passed as a whole**. Frames and
token counts match e06 exactly, so the difference is not a frame-budget or
resolution mismatch; it comes from the harness path itself (native-fps decode
and re-encode at quality 88, resize 720 -> 448, explicit timestamps in the
prompt). The paired exact test on Count is not significant (p=0.125). Per Gate
W4 ("If the harness check fails, stop"), the K-sweep (task 3) is not started
until this is resolved or the team decides how to treat a single-domain miss.
Source rows: `w4_uniform_k_arm.jsonl`, `w4_uniform_k_scores.json`,
`w4_uniform_run.log`, `w4_uniform_compare.json`; MANIFEST row `w4_uniform_k_arm`.

**W4 uniform-K cache result (30 Dec 2026, 16:37–17:13 UTC, kernel v2, commit 3158f70, n=500):**
Follow-up to the Count miss: the same uniform-K arm ran on the exact JPEGs
e06 saw (committed frame cache `gourilakshmi05/finebadminton-frame-cache`,
2 FPS, short side 448), each clip capped at K_q = e06 n_frames. 500/500 rows,
0 errors, 0 unparsed, 0 budget violations, 0 frame mismatches; mean 14.834
frames, 2,928.1 input and 2,704.8 visual tokens, identical to e06.

Paired result vs uniform e06 on the same 500 questions:

| Domain | n | Uniform-K (cache) | e06 | Delta (pt) | 95% CI (pt) | b / c | McNemar p | Gate (+-3 pt) |
|---|---|---|---|---|---|---|---|---|
| Action | 126 | 0.2778 | 0.2778 | 0.00 | 0.00 to 0.00 | 0 / 0 | 1.0000 | pass |
| Cognition | 124 | 0.5081 | 0.5000 | +0.81 | 0.00 to +2.42 | 0 / 1 | 1.0000 | pass |
| Count | 124 | 0.3952 | 0.4113 | -1.61 | -4.03 to 0.00 | 2 / 0 | 0.5000 | pass |
| Position | 126 | 0.1905 | 0.1905 | 0.00 | 0.00 to 0.00 | 0 / 0 | 1.0000 | pass |
| **Overall** | **500** | **0.3420** | **0.3440** | **-0.20** | **-1.00 to +0.40** | **2 / 1** | **1.0000** | **pass (+-2 pt)** |

b = uniform right, uniform-K wrong; c = uniform-K right, uniform wrong.

Read: the harness-equivalence check **passes**: overall -0.20 pt, every domain
within 1.61 pt, and only 3 of 500 predictions differ from e06. The task 2
gate is met. The earlier Count gap (-4.03 pt, row `w4_uniform_k_arm`) came
from the fresh decode/resize path (native-fps decode, re-encode at quality 88,
resize 720 -> 448), not from the harness answer step. For the K-sweep and any
arm that draws frames from the dense pool, this decode path is a measured
source of small shifts and must be reported with the arm. Source rows:
`w4_uniform_cache_arm.jsonl`, `w4_uniform_cache_scores.json`,
`w4_uniform_cache_run.log`, `w4_uniform_cache_compare.json`; MANIFEST row
`w4_uniform_cache_arm`.

### W4 · 29 Dec – 4 Jan — first real comparison, screening scale

| # | Task | Owner | Acceptance |
|---|---|---|---|
| 1 | 500 questions × five arms, same questions, same pool | D4 | one JSONL per arm, resumable, 0 errors |
| 2 | Harness-equivalence check vs `e06` | D4 | uniform-K within ±2 pts overall, per domain within ±3 |
| 3 | K-sweep: agent-K vs uniform-K at K ∈ {8, 16, 25} | D4 | three paired points per domain |

**W4 agent arm outcome (29 Dec):** task 1 is done for the agent arm (500/500
rows, 0 errors). Agent 0.3400 vs uniform e06 0.3440 overall; no overall gain.
**W4 uniform-K outcome (30 Dec):** task 2 is done (500/500 rows, 0 errors).
The first run on fresh decoded frames failed the per-domain gate on Count
(-4.03 pt); the repeat on the committed e06 frame cache passed overall
(-0.20 pt) and on every domain (largest 1.61 pt). Gate W4's harness check is
met. **W4 K-sweep outcome (31 Dec):** task 3 is done (500/500 rows per arm,
0 errors, 0 budget violations, 0 frame mismatches at K = 8, 16, 25). Overall
uniform vs agent: K = 8 0.3080 vs 0.3360 (+2.80 pt, p = 0.2504), K = 16
0.3280 vs 0.3420 (+1.40 pt, p = 0.6003), K = 25 0.3420 vs 0.3400 (−0.20 pt,
p = 1.0000). Per domain (uniform / agent): position is higher for the agent
at all three K (K = 8: 0.1825 / 0.2937, p = 0.0243; K = 16: 0.1905 / 0.2778,
p = 0.0801; K = 25: 0.1905 / 0.2778, p = 0.0801); cognition is lower at all
three K (K = 8: 0.4758 / 0.4274, p = 0.3075; K = 16: 0.4919 / 0.4355,
p = 0.2295; K = 25: 0.5081 / 0.4194, p = 0.0433); action and count deltas are
small and not significant. The agent uses fewer unique frames than uniform at
every K but more input and visual tokens. Source: `w4_ksweep_compare.json`,
MANIFEST rows `w4_ksweep_uniform_k8`, `w4_ksweep_uniform_k16`,
`w4_ksweep_agent_k8`, `w4_ksweep_agent_k16`.

**Gate W4** — the four-arm table exists with CIs, and the harness check
passed. If the harness check fails, stop: a comparison across harnesses is not
a result.

### W5 · 5–11 Jan — faithfulness and ablations

| # | Task | Owner | Acceptance |
|---|---|---|---|
| 1 | Text-level necessity on 150 stratified questions, replayed from traces | D4 | cited, random-matched, filler, reprompt-floor all reported |
| 2 | Choices-only and closed-book baselines | D4 | both on the same 150 |
| 3 | Calibration: Brier (primary), ECE (secondary, fixed equal-mass bins), reliability figure | D4 | bootstrap CIs, AUROC alongside |
| 4 | Ablations: planner on/off, reflector on/off, rounds 1/2/3 at fixed total K | D3/D4 | each ablation is a row, not a paragraph |

No re-running the loop for faithfulness — replay the saved traces. That keeps
the number attributable to the trace and costs minutes, not GPU hours.

### W6 · 12–15 Jan — freeze, full run, tables

| # | Task | Owner | Acceptance |
|---|---|---|---|
| 1 | Full 2,413 agent run (or ≥1,200 stratified) | D2 | 0 errors, every question has a trace |
| 2 | Manifest rows for every arm; STATUS section; tables | D1 | no row, no report (rule 10) |
| 3 | Worked example: one rally, plan → evidence → reflection → answer → citation | D3 | the same format as `results/loop_demo_slide.md`, now with real evidence |
| 4 | Limitations slide, written before the deck | All | includes the open-ended gap, Position at chance, and the fidelity floor |

Freeze Wed 13 Jan. Rehearse Fri 15 Jan.

---

## 4 · What the Review 3 tables look like

**Table 1 — the comparison (per domain, never overall alone).**

| Method | Count | Action | Position | Cognition | Overall | Frames/q | Tokens/q | Rounds |
|---|---|---|---|---|---|---|---|---|
| Uniform 2 FPS (e06) | 40.7 | 24.5 | 20.2 | 48.5 | 33.7 | 14.0 | 2,786 | 1 |
| Uniform-K (new harness) | | | | | | | | 1 |
| Random-K | | | | | | | | 1 |
| Hit-centric-K (ours) | | | | | | | | 1 |
| **Agent-K (ours)** | | | | | | | | 1–3 |

**Table 2 — the Pareto curve.** Accuracy vs K at K ∈ {8, 16, 25}, uniform vs
agent, per domain. This is what makes "chosen better" visible rather than
asserted.

**Table 3 — faithfulness.**

| Measure | Value | Control / floor |
|---|---|---|
| flip rate, cited | | re-prompt floor: |
| flip rate, random-matched | | filler: |
| gap (cited − random) | | 95% CI |
| sufficiency (cited only) | | |
| abstain rate per condition | | |
| choices-only / closed-book accuracy | | |

---

## 5 · Descope ladder — numeric triggers, decided now

| Trigger | Cut |
|---|---|
| Hit detector not validated by **22 Dec** | Ship the gold-hit variant as a **20K-only upper bound** and compare agent vs uniform on FBBench. State the missing arm in the deck. Do not substitute a motion heuristic and call it their baseline. |
| Full 2,413 run not affordable by **11 Jan** | Run 1,200 stratified; widen the stated CIs; label it. |
| Agent shows no accuracy gain at screening | Pre-registered pivot: efficiency + faithfulness become the headline, the Pareto curve is the result. Both stand alone. |
| Quota < 10 h in any week | Drop agent-unlimited and the rounds ablation; keep the four main arms. |

**Never cut:** budget equality, the random control, the re-prompt floor, the
manifest. Those four are what make the January and March numbers trustworthy.

---

## 6 · Risks

| Risk | Detect by | Response |
|---|---|---|
| Hit-centric reproduction fails | Gate B1 coverage metric | Fix the detector before comparing; the coverage metric tells you whether it is the sampler or the VLM |
| Prompt tuning contaminates FBBench | someone edits `prompts/*.txt` and re-runs a FBBench arm | Develop prompts on the 20K dev set only (Decision 1); FBBench runs are final-number runs |
| The loop is slower than the quota allows | W4 timing on 500 questions | Measure s/question in the first 50; cap rounds at 2 if round 2 does not pay |
| Agent gains are really just more tokens | random-K arm + token column | If agent ≈ random-K, the planner is not doing anything; report it |
| Citations look good but are post-hoc | floor + filler control | Report the gap with its floor; never a bare flip rate |
| JSON parse failures silently deflate accuracy | parse-failure rate logged per arm | Fail the run above 10%, do not score it |
| `demo_clips` breaks the Kaggle clone | repo size in the kernel log | Task 0 in W1 |
| Second full run overruns the review date | W6 checklist on 11 Jan | Freeze on what exists; a smaller honest table beats a late one |

---

## 7 · Decisions the team owes (recommendation first)

1. **Prompt development set.** Rule 1 says FBBench is for final numbers. Prompt
   iteration on FBBench questions would be training on the test set. *Recommend:
   build a 150-question dev set from the 20K annotations (verify the `QA[]`
   field first, ~2 h) and tune only there.* The Review 2 demo used FBBench
   questions for plumbing only, which was fine; that stops being fine the
   moment prompts start changing.
2. **Budget definition.** *Recommend P1* (K_q per question, hard total cap)
   over a flat 25, because of the 83% fact in §0.
3. **Dense pool.** *Recommend decode-on-demand* (P3) over a 13 GB cache upload.
   Revisit only if decode cost or determinism fails the W1 check.
4. **Owners and dates.** Fill the D1–D4 row in `docs/ROADMAP.md` and this
   file's header at the next standup. Only two of four members have commits so
   far, so this plan proposes: **D1 Sabeeh** (data, frames, Kaggle datasets),
   **D2 Vishal** (hit detector, inference, GPU scheduling), **D3 Amal** (agent,
   prompts, loop), **D4 Gourilakshmi** (eval, stats, faithfulness) — confirm or
   swap.
5. **Open-ended questions.** *Recommend accepting rule 12 as unreachable this
   cycle* and stating it in the limitations. One email to the authors costs
   nothing; do not schedule around a reply.

---

## 8 · First 48 hours

```bash
git checkout -b phase/b2-agentic-loop origin/main
python -m pytest tests/ -q                          # expect 50 passed, 16 skipped

# Task 0: stop shipping 73 MB of demo jpgs
printf '\n# demo clips are fetched, not committed\n/demo_clips/\n' >> .gitignore
git rm -r --cached demo_clips >/dev/null
git commit -m "repo: untrack demo_clips; regenerate with 05_loop_demo.py --fetch"

# The three numbers the protocol depends on, re-derived on this machine
python -c "
import json; n=[json.loads(l)['n_frames'] for l in open('results/e06_full_Qwen3-VL-8B-Instruct.jsonl')]
print('clips', len(n), 'K_q mean', sum(n)/len(n), 'under 25:', sum(1 for x in n if x<25))"
```

Then, in order: the dense-pool check on the 11 cached demo clips, the protocol page,
the budget cap plus its test, and the oracle/random check in the agent harness.
Nothing touches a GPU until the oracle scores exactly 100.0% and random lands
between 20% and 30%.
