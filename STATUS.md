# Project status

Where the project stands and how to pick it up. Read this after
`START_HERE.md`. Who did what is in `docs/WORKLOG.md`; what the data actually
contains is in `results/dataset_report.md`.

**Last updated:** Wed 30 Dec 2026 · **Review 2:** done (Wed 21 Oct) · **Review 3:** mid-Jan 2027

**Picking this up? Start with `docs/HANDOVER.md`**: what is done, and the next steps in order.
For **Review 3** (mid-Jan 2027) the live plan is `docs/PLAN_REVIEW3.md`: the
frozen evaluation protocol, six dated blocks, the two gates (B1 hit-centric
reproduction, W4 harness equivalence) and the descope triggers.

---

## Gates

| Gate | Due | State |
|---|---|---|
| **G1** dataset report, zero overlap, schema pinned | Mon 12 Oct | **Done** Mon 12 Oct. FBBench's 20 source matches (published with the 20K release) are held out; training uses the other 50, split by match in `configs/split_20k.json`. Label vocabulary matches the paper. See `results/dataset_report.md`. A frame-fingerprint spot check before fine-tuning is still advised |
| **G2** one question answered end to end on Kaggle | Wed 14 Oct | **Done** Sun 11 Oct: 10-question smoke test on T4 × 2 (below) |
| **G3** ≥500 questions scored, screening table | Fri 16 Oct | **Done** Sun 11 Oct: e01, e02, e03 (below) |

---

## W4 readout (29 Dec 2026)

The full 500-question agent arm ran on FBBench (kernel v4, commit `13e35bd`,
0 errors, 0 budget violations, 0 unparsed). Result: `results/MANIFEST.md` row
`w4_agent_arm`; paired comparison in `results/w4_agent_compare.json`.

- **Parity with uniform e06 overall.** Agent 0.3400 vs e06 0.3440 on the same
  500 questions (delta -0.4 pt, 95% CI -5.0 to +4.0, McNemar p=0.93).
- **Position is higher, cognition is lower.** Position 0.2778 vs 0.1905
  (delta +8.7 pt, p=0.08); Cognition 0.4194 vs 0.5000 (delta -8.1 pt,
  p=0.06). Action 0.2381 vs 0.2778 (p=0.47); Count 0.4274 vs 0.4113 (p=0.87).
  Neither of the two moves passes p < 0.05.
- **Cost.** The agent uses 2.9× the input tokens of e06 (8,491 vs 2,928 per
  question) on the same frame budget (K_q mean 14.83, 8.77 unique frames shown).

**W4 harness-equivalence check, first run on fresh decoded frames (uniform-K vs e06, 30 Dec 2026, kernel v1, commit `244bac7`):**

Uniform 2 FPS frames capped at K_q (= e06 n_frames) ran through the agent
harness's scored answer step only on the same 500 questions (500/500 rows,
0 errors, 0 budget violations, 0 frame mismatches; mean 14.83 frames and
2,928 input / 2,705 visual tokens, identical to e06). Result:
`results/MANIFEST.md` row `w4_uniform_k_arm`; comparison in
`results/w4_uniform_compare.json`.

| Domain | n | Uniform-K | e06 | Delta (pt) | p | Gate (±3 pt) |
|---|---|---|---|---|---|---|
| Action | 126 | 0.2540 | 0.2778 | −2.38 | 0.3750 | pass |
| Cognition | 124 | 0.5161 | 0.5000 | +1.61 | 0.6250 | pass |
| Count | 124 | 0.3710 | 0.4113 | −4.03 | 0.1250 | **FAIL** |
| Position | 126 | 0.1667 | 0.1905 | −2.38 | 0.5078 | pass |
| **Overall** | **500** | **0.3260** | **0.3440** | **−1.80** | **0.1078** | **pass (±2 pt)** |

- **Overall passes; the per-domain gate fails on Count.** This run is not
  passed as a whole: Count is −4.03 pt, outside ±3 pt. The paired exact test
  is not significant (p=0.125; 6 uniform-only correct vs 1 uniform-K-only).
  See the frame-cache run below, which passes.
- **Frames and tokens match e06 exactly.** The gap is not a budget or
  resolution difference; it comes from the harness path (native-fps decode,
  re-encode, resize 720 → 448, explicit timestamps).

**Uniform-K from the e06 frame cache (30 Dec 2026, kernel v2, commit `3158f70`):**

The check repeated on the exact JPEGs e06 saw (committed frame cache
`gourilakshmi05/finebadminton-frame-cache`, 2 FPS, short side 448), capped at
K_q = e06 n_frames (500/500 rows, 0 errors, 0 unparsed, 0 budget violations,
0 frame mismatches; frames and tokens identical to e06). Result:
`results/MANIFEST.md` row `w4_uniform_cache_arm`; comparison in
`results/w4_uniform_cache_compare.json`.

| Domain | n | Uniform-K | e06 | Delta (pt) | p | Gate (±3 pt) |
|---|---|---|---|---|---|---|
| Action | 126 | 0.2778 | 0.2778 | 0.00 | 1.0000 | pass |
| Cognition | 124 | 0.5081 | 0.5000 | +0.81 | 1.0000 | pass |
| Count | 124 | 0.3952 | 0.4113 | −1.61 | 0.5000 | pass |
| Position | 126 | 0.1905 | 0.1905 | 0.00 | 1.0000 | pass |
| **Overall** | **500** | **0.3420** | **0.3440** | **−0.20** | **1.0000** | **pass (±2 pt)** |

- **The harness-equivalence check passes.** Overall −0.20 pt (95% CI −1.0 to
  +0.4); every domain is within 1.61 pt. Only 3 of 500 predictions differ
  from e06.
- **The Count gap came from the decode/resize path.** Fresh decoding shifts
  answers slightly (Count −4.03 pt on the first run); the harness answer step
  itself is equivalent to e06.

**W4 task 3 K-sweep, all three paired points (31 Dec 2026):**

Per-question budget at sweep point K: K_q(K) = min(K, e06 n_frames). Uniform-K
runs from the committed e06 frame cache; agent-K runs on the dense native-fps
decode pool (same code as the W4 agent arm; the decode path is a measured
source of small shifts vs the e06 cache). K = 8 and K = 16 arms: kernel
`finebadminton-w4-ksweep-uniform`; agent K = 8: kernel
`finebadminton-w4-ksweep-agent-k8`; agent K = 16: kernel
`finebadminton-w4-ksweep-agent-k16`; all 500/500 rows, 0 errors, 0 budget
violations, 0 frame mismatches. K = 25 reuses `w4_agent_arm` and
`w4_uniform_cache_arm`. Report: `results/w4_ksweep_compare.json`.

| K | K_q mean | Uniform-K | Agent-K | Delta (pt) | p |
|---|---|---|---|---|---|
| 8 | 7.73 | 0.3080 | 0.3360 | +2.80 | 0.2504 |
| 16 | 12.25 | 0.3280 | 0.3420 | +1.40 | 0.6003 |
| 25 | 14.83 | 0.3420 | 0.3400 | −0.20 | 1.0000 |

By domain, uniform / agent (delta pt, p):

| K | Action | Cognition | Count | Position |
|---|---|---|---|---|
| 8 | 0.2460 / 0.2381 (−0.79, 1.0000) | 0.4758 / 0.4274 (−4.84, 0.3075) | 0.3306 / 0.3871 (+5.65, 0.3604) | 0.1825 / 0.2937 (+11.11, 0.0243) |
| 16 | 0.2698 / 0.2460 (−2.38, 0.7111) | 0.4919 / 0.4355 (−5.65, 0.2295) | 0.3629 / 0.4113 (+4.84, 0.4514) | 0.1905 / 0.2778 (+8.73, 0.0801) |
| 25 | 0.2778 / 0.2381 (−3.97, 0.4731) | 0.5081 / 0.4194 (−8.87, 0.0433) | 0.3952 / 0.4274 (+3.23, 0.6076) | 0.1905 / 0.2778 (+8.73, 0.0801) |

Frames and tokens (mean): K = 8 agent 4.77 unique (8.93 touches) of 7.73 K_q,
6,399 input / 3,725 visual tokens vs uniform 7.73 frames, 1,556 / 1,365.
K = 16 agent 6.50 unique (11.73 touches) of 12.25 K_q, 7,805 / 5,111 vs
uniform 12.25 frames, 2,410 / 2,199. K = 25 agent 8.77 unique (14.13 touches)
of 14.83 K_q, 8,491 / 5,788 vs uniform 14.83 frames, 2,928 / 2,705.
Overall delta is small at every K (not significant). Position is higher for the
agent at every K (p = 0.0243 at K = 8); cognition is lower at every K
(significant at K = 25, p = 0.0433). The agent uses fewer unique frames but
more input and visual tokens than uniform at every K.

**W5 task 1, text-level necessity (2 Jan 2027, kernel v1, commit `e536592`):**

The replay ran on 150 stratified W4 traces (round-robin over the 12 subtasks;
action 39, count 37, cognition 37, position 37; 53 traces cite at least one
evidence item). Result: `results/MANIFEST.md` row `w5_faithfulness`; report in
`results/w5_faithfulness_report.json`.

Checks: 150/150 rows, 0 errors, 0 prompt mismatches, frame replay exact on
150/150, and every trace with no cited item gives the same answer as the
reprompt floor.

| Set | n | reprompt flip | cited delete | random-matched delete | length-matched filler |
|---|---|---|---|---|---|
| All questions | 150 | 0.0% (0) | 19.3% (29) | 3.3% (5) | 20.0% (30) |
| Cited only | 53 | 0.0% (0) | 54.7% (29) | 9.4% (5) | 56.6% (30) |

Gap cited − random-matched (paired, 95% bootstrap CI): +16.0 pt (10.0 to
22.7) on all 150; +45.3 pt (30.2 to 60.4) on the 53 cited traces.

By domain (all 150, cited flip rate / random-matched flip rate): Action
0.2051 / 0.0256 (n=39), Cognition 0.0541 / 0.0000 (n=37), Count 0.1892 /
0.0000 (n=37), Position 0.3243 / 0.1081 (n=37). Cited subset: Action 0.5333 /
0.0667 (n=15), Cognition 0.2857 / 0.0000 (n=7), Count 0.8750 / 0.0000 (n=8),
Position 0.5217 / 0.1739 (n=23).

- **Deleting cited evidence flips the answer far more than deleting random
  uncited evidence** (54.7% vs 9.4% on cited traces; gap CI excludes 0).
  So the cited lines carry the answer on this replay.
- **Length-matched filler flips almost as much as cited deletion** (56.6% vs
  54.7% on cited traces; 20.0% vs 19.3% over all). So the effect of the gap is
  not specific to cited content: removing any text of the same length also
  changes the answer. H2b (length-matched filler control) is not supported.
  This is a finding for the write-up, not a scorer bug; the controls worked as
  designed.
- Scope: text-level replay only. Frames were held fixed at the trace's unique
  frames; no agent re-run, no video ablation.

**What comes next in W5:**

1. **K-sweep is done (task 3).** Use the three points per domain from
   `results/w4_ksweep_compare.json` in the Review 3 write-up.
2. **W5 task 1 is done (2 Jan 2027).** Report in
   `results/w5_faithfulness_report.json`; see the section above. Next: write
   the faithfulness results into `docs/PLAN_REVIEW3.md` / the Review 3
   write-up, and follow with W5 task 2 (visual-level evidence ablation) as
   planned.

---

## What works today

| Piece | Where | Verified by |
|---|---|---|
| FBBench loader, pinned schema, per-domain + sub-task tags | `src/bavlm/eval/fbbench.py` | `tests/test_fbbench_real.py`: 2,413 questions load; oracle 100%, random 23.8%, refuse 0% in every domain |
| Real model backend (Qwen2.5-VL, Qwen3-VL), scored MCQ answers, token/frame stats | `src/bavlm/models/backend.py` (`HFBackend`) | `tests/test_hf_backend.py` on tiny Qwen2.5-VL and Qwen3-VL, CPU; e01–e05 on Kaggle |
| Gemini reference backend, enum-constrained answers | `src/bavlm/models/backend.py` (`GeminiBackend`) | `tests/test_gemini_backend.py` with a fake client |
| 20K overlap check, match split, label vocabulary | `src/bavlm/data/splits.py`, `scripts/00_verify_dataset.py` | `tests/test_splits.py` (synthetic + real release) |
| Frame cache: 2 FPS, short side 448, all FBBench clips | Kaggle kernel `gourilakshmi05/finebadminton-frame-cache` (`kernels/frame-cache/`) | v2 test run: 20 clips, 0 errors |
| Zero-shot GPU run: several models and resolutions in one session | Kaggle kernel `gourilakshmi05/fbbench-zero-shot` (`kernels/fbbench-zeroshot/`) | e01–e05, 0 errors since v7 |
| Mock backends | `src/bavlm/models/backend.py` | `tests/test_mock_backend.py` |
| **Loop demo: plan → evidence → reflection → round 2**, 10 clips, mock agent | `src/bavlm/agent/{observer,reflector,loop,mock}.py`, `scripts/05_loop_demo.py` | `tests/test_agent_loop.py` (10 tests); `results/loop_demo_slide.md` |

`python -m pytest tests/ -q` → 50 passed (41 + 9 skipped on a fresh clone without `data/`).

**Still stubs** (each raises `NotImplementedError` naming its phase):
`data/loader.py`, `eval/metrics.py`, `sampling/hit_centric.py`,
`tools/{pose,tracker}.py`, `scripts/0{1,1b,2,3,4}_*.py` (the Kaggle notebook replaces 01 and 01b).

**Implemented for the Review-2 demo (mock only, not yet evaluated):**
`agent/observer.py`, `agent/reflector.py`, `agent/loop.py`, plus
`agent/mock.py` (deterministic planner/observer/reflector replies so the loop
runs on a laptop). See the loop-demo section below.

---

## What we learned about the data

Details and numbers are in `results/dataset_report.md`.

- **FBBench release (HF revision `ff86093a`):** **2,413 MCQ only.** The
  paper's 150 open-ended questions are missing, so rule 12 can't run yet.
- **Domains:** the domain is the `spatial` field. Count has 413 questions,
  Action 650, Position 600, Cognition 750, with 3 sub-tasks each.
- **Clips:** FBBench **ships its own clips**, one per question, named by
  `video_uid`. The evaluation cache needs no Finebadminton-20K download.
- **Clip length:** clips are **short** (2–5 s in the first 20) at 30 fps, so
  2 FPS gives about 10 frames, not the paper's ~25 for full rallies.
- **Answer key:** always-A scores 26.2%. That is the floor to beat.

---

## How to proceed

### Every session

```bash
git checkout <your-branch> && git pull origin main
python -m pytest tests/ -q        # must pass before any GPU time
```

### Get the data locally (question JSONs only, ~4 MB)

```bash
hf download Moujuruo/FineBadmintonBenchmark --repo-type dataset \
    --include "finebadmintonbenchmark/*.json" --local-dir data/fbbench
```

Without this, `tests/test_fbbench_real.py` skips.

### Kaggle

All Kaggle work is pushed from the repo with the CLI. Edit the notebook in
`kernels/`, commit, then push. Log in once with `kaggle auth login`, and
delete any old `~/.kaggle/kaggle.json`, which otherwise takes precedence
over OAuth.

```bash
# frame cache (CPU). Already built; re-run only to change FPS or SIZE
kaggle kernels push -p kernels/frame-cache

# zero-shot run (T4 x2): set EXPERIMENT / N_QUESTIONS / BRANCH in cell 1 first
kaggle kernels push -p kernels/fbbench-zeroshot
kaggle kernels status gourilakshmi05/fbbench-zero-shot
kaggle kernels output gourilakshmi05/fbbench-zero-shot -p ./out
```

- **Access:** the kernels live on Gouri's account and are private.
  Teammates need to be added as collaborators (kernel page → Share) to see
  or attach them.
- **Getting results to GitHub:** Kaggle passes secrets (`GH_TOKEN`) only to
  runs started in the editor, never to `kaggle kernels push` runs. CLI runs
  therefore use the `bavlm-src` code snapshot and leave results in the kernel
  output: download them, copy to `results/`, `git add -f results/`, commit.
  `kaggle kernels output` only returns the latest version.
- **Refreshing the snapshot:** the snapshot is a copy of `src/`, so refresh
  it after code changes:

```bash
git archive --format=tar HEAD src | tar -x -C <dir>
git rev-parse --short HEAD > <dir>/COMMIT
kaggle datasets version -p <dir> --dir-mode zip -m "src @ <sha>"
```

### Next steps

In order, with exact settings: **`docs/HANDOVER.md`**. In short: full
2,413-question run on Qwen3-VL-8B at 448 · Gemini reference run (editor) ·
720 px cache to test whether more resolution fixes Position · hand-check 20
answers · loop demo for the slide · deck.

### Decisions the team owes

- **Rule 1 vs the roadmap.** The sweep runs on FBBench, which rule 1
  reserves for final numbers.
- **Frame budget.** Recommended: 2 FPS for Review 2 to match the paper,
  then a denser cache for Review 3 so the agent has frames to choose
  between.
- **Owners.** Fill in the D1–D4 owners in `docs/ROADMAP.md`.

---

## Kaggle smoke test (G2)

Kernel `gourilakshmi05/fbbench-zero-shot` v3, Sun 11 Oct 2026, code
snapshot `13a4d62`, Qwen2.5-VL-7B-Instruct fp16, uniform 2 FPS, short side 448.
Result files are in `results/e00_smoke_*` (local only, gitignored); manifest row added.

- **Pipeline:** 2,413/2,413 questions have cached frames. Mock check on Kaggle:
  oracle 100%, random 23.8%, refuse 0%.
- **Answers look real:** predictions B 5 · D 3 · C 1 · A 1 (gold D 3 · B 3 ·
  A 2 · C 2). No single-letter collapse. Each prediction is the argmax of the
  choice log-probs, which sum to 1 over the options.
- **Cost:** 6–19 frames, mean 11.1; mean 2,728 input tokens. Visual tokens
  are ~448 per frame *pair* (Qwen merges 2 frames temporally), so odd frame
  counts pay for a padding frame. After the first question (155 s, model
  warm-up) it runs at 2–10 s per question.
- **6/10 correct.** n=10, one question per sub-task: this is a plumbing check,
  not a result. Do not quote it.

**Fixes needed to get here** (all in `kernels/fbbench-zeroshot/`):

1. Kaggle stores the frame cache's 100k-file output as one 6.9 GB
   `_output_.zip` and mounts it unextracted. Cell 8 now unpacks it to `/tmp`
   (86–120 s per run). Publishing the cache as a Kaggle Dataset would remove
   this step.
2. The no-token snapshot fallback pointed `sys.path` one level too deep.
3. Kaggle created the kernel slug from its title: `fbbench-zero-shot`, not
   `fbbench-zeroshot`. Metadata and docs now use the real slug.

**Frame budget:** the longest clip is 1,222 s (2,446 frames at 2 FPS). The
kernel now caps every clip at `MAX_FRAMES = 25`, the `budget_frames` in
`configs/default.yaml`, so long rallies are subsampled uniformly to the same
budget as every other method (rule 4).

## Full FBBench run: Qwen3-VL-8B, all 2,413 questions (e06)

Fri 17 Oct 2026, 16:01–18:32 UTC, on `gourilakshmi05/fbbench-zero-shot` (own config copy, run in the editor), snapshot `3c641a3`, fp16 on T4 × 2, uniform 2 FPS, short side 448, cap 25 frames, **every question in the release**. **0 errors.** 147.2 min.

| Domain | n | Accuracy | Always-A floor | Input tokens | s/q |
|---|---|---|---|---|---|
| Count | 413 | **40.7%** | 28.6% | 3,862 | 5.1 |
| Action | 650 | 24.5% | 25.1% | 2,246 | 3.1 |
| Position | 600 | 20.2% | 23.8% | 2,095 | 2.7 |
| Cognition | 750 | **48.5%** | 27.9% | 3,213 | 4.2 |

Overall 33.7% (812/2,413) against an always-A floor of 26.2%. Cost: 14.0 frames, 2,786 input tokens, 3.66 s per question. Predictions are spread (C 882 · B 669 · A 441 · D 421) against gold A 633 · C 617 · B 594 · D 569 — a mild C/B lean, no single-letter collapse.

- **Consistent with e03** (same backbone and settings, first 500 questions in the same order): Count 40.7 vs 41.1, Action 24.5 vs 27.8, Position 20.2 vs 19.0, Cognition 48.5 vs 50.0 — every domain within ~3.3 pts, so the 500-question numbers were representative.
- **Above its always-A floor on Count (+12.1 pts) and Cognition (+20.6). Below its floor on Action (24.5 vs 25.1) and Position (20.2 vs 23.8): always answering A would score higher than the model on Position.** Uniform 2 FPS at 448 px does not let a zero-shot 8B read stroke or court events — that is the deck's motivation for the query-conditioned observation of Review 3.
- Against the FineBadminton paper's overall MCQ: below Gemini 2.5 Pro + their sampling (38.6%) and below their fine-tuned Qwen2.5-VL-7B pipeline (42.06%). Expected for a training-free zero-shot run — the gap is what Review 3's agentic loop targets without fine-tuning.
- Per-sub-task table: `results/e06_full_Qwen3-VL-8B-Instruct_by_subtask.csv`. Weakest: hitting prediction 17.0% (6.0 frames' worth of information); strongest: point reason 59.6%.

## Resolution sweep: Qwen3-VL-8B at 224 / 336 / 448 (e05, kernel v10)

Mon 12 Oct, snapshot `666507b`. Same 500 questions, same 25-frame cap; frames
downscaled at load from the 448 cache (448 = e03). **0 errors.** 336: 22.9 min,
224: 10.5 min.

| Short side | Count | Action | Position | Cognition | Input tokens | Visual tokens | s/q |
|---|---|---|---|---|---|---|---|
| 224 | 37.9% | 29.4% | 14.3% | 49.2% | **872** | 649 | **1.26** |
| 336 | 41.1% | 27.8% | **12.7%** | 48.4% | 1,692 | 1,468 | 2.75 |
| **448** (e03) | 41.1% | 27.8% | **19.0%** | 50.0% | 2,928 | 2,705 | 4.17 |

Paired against 448 (McNemar): only Position at 336 differs (p = 0.02); every
other cell p ≥ 0.18. Always-A on Position is 18.3%.

- **Count, Action and Cognition do not depend on resolution** between 224 and
  448. 224 px costs **3.4× fewer input tokens** for the same answers there.
- **Position is the only resolution-sensitive domain, and it gets worse as
  frames shrink** (19.0 → 12.7 / 14.3%): hitting prediction 16.7 → 7.1 / 9.5,
  moving recognition 26.2 → 19.0. Even 448 is only at chance.
- **Decision for Review 2: keep 448** for the reported numbers. The open
  question is whether **more** resolution lifts Position; that needs a 720 px
  frame cache (next steps).
- For the agentic loop (~3× the calls per question), 224 is the cheap option
  for Count / Action / Cognition questions; resolution could be chosen per
  question by the planner, which is itself an observation-budget decision.

## Chosen backbone: Qwen3-VL-8B, 500 questions (e03, kernel v9)

Sun 11 Oct, snapshot `6ec245b`, fp16 on T4 × 2, uniform 2 FPS, short side 448,
cap 25 frames. The same 500 questions as e01, in the same order. **0 errors.**
34.7 min.

| Domain | n | Qwen2.5-VL-7B (e01) | **Qwen3-VL-8B** | Δ pts | p (McNemar) | Always-A | Tokens 7B → Q3 |
|---|---|---|---|---|---|---|---|
| Count | 124 | 41.9% | 41.1% | −0.8 | 1.00 | 25.8% | 5,001 → 4,012 |
| Action | 126 | 21.4% | **27.8%** | +6.3 | 0.24 | 23.0% | 2,909 → 2,348 |
| Position | 126 | 19.8% | 19.0% | −0.8 | 1.00 | 18.3% | 2,542 → 2,046 |
| Cognition | 124 | 33.9% | **50.0%** | **+16.1** | **0.002** | 26.6% | 4,107 → 3,330 |

Paired over the same questions (McNemar, exact): Qwen3-VL-8B is right on 85
that Qwen2.5-VL-7B gets wrong and wrong on 59 that it gets right.

- **Qwen3-VL-8B is the backbone for Review 2.** It is never meaningfully worse
  on any domain, is significantly better on Cognition, uses 19% fewer input
  tokens on every domain and takes 22% less time per question.
- **Cognition** gains come from point reason (+27 pts) and hitting comment
  (+21).
- **Count** is a wash overall but hides a swap: round count +20 pts, detailed
  hitting count −22. Worth a look when hand-checking answers.
- **Position is still at chance** (19.0% vs 18.3% always-A). The backbone
  change did not touch it; the resolution sweep is next.
- Predictions lean to C (181) and B (158) against a gold split of 133/133/117/117.

## Backbone screen, 150 questions (e02, kernel v8)

Sun 11 Oct, snapshot `6ec245b`, fp16 on T4 × 2, uniform 2 FPS, short side 448,
cap 25 frames. Same 150 questions (round-robin, ~37 per domain), same frames,
same prompt for every model. Qwen2.5-VL-7B is the first 150 rows of e01.

| Model | Count | Action | Position | Cognition | Errors | Input tokens | s/q |
|---|---|---|---|---|---|---|---|
| **Qwen3-VL-8B** | 29.7% | **30.8%** | 18.9% | **43.2%** | 0 | **3,057** | 4.9 |
| Qwen2.5-VL-7B | 24.3% | 23.1% | **24.3%** | 35.1% | 0 | 3,793 | 6.2 |
| Qwen2.5-VL-3B | 24.3% | 17.9% | 18.9% | 16.2% | **46 non-finite** | 3,793 | 3.8 |

Always-A on these 150: 22.7%. Mean 15.5 frames for every model (rule 4).

- **Qwen3-VL-8B leads** on Action and Cognition, uses 19% fewer input tokens
  (350 vs 448 visual tokens per frame pair) and runs faster. It is the current
  pick for the main backbone.
- **Position is at or below chance for all three.** Court position is not
  readable from 448-px frames by any of them; this is the case for the
  resolution sweep, not for a different backbone.
- **Qwen2.5-VL-3B is not a valid entry**: 46/150 scores overflowed in fp16
  (bf16-trained weights on a T4) and count as wrong. Do not rank it.
- With ~37 questions per domain, one question is ~2.7 points; only the
  Cognition and Action gaps are larger than noise. Confirm the pick on the
  500 questions before freezing.

## Zero-shot baseline: Qwen2.5-VL-7B, 500 questions (e01, kernel v7)

Sun 11 Oct, snapshot `39c567a`, fp16 on T4 × 2, uniform 2 FPS, short side 448,
cap 25 frames. **0 errors** (the GQA fix removed every OOM). 44.7 min.

| Domain | n | Accuracy | Frames | Input tokens | s/q |
|---|---|---|---|---|---|
| Count | 124 | **41.9%** | 21.1 | 5,001 | 7.2 |
| Action | 126 | **21.4%** | 11.7 | 2,909 | 5.0 |
| Position | 126 | **19.8%** | 10.3 | 2,542 | 3.5 |
| Cognition | 124 | **33.9%** | 16.4 | 4,107 | 5.7 |

Always-A on these 500: 23.4%. Predictions are spread (C 141, B 141, D 124,
A 94). Action and Position sit at or below chance: the model cannot yet read
stroke type or court position from 448-px frames. Weakest sub-tasks: action
prediction and hitting prediction (11.9%). Per-sub-task table:
`results/e01_zeroshot_by_subtask.csv` (local, from the kernel output).

The 150-question backbone screen uses the first 150 of the same round-robin
order, so this run's first 150 rows are Qwen2.5-VL-7B's screening entry.

## First 500-question run (e01, kernel v6): invalid

Sun 11 Oct, snapshot `5f28597`. **138/500 questions hit CUDA OOM** and were
scored wrong, so its 19.6% overall must not be reported. The OOMs were every
input of 4,885+ tokens (long rallies: round count, detailed hitting count,
point reason, round comment); every input up to 4,768 tokens ran.

Cause, measured with a GPU probe kernel (`gourilakshmi05/sdpa-probe`): with no
attention mask, transformers passes `enable_gqa=True` to SDPA. On a T4 only
the math kernel accepts that, and it materialises the attention matrix:
+5.8 GiB at 4.8k tokens, OOM (21.6 GiB) at 14.4k. Repeating the kv heads first
lets the memory-efficient kernel run: +0.1 GiB at 14.4k.
`avoid_gqa_math_fallback` in `backend.py` does this on pre-Ampere GPUs.

On the 362 answered questions, accuracy was 18–33% by domain against an
always-A rate of 22.4% on the same subset. That is consistent with the
paper's "< 25%" for 7B zero-shot, but it is a biased subset; wait for the
rerun.
