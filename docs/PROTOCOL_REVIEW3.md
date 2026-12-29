# Protocol for Review 3 (frozen before any GPU run)

**Source:** `docs/PLAN_REVIEW3.md` §2. **Committed before W2.** Any change after the first GPU run needs a dated note in this file and a manifest row.

## P1 · Budget is per question, and it is the baseline's own number

`K_q` is taken from the uniform 2 FPS baseline, not chosen by us:

```
K_q := n_frames recorded for that question in results/e06_full_Qwen3-VL-8B-Instruct.jsonl
```

Every arm is capped at `K_q` **unique** frames for that question, summed over every round and every re-look:

```
sum_r | F_r \ S_{r-1} |  <=  K_q        (unique frames, hard cap)
frame_touches = sum_r | F_r |           (re-looks counted again, reported)
```

If the agent uses fewer than `K_q`, report the mean and the distribution, and add a topped-up variant only as a sensitivity check. For the K-sweep in P3, `K` is fixed and both arms get exactly `K`.

Why per question: average equality hides individual questions where one arm got 22 and the other 40. Per-question equality is auditable from the trace. A flat 25 for everyone would silently give the agent more frames than the baseline on 83% of questions, which is the confound rule 4 exists to prevent.

### K_q derivation (exact)

Command:

```bash
PYTHONIOENCODING=utf-8 python -c "
import json
rows=[json.loads(l) for l in open('results/e06_full_Qwen3-VL-8B-Instruct.jsonl',encoding='utf-8')]
ns=[r['n_frames'] for r in rows]
print('clips',len(ns),'K_q mean',sum(ns)/len(ns),'bind cap 25:',sum(1 for x in ns if x>=25))
from collections import defaultdict
d=defaultdict(list)
for r in rows: d[r['domain']].append(r['n_frames'])
for k in sorted(d): print(k,len(d[k]),round(sum(d[k])/len(d[k]),2),sum(1 for x in d[k] if x>=25))
"
```

Expected on this machine: 2,413 clips, mean 13.99, 410 clips bind the 25-frame cap, 2,003 below it. Per domain: action 650 / 11.12 / 9; count 413 / 20.31 / 211; cognition 750 / 15.72 / 176; position 600 / 10.62 / 14.

`K_q` is read in code by `_kq_for` in `scripts/03_run_agent.py` from `e06_full_Qwen3-VL-8B-Instruct.jsonl`. If that file is missing, fall back to the on-disk cache size, then to 25.

## P2 · Five arms, one harness, same prompt, decoder and pool

| Arm | What it is | Role |
|---|---|---|
| uniform-K | re-run inside the new harness, must match e06 within ±2 pts overall | control and harness-equivalence check |
| random-K | K frames chosen uniformly at random (seeded) | negative control |
| hit-centric-K | our reproduction of FineBadminton §5 (rule 7) | query-agnostic learned selector |
| agent-K | the loop, capped at K_q | contribution |
| agent-unlimited | the loop with no total cap | diagnostic only, never in the headline table |

Comparing against published numbers is not allowed. The harness-equivalence check earns the right to use e06 as the full-size control row.

## P3 · Dense candidate pool: decode once per clip, native fps

Each clip is decoded at its own fps into a temporary directory on first use, reused, then evicted. No 13 GB cache upload; exact timestamps; every arm draws from the same superset.

Validate on the 11 cached demo clips (866 frames): the 2 FPS frames drawn from the dense pool must equal the committed cache frames (or differ only by the same downscale), and the `{index:03d}_{ms:07d}.jpg` contract must hold, because `observer._frame_time` and `frames_fps` both read it.

Fallback if decoding proves slow or non-deterministic on Kaggle: publish a 15 fps cache as a private dataset (measure 20 clips before committing).

## P4 · The answer is scored, never parsed

Split the reflector's two jobs:

- REFLECT — sufficient? confidence? what is missing? (drives the re-plan)
- ANSWER — given the question, the options and the evidence, score the four letters with `choices="ABCD"` (`HFBackend` log-prob path).

Mock behaviour stays as-is so `scripts/05_loop_demo.py` and its committed artifacts keep working; the demo is Review 2's evidence, not ours.

## P5 · Determinism, and the floor under it

temperature 0, fixed seed, greedy decoding (rule 9). Then measure the floor: re-run the agent unchanged on the same 50 questions and record how often the answer still changes. Every faithfulness number is reported next to that floor. A flip rate at or below the floor is not evidence of anything.

## P6 · Faithfulness: four outcomes, two controls, one unit

For each intervention (delete cited / delete random-matched / delete all / filler / reprompt / cited-only), code the outcome four ways:

| same | different answer | abstain | malformed |
|---|---|---|---|

Abstention is reported separately and never counted as a flip.

- Primary unit: one evidence item. Secondary: a span-overlapping cluster.
- Controls: random deletion of the same count and the same text length, plus a length-matched content-free filler.
- Baselines: choices-only accuracy and closed-book accuracy on the same questions.

## P7 · Statistics

Paired McNemar per domain, paired bootstrap CIs (2,000 resamples), and a stated minimum detectable effect. At n = 500 a domain has n ≈ 125 and a CI near ±8 pts, so a 3-pt domain gain is not certifiable at screening scale. 500-question runs are labelled screening; the Review 3 headline is the full 2,413 (or ≥ 1,200 stratified if quota forces it).

## Harness and mock check (exact commands)

Run before any GPU work:

```bash
PYTHONIOENCODING=utf-8 python scripts/03_run_agent.py --mock oracle
PYTHONIOENCODING=utf-8 python scripts/03_run_agent.py --mock random --seed 7
PYTHONIOENCODING=utf-8 python scripts/03_run_agent.py --mock refuse
```

Acceptance: oracle 100.0% on all 2,413 (every domain 100.0%); random 20-30% overall; refuse 0.0% with 100% unparsed. If any of these fails, stop and fix the scorer before spending GPU quota.

Cap check after a run:

```bash
PYTHONIOENCODING=utf-8 python scripts/03_run_agent.py --mock oracle --out results/agent_oracle.jsonl
```

Then verify no trace has `unique_frames > K_q` for its question (the script prints a warning if any do).

## Dense pool check (exact)

On every cached demo clip, decode at native fps and check that its 2 FPS
subsample carries the same timestamps as a 2 FPS cache built by
`extract_frames.extract_one`, and that every filename matches
`{index:03d}_{ms:07d}.jpg`:

```bash
PYTHONIOENCODING=utf-8 python - <<'PY'
import re, sys, tempfile
from pathlib import Path
sys.path.insert(0, 'src'); sys.path.insert(0, 'scripts')
from extract_frames import extract_one
from bavlm.data.frames import FramePool

pat = re.compile(r'^\d{3}_\d{7}\.jpg$')
videos = sorted(Path('demo_clips/videos').glob('*.mp4'))
assert len(videos) == 11, len(videos)
all_ok = True
for video in videos:
    tmp = Path(tempfile.mkdtemp())
    cid, n, status = extract_one(video, tmp, 2.0, 448)
    committed = sorted((tmp / cid).glob('*.jpg'))
    pool = FramePool(tmp / 'dense', max_clips=None)
    dense = pool.get(video)
    sub = FramePool.subsample(dense, 2.0)
    def ms(p): return p.stem.split('_')[1]
    same_ts = [ms(p) for p in sub] == [ms(p) for p in committed]
    contract = (all(pat.match(p.name) for p in committed)
                and all(pat.match(p.name) for p in dense)
                and all(pat.match(p.name) for p in sub))
    ok = same_ts and contract and status in ('ok', 'skipped')
    all_ok = all_ok and ok
    print(video.stem, 'committed', len(committed), 'subsampled', len(sub),
          'same_ts', same_ts, 'contract', contract, 'status', status,
          'OK' if ok else 'FAIL')
print('ALL OK:', all_ok, 'clips:', len(videos))
assert all_ok
PY
```

Pass condition: `ALL OK: True` for all 11 cached demo clips, and every filename
matches `{index:03d}_{ms:07d}.jpg`.

## Rules that bind this protocol

Rules 1, 4, 5, 7, 9, 10, 12 from `CLAUDE.md`. In particular: equal frame budget in every comparison (rule 4), per-domain reporting (rule 5), reproduce the hit-centric baseline ourselves (rule 7), temperature 0 with fixed seeds (rule 9), every reported number has a manifest row (rule 10).

## Baseline to beat (e06, Qwen3-VL-8B, 448 px)

| Domain | Accuracy | Frames/q |
|---|---|---|
| Count | 40.7 | 20.31 |
| Action | 24.5 | 11.12 |
| Position | 20.2 | 10.62 |
| Cognition | 48.5 | 15.72 |
| Overall | 33.7 | 13.99 |
```

Wait I accidentally put Cognition Frames/q 48.5 instead of 15.72. Need fix. Let's correct.<|end|><|start|>start<|channel|>final<|message|>Oops, typo in Cognition frames/q. Fix.<|end|><|start|>start to=str_replace<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name="path">
docs/PROTOCOL_REVIEW3.md