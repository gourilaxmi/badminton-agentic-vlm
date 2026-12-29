# Demo: the agentic perception loop (Review 2)

**Running it on the day:** [DEMO_RUNBOOK.md](DEMO_RUNBOOK.md) — pre-flight,
readiness check, offline command, failure ladder. This file is the talk track.

You already have the shape of this on deck slide 11 ("Agent Loop Demonstration"):
the four-box diagram, one question, a two-round table, and two side boxes. This
run fills that table with numbers from the **same clip and the same question the
slide already prints** — `hitting comment`, `video_000851`, cognition — so slide
11 needs its numbers swapped, not its question.

**There is no VLM in this demo.** No weights are loaded, no GPU is used, and the
answers are not vision. That is a design decision, not a shortcut, and it is the
first thing to say out loud.

| Layer | In this demo |
|---|---|
| The loop (`agent/loop.py`) | **real** — plan, select frames, observe, reflect, re-plan, cap at 3 rounds |
| Frame selection (`observer.select_frames`) | **real** — real cached frames of a real FBBench clip, span- and budget-clamped |
| Evidence ids, citation filter, trace | **real** — ids assigned once, citations checked against them, `dropped_cites` recorded |
| Planner text, observer descriptions, sufficiency verdict, answer | **mocked** — `agent/mock.py` answers the three prompts with deterministic JSON |

The mock sits at exactly the call site a model would occupy:
`backend.generate(frames, prompt)`. The loop cannot tell the difference, which is
why one constructor argument swaps it:

```python
backend = MockAgentBackend(answer_key=key)                        # today
backend = build_backend({"hf_id": "Qwen/Qwen2.5-VL-7B-Instruct"})   # phase 3, Kaggle
```

It is not a script of the answer either: it *reads* the prompt. Given a 2.8 s
rally it plans `[0.0-2.8] @ 8.93 fps`; given 4.7 s, `[0.0-4.7] @ 5.32 fps`
(same 25-frame budget). It stamps its observations from the timestamps of the
frames actually selected, and it calls the round sufficient only once real
evidence ids exist. So the *inputs* to the loop are genuine; the judgement is the
only stand-in — and the answer letter comes from an answer key, which is why no
accuracy may be claimed.

| File | What it is |
|---|---|
| `results/loop_demo_slide.md` | the deck's table + both side boxes, generated from the trace |
| `results/loop_demo_sheet.png` | contact sheet: every frame each round looked at |
| `results/loop_demo_traces.jsonl` | all 10 traces, one JSON object per line |
| `demo_clips/videos/*.mp4` | the 10 clips, downloaded once (gitignored) |
| `demo_clips/frames/*/` | 15 fps, 448 px frame cache (gitignored) |

---

## 0. Prep — do this tonight, with internet

```bash
python scripts/05_loop_demo.py --fetch --sheet --slide 4
```

First run: ~1 min (10 clips, ~31 MB, one HTTP request each, then 780 frames at
15 fps). Later runs: ~2 s — nothing is re-downloaded, the question pick is
deterministic, so your screen matches the committed artifacts exactly (commit
them once, per §1 of the run book — until then they exist only on your disk).

`--slide 4` is the cognition trace on `video_000851`, i.e. the question already
on slide 11. It is also what you get with no `--slide` at all (the default is the
first cognition trace), so the flag is there to make the pick explicit rather
than to change it.

Expected tail:

```
 4 hitting comment                  rounds re-plan -> ok      frames 34  evidence 4  answer B gold B
 ...
traces  -> results/loop_demo_traces.jsonl (10)
slide   -> results/loop_demo_slide.md (trace #4: hitting_comment2_updated/video_000851)
sheet   -> results/loop_demo_sheet.png (video_000851, rounds 2, frames 34)
```

Then confirm the loop still behaves, on any laptop, no GPU, no network:

```bash
python -m pytest tests/test_agent_loop.py tests/test_loop_sheet.py -q   # 15 passed
```

**Why 15 fps and not 6.** At 6 fps this 2.8 s clip has 17 frames, fewer than the
25-frame budget, so round 1 sees the entire cache and round 2 — 5 frames inside
its 0.84 s window — adds **zero** new frames. Same plans, same clip:
6 fps gives 17 + 5 (0 new), 15 fps gives 21 + 13 (**7 new**). If someone asks why
the cache is dense, that is the answer, and it is measured, not argued.

---

## 1. What you show, in order (about four minutes)

| # | On screen | Say, roughly |
|---|---|---|
| A | the clip, played twice | "2.8 seconds of one rally, 30 fps, one clip from FBBench" |
| B | terminal: the 10-row run | "same loop, ten different sub-tasks, every one re-plans then stops" |
| C | deck slide 11, table filled | "round 1 scans the whole rally, round 2 inspects the moment it named, then it answers and cites" |
| D | `results/loop_demo_sheet.png` | "and here is where it actually looked — 21 frames over 2.8 s, then 13 inside 0.84 s, 7 of them new" |
| E | one line | "judgement is mocked; the loop, the budget and the citations are real" |

## 2. Step by step, with the words

### A. The clip (30 s)

Open `demo_clips/videos/video_000851.mp4` (H.264, 1280×720, 2.8 s) and play it
twice. Any player handles it.

> "This is the clip. The question on the slide is: *for the last shot of the
> bottom player in this rally, which evaluation best matches the actual
> performance?* A single-shot baseline gets ~25 frames, chosen uniformly, and
> answers once."

### B. The loop runs (40 s)

```bash
python scripts/05_loop_demo.py --fetch --sheet --slide 4
```

> "Same budget. Round one: a scan across the whole rally, 21 frames. The observer
> returns one observation — the rally ends with the shuttle landing in court —
> which cannot answer 'what was the last shot'. The reflector says exactly that.
> Round two: it asks for the moment around contact at full resolution, 13 frames,
> seven of which round one never saw. Then it answers and cites two observations."

Point at the `rounds re-plan -> ok` column: ten question types, same two-round
shape, no per-question code path.

### C. The slide table (90 s)

Open [results/loop_demo_slide.md](../results/loop_demo_slide.md). The top of the
file is the deck's slide, regenerated from the trace:

| Round | Plan | Evidence returned | Reflection |
|---|---|---|---|
| 1 | Scan 0s–2.8s @ 8.93 fps asked / **7.5 shown**, low res, full crop · **21 frames (21 new)** | `e1` the rally ends with the shuttle landing in court | Insufficient (0.55): whole-rally pass too sparse — seek the moment denser |
| 2 | Inspect 1.12s–1.96s @ 25 fps asked / **15.5 shown**, **high** res, full crop · **13 frames (7 new)** | `e2` 1.26–1.66s net shot · `e3` 1.58–1.98s drop · `e4` 1.91–2.31s smash | Sufficient (0.82): answer **B**, citing `e3`, `e4` |

Read it as four blocks, letting each land:

1. **Plan** — "the rally outcome, coarse, across the whole rally", span
   `[0.0-2.8]`, 8.93 fps. The agent cannot see the video; it decides *where* to
   look and at what density.
2. **Observer** — structured evidence, not prose: `e1 [0.00-3.17s] rally ends
   with the shuttle landing in court`. Each item is individually ablatable, which
   is what makes the faithfulness study possible in Review 4.
3. **Reflection** — `insufficient (0.55)`: "the whole-rally pass is too sparse to
   separate the moments that matter". This is the contribution: the re-plan is
   conditioned on the question, and it names what is missing.
4. **Answer** — `B`, citing `e3`, `e4` (drop, smash), explanation referencing only
   those two. Note the second round also switched resolution to **high**: the
   agent spends a different *kind* of budget once it knows where to look.

Below the table the file prints the two side boxes, computed rather than typed:
*What the demo shows* (2 rounds, 34 frames, every cited id real, the allocation
changed, 7 new frames) and *Protocol issues it exposes* (asked 25 fps, cache is
15 fps; budget is per round). If the trace changes, those sentences change.

### D. The contact sheet (60 s)

Open [results/loop_demo_sheet.png](../results/loop_demo_sheet.png). It is not a
video player and not a summary graphic: **every thumbnail is one frame the loop
actually fed to the observer, in the order it showed them**, cropped to 16:9 at
448 px. Round 1 is the first line, round 2 the second; the strip above each line
is the clip's timeline.

How to read it, in the order you would explain it:

| Element | What it is | What to say |
|---|---|---|
| Header `Round 1: 21 frames (21 new) [0.0-2.8s] @ 8.93 fps` | frames shown, frames no earlier round saw, the span asked for, the density asked for | "it asked for the whole rally at 8.9 fps and got 21 frames" |
| Pale blue bar | the span that round's plan asked for | "this is the *request*, drawn on the clip's own time axis" |
| Black tick | a frame that repeats an earlier round | "it spent a frame to look again" |
| **Blue tick** | a frame no earlier round saw | "this is the information it bought" |
| Caption `t=1.73s` | where that frame sits in the clip | "the second look is here, at contact" |
| Green border | frame inside the span of evidence the answer cites | "the answer points at these" |
| Legend (bottom) | the colour code, printed on the figure | — |

Round one puts 21 ticks across the whole 2.8 s (7.5 fps effective, because the
cache is thinned by the plan's 8.93 fps). Round two puts 13 ticks inside 0.84 s
(15 fps effective, i.e. every cached frame in that window), 7 of them new, and
the cited evidence sits inside that cluster. That picture is the Review-2
argument in one frame: *same frames, allocated by the question* — a picture of a
run, not a mock-up.

**Two questions it invites, and the honest answers.**

- *"The thumbnails look almost identical."* They do — it is one rally, shot from
  a fixed overhead camera, and the players are small. The argument is the ticks,
  not the pixels; say so before someone says it as a criticism.
- *"Green appears in round 1 too — the evidence was already visible."* True: the
  cited spans (1.58-2.31 s) are inside round 1's full-rally span, so six of its
  frames fall there as well. What changed is not *which moment* but *how densely
  and at what resolution* it is examined — round 2 asks `high` resolution too —
  and, critically, the answer cites the round-2 ids (`e3`, `e4`), not the round-1
  observation. With a real observer that distinction carries the faithfulness
  test; with the mock, state it as the mechanism and nothing more.

### E. The honesty line (20 s)

> "Two caveats. The judgement is the mock, so nothing here is an accuracy claim —
> the numbers on the next slide are single-shot zero-shot runs. And the 25-frame
> cap is per round; equalising the *total* against the baseline is a phase-3
> decision, and it is recorded on the trace."

### Why the model is mocked and not run on this laptop

Someone will ask. The answer is arithmetic, not laziness:

| | |
|---|---|
| This laptop | RTX 3050 Laptop, **6 GB** VRAM |
| Qwen2.5-VL-3B, fp16 | ~7.5 GB of weights — does not fit |
| Qwen2.5-VL-7B / Qwen3-VL-8B, fp16 | ~16.6 GB — RAM, minutes per question |
| Kaggle T4 x2 | 2 x 16 GB, the configuration every number in Chapter 6 came from |

> "A 3B in 4-bit would fit, and it would answer one clip in about half a minute —
> but it is a different precision from the runs behind these numbers, so it could
> demonstrate the model and could not contribute a result. The demo is about the
> loop; the loop is real code and runs on the laptop. The model runs on Kaggle,
> fp16, exactly as reported."

That is also the honest version of rule 4 and rule 9: mixing precisions and
calling it a comparison is the failure mode the rules exist to prevent.

## 3. Showing the numbers you actually claim

Keep the two things visibly separate; a reviewer's first question is whether the
demo is evidence for the accuracy table.

- **Demo = mechanism.** `loop_demo_sheet.png` + the trace. Claims: the loop
  re-plans, the second look is narrower and half-new, citations point at real
  evidence ids.
- **Numbers = single-shot zero-shot.** Chapter 6 tables, from
  `results/e06_full_Qwen3-VL-8B-Instruct.jsonl` (2,413 questions): 33.7% overall,
  per domain 40.7 / 24.5 / 20.2 / 48.5, always-A floor 27.9. Every one has a row
  in [results/MANIFEST.md](../results/MANIFEST.md); the demo's row is
  `e07_loop_demo v3` and it says *no accuracy claimed* in the row itself.

The one sentence that joins them:

> "The loop is demonstrated, not measured. Review 3 is where it gets a score, at
> equal total frames, training-free first."

## 4. If it misbehaves on the day

| Problem | Do this |
|---|---|
| No wifi / fetch hangs | drop `--fetch`: `python scripts/05_loop_demo.py --sheet --slide 4 --frames demo_clips/frames` (cache is local). With no cache at all it still runs but prints `frames 0` — do not show that to a reviewer. |
| Terminal font too small | zoom the terminal; the 10-row table is the point, not the code |
| Run takes longer than you want | it is 2 s warm; start it before you switch slides |
| Asked "is that a real model?" | "No. There is no VLM here: `agent/mock.py` answers the planner, observer and reflector prompts with deterministic JSON, and the answer comes from a key. What is real is the loop, the frame selection against real cached frames, the budget clamp, and the citation checking." |
| Asked "so why is it real, then?" | "Because the mock sits where the model sits — `backend.generate(frames, prompt)` — and it reacts to the prompt: different rally length, different span and fps. Swapping it for Qwen is one constructor argument; that is phase 3." |
| Asked "why not run the model on this laptop?" | "6 GB of VRAM against 7.5 GB for the 3B in fp16, 16.6 GB for the 7B. A 4-bit 3B would fit but is a different precision from the fp16 T4 runs these numbers come from — it could show the model, not contribute a result." |
| Asked "why is every answer correct?" | "Because the mock reads the key, exactly like oracle mode in the MCQ tests. A real run scores ~33.7% zero-shot; that gap is the Review-3 target." |
| Asked "why only 2 rounds?" | "AVP found gains saturate at three; the cap is 3 and the loop stops as soon as the reflector is satisfied." |
| Asked "why 13 frames in round 2, not 25?" | "The window is 0.84 s at 15 fps, so only ~13 frames exist there. The plan asked 25 fps and got what the cache had — that clamp is in the slide's protocol box." |
| Asked "25 fps is more than 8 fps, so why does round 2 have *fewer* frames?" | "Because fps is a rate and frames are a count: frames = rate x window. Round 1 is 2.8 s at ~7.5 fps (21 frames); round 2 is 0.84 s at ~15.5 fps (13 frames). Twice the density, a third of the duration, so fewer frames but more frames *per second* — and 7 of the 13 are new. That is why the header prints both the rate asked for and the rate actually shown." |
| Asked "so is round 2 denser?" | "Inside the window: 25 fps requested, 13 frames over 0.84 s instead of 21 over 2.8 s, at high resolution, and 7 of them are new. What it cannot show is a *total* saving — that is the equal-total-frames run in Review 3." |

## 5. One clip, five questions (optional mode)

When someone asks "what does it do on *that* clip", or when you want to walk the
panel through five question types on one rally, use the single-clip entry point.
It takes the video name as an argument and asks a fixed bank of five questions:

```bash
python scripts/07_demo_qa.py video_000851            # .mp4 optional
python scripts/07_demo_qa.py video_000851 --verbose  # + every round of the loop
python scripts/07_demo_qa.py video_000999 --fetch    # download just that clip
python scripts/07_demo_qa.py --list                  # print the bank
```

The bank is [demo_questions.json](../demo_questions.json) at the repo root: five
questions, four options each, validated on load (a three-option question would
change what a letter means). It is **ours, not FBBench's** — that release ships
exactly one question per clip, 2,413 clips to 2,413 questions, so "the questions
for this video" is a single question. A fixed bank is also what makes two clips
comparable line by line.

What it prints, per question: the text, the four options, the answer, the mock
key it matched, the round/frame/citation summary, and the explanation. Sample
from `video_000851`:

```
Q1  [count]  How many strokes did the bottom player hit in this rally?
     A. 1 to 2 strokes
     B. 3 to 4 strokes
     C. 5 to 6 strokes
     D. 7 or more strokes
     -> answer: D    [mock key: D]
        rounds 2 | frames 21 + 21 = 42 | cites e5, e6
```

Then a summary table (`Q / domain / answer / key / rounds / frames / cites`) and
two caveat lines: the budget is per round, and the "why" text plus the evidence
spans are the mock's. `--fbbench` adds the clip's own benchmark question as Q6 —
the only question in that run whose gold answer is real.

Answers are `sha256(seed, clip, question)` — stable for rehearsal, different
across clips, never a vision answer. Same honesty rule as everything else here:
mechanism is real, judgement is mocked, no accuracy claimed.

## 6. The flaws you should point at yourself

Two, and both are cheaper to say before a reviewer finds them.

**The mock's evidence spans are sloppy.** Round 1 reports `e1 [0.00-3.17s]` on a
2.8 s clip — the span runs past the end, because the mock derives it from the
first and last frame time plus a margin. A real observer would clamp to the clip.
Harmless for the demo, but it means spans are approximate and only the *cited*
ones matter.

**Contact ordinals restart every round.** Round 1 says "the rally ends…", round 2
reports contacts 1-3 as if it were a fresh count. A count read straight off the
evidence list would therefore double-count across rounds. That is mock judgement,
but it is also a real design question the demo surfaces: **evidence from
different rounds must be de-duplicated before a count is computed.** Fixing it
belongs to phase 3 with the real observer.
