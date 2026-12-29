# Demo run book — agentic loop, Review 2

Operational checklist for the loop demo. The *narrative* (what to say, in what
order, and what a hostile reviewer will ask) is in
[DEMO_LOOP.md](DEMO_LOOP.md); this file is only about **running it without
surprises**.

One command does everything:

```bash
python scripts/05_loop_demo.py --fetch --sheet --slide 4
```

It prints ten traced questions, then writes three artifacts:

| Artifact | Used for |
|---|---|
| `results/loop_demo_slide.md` | the deck's two-row table + the two side boxes, generated |
| `results/loop_demo_sheet.png` | the visual: every frame each round looked at |
| `results/loop_demo_traces.jsonl` | the receipts, if someone disputes a number |

**Always run from the repository root.** The script resolves `data/`,
`demo_clips/` and `results/` relative to its own location, but the clip you open
in step 1 is `demo_clips/videos/video_000851.mp4` relative to where you are.

---

## 1 · T-24h — cold run, with internet (~1 min)

```bash
cd <repo>
python scripts/05_loop_demo.py --fetch --sheet --slide 4
```

Expected tail (numbers are deterministic; if yours differ, stop and read §6):

```
traces  -> results/loop_demo_traces.jsonl (10)
slide   -> results/loop_demo_slide.md (trace #4: hitting_comment2_updated/video_000851)
sheet   -> results/loop_demo_sheet.png (video_000851, rounds 2, frames 34)
```

`--slide 4` is the question already printed on the deck (`hitting comment`,
`video_000851`, cognition). It is also the default when you omit `--slide`; keep
the flag anyway so the pick is explicit in what you type.

Then commit the three artifacts (the clips and frame cache are gitignored, so
nothing large goes in):

```bash
git add results/loop_demo_slide.md results/loop_demo_traces.jsonl results/loop_demo_sheet.png
git commit -m "results: loop demo v3 (15 fps cache, real frames)"
git status --porcelain results/loop_demo_* docs/DEMO_*.md   # want: nothing
```

The last line is not decoration. Until it prints nothing, the fallback in §5
("present the committed artifacts") does not exist — the numbers are only on your
disk.

Why the cache is 15 fps and not 6: at 6 fps this 2.8 s clip has 17 frames, fewer
than the 25-frame budget, so round 1 saw the whole cache and round 2 (5 frames)
added nothing. Measured, same plans: 6 fps gives 17 + 5 with 0 new frames, 15 fps
gives 21 + 13 with **7 new**. Do not "improve" this on the day.

---

## 2 · Readiness check — 5 seconds, run it before you leave

```bash
python -c "import PIL, cv2; print('PIL', PIL.__version__, 'cv2', cv2.__version__)"
python -m pytest tests/test_agent_loop.py tests/test_loop_sheet.py tests/test_demo_qa.py -q
ls demo_clips/frames/video_000851 | wc -l
python scripts/07_demo_qa.py --list | head -3      # "5 fixed questions from demo_questions.json"
```

Expected on this machine:

```
PIL 12.0.0, cv2 4.12.0
25 passed in ~0.3s
42
5 fixed questions from demo_questions.json
```

Any of those wrong, fix it now (§6). `cv2` is needed to *build* the cache;
`PIL` is needed to *draw* the sheet. Neither is needed to show the committed
PNG.

---

## 3 · T-30 min — warm run, offline, and stage the screen

Pull the plug on the network — that is the point of this run:

```bash
python scripts/05_loop_demo.py --sheet --slide 4 --frames demo_clips/frames
```

Takes ~1.5 s and prints the same table (`frames 34`, `354 total`). One cosmetic
difference: the footer line in `results/loop_demo_slide.md` becomes
`*frame cache: demo_clips\frames at 15 fps*` instead of the revision note. Both
are honest; if you want the committed wording back, re-run with `--fetch` while
you still have wifi.

Then arrange the screen, in this order:

1. Terminal, font zoomed **two steps** (`Ctrl` + `+`), scrolled to the top.
2. The clip: `demo_clips/videos/video_000851.mp4` queued in the player, not playing.
3. `results/loop_demo_slide.md` open in an editor with **word wrap on** (the table is wide).
4. `results/loop_demo_sheet.png` open in an image viewer, full screen.
5. Deck on the slide *before* slide 11, table filled in from §4.

Do not open the JSONL on stage. It exists for questions after the talk.

---

## 4 · On stage — 4 minutes

| # | Do this | Audience sees | Takes |
|---|---|---|---|
| 1 | Play the clip twice | 2.8 s of one FBBench rally | 30 s |
| 2 | Type the command from §3 (offline form) | 10-row table, every row `re-plan -> ok` | 40 s |
| 3 | Switch to the generated table | plan → evidence → reflection → answer | 90 s |
| 4 | Switch to the contact sheet | 21 ticks across 2.8 s, then 13 inside 0.84 s | 60 s |
| 5 | Back to the deck | the two boxes | 20 s |

The exact command to type in step 2:

```bash
python scripts/05_loop_demo.py --sheet --slide 4 --frames demo_clips/frames
```

**If the panel asks "do it on another clip"**, switch to the single-clip mode
(see §6 of [DEMO_LOOP.md](DEMO_LOOP.md)) — five fixed questions on whatever video
you name, printed as question, options, answer, citations:

```bash
python scripts/07_demo_qa.py video_000201 --verbose
```

`--slide` is the **0-based** index of the trace: `4` is the fifth row of the
table, the `hitting comment` (cognition) question on `video_000851` — the same
question the deck prints. Omitting the flag gives the same trace (the default is
the first cognition one); `--slide 3` would show a different clip and question.
Rehearse with the exact command above.

Say these two things, in this order, before any questions:

> "The loop code, the frame selection, the budget and the citations are real. The
> plan, the observation and the reflection are answered by a mock, so nothing
> here is an accuracy claim."

> "Seven of round two's thirteen frames are frames round one never saw — that is
> the number the loop is for."

---

## 5 · Failure ladder

Work down the list; each line is a complete fallback, not a partial one.

| Symptom | Cause | Do this |
|---|---|---|
| Table prints `frames 0` everywhere | no frame cache found | you skipped `--frames` or are in the wrong directory: re-run with `--frames demo_clips/frames` from the repo root |
| `ModuleNotFoundError: cv2` | cache not built, and cv2 missing | show the committed PNG and md; do **not** try to pip install on stage |
| `ModuleNotFoundError: PIL` | same, for the sheet | run without `--sheet`: table and md still generate |
| `python` not found (Windows) | launcher name | use `py -3 scripts/05_loop_demo.py ...` |
| Fetch hangs / wifi down | network | add `--frames demo_clips/frames`, drop `--fetch` (§3 command) |
| Table shows the `hitting count` question on `video_000651` | you ran `--slide 3` | re-run with `--slide 4` to match the deck |
| Sheet opens blank or cropped | viewer, not the file | open `results/loop_demo_sheet.png` directly (and make sure §1's commit ran) |
| Someone disputes a number | — | open `results/loop_demo_traces.jsonl`, line 4 is the slide trace |

Worst case: **present the committed artifacts and skip the terminal.** That is
what §1's commit is for — the demo can fail and the slide still works. A live run
is a bonus, not the evidence.

---

## 6 · If the numbers differ from §1

They should not — the question pick and the mock are both deterministic. If they
do, one of these is true:

- the frame cache was rebuilt at a different fps: `--fps` must be `15` and the
  cache rebuilt (`rm -rf demo_clips/frames`, then re-run with `--fetch`);
- `data/fbbench` is a different revision: check `results/MANIFEST.md` for
  `ff86093a...`;
- the script changed since the artifacts were committed: `git diff --stat
  scripts/05_loop_demo.py` and re-run the tests.

Do not hand-edit the generated markdown or PNG for the slide. If the run is
right, the artifact is right; if it is wrong, fix the run.

---

## 7 · After the talk

Nothing to record: this run already has a row (`e07_loop_demo v3`,
`results/MANIFEST.md`) and it says *no accuracy claimed*. The demo is a
mechanism demonstration; the numbers that get quoted are the single-shot
zero-shot ones from Chapter 6.

To leave the repo clean after a rehearsal:

```bash
git checkout -- results/loop_demo_slide.md results/loop_demo_traces.jsonl   # if you only wanted the talk
git status -sb
```
