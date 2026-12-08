#!/usr/bin/env python3
"""Review-2 loop demonstration: plan -> evidence -> reflection -> round 2.

QUALITATIVE ONLY -- the deliverable is the trace, not an accuracy number
(ROADMAP Day 6; HANDOVER step 5). Planner, observer and reflector run against
the deterministic mock (src/bavlm/agent/mock.py), so this runs on a laptop with
no GPU; the SAME loop runs against real backends in roadmap phase 3
(scripts/03_run_agent.py, a stub by design until then).

Three ways to run it, in increasing order of what the audience can see:

    python scripts/05_loop_demo.py                       # questions only, no frames
    python scripts/05_loop_demo.py --fetch               # + download the 10 clips,
                                                         #   build a 15 fps frame cache
    python scripts/05_loop_demo.py --fetch --sheet        # + a contact sheet PNG

`--frames` points at an existing cache instead of fetching. Clips come from
FBBench, which ships one clip per question, at the revision recorded in
results/MANIFEST.md -- rule 1 stays intact because nothing here is scored.

Question selection is the notebook's round-robin over the 12 sub-tasks,
deterministic, first n -- every teammate's run shows the same clips.

Writes results/loop_demo_traces.jsonl (all traces), results/loop_demo_slide.md
(one trace formatted for the slide) and, with --sheet, results/loop_demo_sheet.png.

The cache is 15 fps on purpose: at 6 fps a 2-5 s FBBench clip has fewer frames
than the 25-frame budget, so round 1 sees the entire cache and the second look
can only repeat frames it already saw. A budget that does not bind demonstrates
nothing about allocation.
"""
from __future__ import annotations

import argparse
import datetime
import itertools
import json
import pathlib
import sys
from dataclasses import asdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from bavlm.agent import observer                        # noqa: E402
from bavlm.agent.loop import AgentLoop                   # noqa: E402
from bavlm.agent.mock import MockAgentBackend            # noqa: E402
from bavlm.data.schema import Plan, Span                 # noqa: E402
from bavlm.eval.fbbench import extract_choice, load_questions  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "results"

# pinned so a demo two weeks later shows the same clips (MANIFEST.md, rule 10)
FBBENCH_REPO = "Moujuruo/FineBadmintonBenchmark"
FBBENCH_REVISION = "ff86093a51efdf9a243a0635704952d404e99e52"
CLIP_PATTERN = "hf_video_clips_qa/{clip_id}.mp4"


def round_robin(qs, n: int):
    """Spread the demo over every sub-task; deterministic, so all teammates
    show the same 10 clips (same convention as the e01-e06 runs)."""
    by_sub: dict = {}
    for q in qs:
        by_sub.setdefault(q.subtask, []).append(q)
    order = [q for grp in itertools.zip_longest(*by_sub.values()) for q in grp if q]
    return order[:n] if n else order


def _plan_line(p: dict) -> str:
    # asdict() turns Spans into dicts, so unpack by key, not position
    spans = ", ".join(
        f"{sp['start']}-{sp['end']}" if isinstance(sp, dict) else f"{sp[0]}-{sp[1]}"
        for sp in p["spans"])
    return (f"**Plan** -- seek `{p['what']}`  \n"
            f"spans [{spans}] @ {p['fps']} fps · resolution {p['resolution']} · "
            f"crop {p['crop']} · budget {p['budget']} frames")


def _spans_txt(p: dict) -> str:
    return ", ".join(
        f"{sp['start']:g}s-{sp['end']:g}s" if isinstance(sp, dict)
        else f"{sp[0]:g}s-{sp[1]:g}s"
        for sp in p["spans"])


def density_label(plan: dict, n_frames: int) -> str:
    """'8.93 fps asked / 7.5 shown' -- a rate is per second, a count is not.

    Printing only the requested fps reads as "25 fps but FEWER frames?": a narrow
    window at a high rate can hold fewer frames than a wide window at a low one
    (0.84 s x 25 fps = 21 asked, 13 available). When the cache cannot supply the
    asked rate the gap is stated here rather than left for the audience.
    """
    total = sum(max(0.0, s["end"] - s["start"]) for s in plan["spans"])
    asked = float(plan["fps"])
    if total <= 0 or not n_frames:
        return f"@ {asked:g} fps"
    eff = n_frames / total
    if abs(eff - asked) < 0.05:
        return f"@ {asked:g} fps"
    return f"@ {asked:g} fps asked / {eff:.1f} shown"


def _short(text: str, n: int = 52) -> str:
    text = (text or "").replace("|", "/").strip()
    return text if len(text) <= n else text[: n - 1].rstrip() + "..."


def _slide_table(trace, ev: dict, frames_root, fps: float | None) -> list[str]:
    """The deck's two-row table, generated from the trace instead of typed by hand.

    Same columns the slide already has (plan / evidence returned / reflection), so
    a number on screen cannot drift from the JSONL: change the run and the table
    changes with it. `new` counts are what a reviewer will ask about -- a second
    look made only of frames round 1 already saw bought no information.
    """
    fresh: list[int | None] = [None] * len(trace.rounds)
    if frames_root is not None and fps:
        rows = sheet_rows(trace, frames_root, fps)
        fresh = list(new_frames_by_round(rows))

    out = ["| Round | Plan | Evidence returned | Reflection |", "|---|---|---|---|"]
    for i, r in enumerate(trace.rounds):
        p = r["plan"]
        verb = "Scan" if r["round"] == 1 else "Inspect"
        new = f" ({len(fresh[i])} new)" if fresh[i] is not None else ""
        cell_plan = (f"{verb} {_spans_txt(p)} "
                     f"{density_label(p, r['frames_this_round'])}, "
                     f"{p['resolution']} res, {p['crop']} crop<br>"
                     f"{r['frames_this_round']} frames{new}")
        cell_ev = "<br>".join(
            f"`{eid}` {ev[eid].span.start:.2f}-{ev[eid].span.end:.2f}s "
            f"<{ev[eid].hit_type or 'no stroke'}>: {_short(ev[eid].description)}"
            for eid in r["evidence_ids"]) or "(nothing parseable)"
        if r["sufficient"]:
            cites = ", ".join(f"`{c}`" for c in trace.cited) or "(none)"
            cell_refl = (f"Sufficient ({r['confidence']}): answer **{trace.answer}**, "
                         f"citing {cites}")
        else:
            cell_refl = f"Insufficient ({r['confidence']}): {_short(r['missing'], 70)}"
        out.append(f"| {r['round']} | {cell_plan} | {cell_ev} | {cell_refl} |")
    out.append("")

    dropped = [c for r in trace.rounds for c in r.get("dropped_cites", [])]
    span0 = _spans_txt(trace.rounds[0]["plan"])
    span_last = _spans_txt(trace.rounds[-1]["plan"])
    second = ""
    if len(trace.rounds) > 1 and fresh and fresh[-1] is not None:
        second = (f", and {len(fresh[-1])} of round {len(trace.rounds)}'s "
                  f"{trace.rounds[-1]['frames_this_round']} frames were never seen "
                  f"in round 1")
    out += [
        "**What the demo shows**",
        "",
        f"- The loop ran end to end: {len(trace.rounds)} rounds, "
        f"{trace.frames_used} frames total; the 25-frame per-round cap and the "
        f"3-round cap were both respected.",
        f"- Every id the answer cites (`{', '.join(trace.cited) or 'none'}`) is "
        f"evidence the observer actually returned; {len(dropped)} unknown id(s) "
        f"were filtered out before the slide.",
        f"- The re-plan changed the allocation: {span0} -> {span_last}{second}.",
        "",
        "**Protocol issues it exposes**",
        "",
    ]
    asked = max((r["plan"]["fps"] for r in trace.rounds), default=0.0)
    if fps and asked > fps + 1e-9:
        out.append(
            f"- The plan asked for {asked:g} fps but the cache holds {fps:g} fps, so "
            f"density was capped by what was extracted, not by what the agent "
            f"requested -- the clamp is visible only in the frame count. A denser "
            f"cache is needed before the density claim can be tested.")
    else:
        out.append(
            f"- Density is bounded by the {fps:g} fps cache: `select_frames` clamps "
            f"to frames that exist and the clamp shows up only in the frame count.")
    n_rounds = len(trace.rounds)
    out.append(
        f"- Budget is counted **per round**: {trace.frames_used} frames over "
        f"{n_rounds} round{'s' if n_rounds != 1 else ''} against a 25-frame "
        f"single-shot baseline. "
        f"Equalising the TOTAL is a phase-3 decision (rule 4), and the trace records "
        f"the number either way.")
    out += ["", "---", "", "## The same run, in full", ""]
    return out


def _slide(trace, assume_note: str, frames_root=None, fps: float | None = None) -> str:
    """One trace formatted for a slide: plan -> evidence -> reflection -> round 2."""
    lines = [
        "# Agent loop demonstration -- qualitative, mock agent, no accuracy claimed",
        "",
        f"**Question ({trace.domain}):** {trace.question}  ",
        f"**qid** `{trace.question_id}` | **clip** `{trace.clip_id}` | "
        f"**frames used** {trace.frames_used} | **rounds** {len(trace.rounds)}",
        "",
        "**Frames per round:** " + " + ".join(
            str(r["frames_this_round"]) for r in trace.rounds)
        + f" = {trace.frames_used}. The 25-frame cap is *per round*; equalising the "
          "TOTAL against the baseline is a phase-3 decision (rule 4), recorded on the trace.",
        "",
        f"*{assume_note}*",
        "",
    ]
    ev = {e.eid: e for e in trace.evidence}
    lines += _slide_table(trace, ev, frames_root, fps)
    for r in trace.rounds:
        lines.append(f"### Round {r['round']}")
        lines.append(_plan_line(r["plan"]))
        lines.append("")
        lines.append(f"**Observer** -- {r['frames_this_round']} frames shown, evidence:")
        for eid in r["evidence_ids"]:
            e = ev[eid]
            lines.append(f"- `{eid}` {e.to_prompt_line()}")
        lines.append("")
        verdict = "sufficient" if r["sufficient"] else "**insufficient**"
        lines.append(f"**Reflection** -- {verdict} (confidence {r['confidence']})"
                     + (f": {r['missing']}" if r["missing"] else ""))
        lines.append("")
    lines.append(f"### Answer -- {trace.answer}")
    lines.append(f"- cites: {', '.join(f'`{c}`' for c in trace.cited) or '(none)'}")
    lines.append(f"- explanation: {trace.explanation}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------- fetch + cache

def ensure_frames(clip_ids: list[str], clips_dir: pathlib.Path,
                  fps: float, size: int) -> tuple[pathlib.Path, list[str], str]:
    """Download each clip once and build a frame cache beside it.

    Why fetch at all: without frames the trace's `frames used` is 0 and the
    observer's timestamps are a placeholder, which is not something to put in
    front of a reviewer. FBBench ships one clip per question, so this is ~2-5 MB
    per clip instead of the 43 GB match download.

    Returns (frames root, clip ids that failed, note).
    """
    from huggingface_hub import hf_hub_download

    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    from extract_frames import read_frames, save_frames  # same cache contract

    videos = clips_dir / "videos"
    frames_root = clips_dir / "frames"
    videos.mkdir(parents=True, exist_ok=True)
    failed: list[str] = []
    for i, cid in enumerate(clip_ids, 1):
        dest = videos / f"{cid}.mp4"
        if not dest.exists():
            try:
                src = hf_hub_download(FBBENCH_REPO, CLIP_PATTERN.format(clip_id=cid),
                                      repo_type="dataset", revision=FBBENCH_REVISION)
                dest.write_bytes(pathlib.Path(src).read_bytes())
            except Exception as e:                          # noqa: BLE001
                failed.append(f"{cid} ({type(e).__name__})")
                continue
        if not any((frames_root / cid).glob("*.jpg")):
            picked, _src_fps, _method = read_frames(dest, fps)
            if not picked:
                failed.append(f"{cid} (no frames decoded)")
                continue
            save_frames(picked, frames_root / cid, fps, size, quality=88)
        print(f"  clip {i}/{len(clip_ids)} {cid}: "
              f"{len(list((frames_root / cid).glob('*.jpg')))} frames cached")

    note = (f"real frames: {fps:g} fps frame cache of the FBBench clip at revision "
            f"{FBBENCH_REVISION[:8]}, short side {size}px; answers still come from "
            f"the key (mock)")
    if failed:
        note += f"; {len(failed)} clip(s) unavailable: {', '.join(failed)}"
    return frames_root, failed, note


# ---------------------------------------------------------------- contact sheet

BORDER = (0, 170, 0)      # exact RGB on cited frames, so tests can find it
NEW_TICK = (20, 90, 200)  # exact RGB for a frame no earlier round saw
SHEET_PAD, SHEET_GAP, SHEET_HEADER, SHEET_TIMELINE, SHEET_LEGEND = 14, 8, 30, 34, 36


def frame_time(p: pathlib.Path) -> float:
    """Seconds from the cache filename `{index:03d}_{t_ms:07d}.jpg`."""
    parts = pathlib.Path(p).stem.split("_")
    return int(parts[1]) / 1000.0 if len(parts) == 2 and parts[1].isdigit() else 0.0


def cited_frame_times(trace, frames_root: pathlib.Path) -> list[float]:
    """Frame times the answer's evidence actually covers -- what gets bordered.

    Exposed separately so the demo can state it out loud ("the answer points at
    the 3 frames it cited") and so a test can check the border rule without
    reading pixels.
    """
    spans = [e.span for e in trace.evidence if e.eid in set(trace.cited)]
    all_frames = sorted((frames_root / trace.clip_id).glob("*.jpg"))
    return [t for t in (frame_time(p) for p in all_frames)
            if any(s.start <= t < s.end for s in spans)]


def new_frames_by_round(rows) -> list[set[float]]:
    """Frame times per round that no earlier round looked at.

    This is the number that makes the loop worth showing: a second look that
    only re-shows frames from the first round has spent `budget` frames and
    bought nothing. Counting it turns the demo's central claim into something
    the audience can check on the figure instead of taking on trust.
    """
    seen: set[float] = set()
    out: list[set[float]] = []
    for _, picks in rows:
        times = {round(frame_time(p), 3) for p in picks}
        out.append(times - seen)
        seen |= times
    return out


def sheet_rows(trace, frames_root: pathlib.Path, fps: float) -> list[tuple[dict, list[pathlib.Path]]]:
    """(round, frames) pairs, recomputed with the REAL selector.

    Split out from the drawing so it can be tested without pixels: the sheet is
    only honest if each row holds exactly the frames the loop showed, so this
    re-runs `observer.select_frames` on the recorded plan instead of copying the
    selection logic (a copy would drift and quietly show a different run).
    """
    all_frames = sorted((frames_root / trace.clip_id).glob("*.jpg"))
    rows = []
    for r in trace.rounds:
        d = r["plan"]
        plan = Plan(what=d["what"], spans=[Span(s["start"], s["end"]) for s in d["spans"]],
                    fps=float(d["fps"]), resolution=d["resolution"], crop=d["crop"],
                    use_pose=bool(d.get("use_pose", False)), budget=int(d["budget"]))
        picks = observer.select_frames(all_frames, plan, cache_fps=fps)
        if len(picks) != r["frames_this_round"]:  # would mean the sheet is a different run
            print(f"  WARNING round {r['round']}: sheet shows {len(picks)} frames, "
                  f"trace recorded {r['frames_this_round']}")
        rows.append((r, picks))
    return rows


def contact_sheet(trace, frames_root: pathlib.Path, fps: float,
                  dest: pathlib.Path, cols: int = 9, thumb_w: int = 150) -> pathlib.Path:
    """The demo's money shot: which frames each round actually looked at.

    Same clip, same per-round budget, two different allocations -- round 1 is a
    sparse pass over the whole rally, round 2 concentrates on the window it
    asked for.    Frames inside the answer's cited evidence get a green border, so
    the audience can see the answer point at its own evidence; ticks on the
    timeline that no earlier round saw are blue. A legend at the bottom says all
    of that, because the figure travels into the report without us.
    """
    from PIL import Image, ImageDraw, ImageFont

    def font(sz: int):
        for name in ("arial.ttf", "DejaVuSans.ttf"):
            try:
                return ImageFont.truetype(name, sz)
            except OSError:
                continue
        return ImageFont.load_default()

    all_frames = sorted((frames_root / trace.clip_id).glob("*.jpg"))
    times = {p: frame_time(p) for p in all_frames}
    cited = set(round(t, 3) for t in cited_frame_times(trace, frames_root))

    pad, gap, head, tl = SHEET_PAD, SHEET_GAP, SHEET_HEADER, SHEET_TIMELINE
    row_w = cols * thumb_w + (cols - 1) * gap
    width = pad * 2 + row_w
    rows = sheet_rows(trace, frames_root, fps)
    new = new_frames_by_round(rows)

    thumb_h = round(thumb_w * 9 / 16)
    height = pad
    for _, picks in rows:
        height += head + tl + (-(-len(picks) // cols)) * (thumb_h + 18 + gap)
    height += SHEET_LEGEND + pad

    img = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(img)
    f_head, f_cap = font(18), font(13)
    dur = (max(times.values()) + 1.0 / fps) if times else 1.0
    bar_w = width - 2 * pad
    y = pad
    for r, picks in rows:
        plan = r["plan"]
        span_txt = ", ".join(f"{s['start']}-{s['end']}s" for s in plan["spans"])
        verdict = "sufficient" if r["sufficient"] else "insufficient -> re-plan"
        d.text((pad, y), f"Round {r['round']}: {len(picks)} frames "
                         f"({len(new[r['round'] - 1])} new)  "
                         f"[{span_txt}]  {density_label(plan, len(picks))}  |  {verdict}",
               fill="black", font=f_head)
        y += head

        # timeline strip: the allocation itself, legible even when the clip is
        # near-static and the thumbnails look alike (which short rallies do)
        ty = y + 6
        d.rectangle([pad, ty, pad + bar_w, ty + 8], fill=(232, 232, 232))
        for s in plan["spans"]:
            x0 = pad + min(1.0, s["start"] / dur) * bar_w
            x1 = pad + min(1.0, s["end"] / dur) * bar_w
            d.rectangle([x0, ty, x1, ty + 8], fill=(186, 205, 232))
        fresh = new[r["round"] - 1]
        for p in picks:
            x = pad + min(1.0, times[p] / dur) * bar_w
            # blue = this round bought information; black = a repeat look
            d.line([x, ty - 4, x, ty + 12],
                   fill=NEW_TICK if round(times[p], 3) in fresh else (20, 20, 20),
                   width=2)
        d.text((pad, ty + 14), f"0.0s", fill=(90, 90, 90), font=f_cap)
        d.text((pad + bar_w - 34, ty + 14), f"{dur:.1f}s", fill=(90, 90, 90), font=f_cap)
        y += tl

        for i, p in enumerate(picks):
            x = pad + (i % cols) * (thumb_w + gap)
            yy = y + (i // cols) * (thumb_h + 18 + gap)
            from PIL import ImageOps

            im = ImageOps.pad(Image.open(p).convert("RGB"), (thumb_w, thumb_h),
                              color=(25, 25, 25), method=Image.BICUBIC)
            img.paste(im, (x, yy))
            t = times[p]
            if round(t, 3) in cited:
                d.rectangle([x - 2, yy - 2, x + thumb_w + 1, yy + thumb_h + 1],
                            outline=BORDER, width=3)
            d.text((x, yy + thumb_h + 2), f"t={t:.2f}s", fill="black", font=f_cap)
        y += (-(-len(picks) // cols)) * (thumb_h + 18 + gap)

    # legend: the figure gets screenshotted into the report, where nobody can ask
    # what green means -- so it says so itself
    ly = height - pad
    x = pad
    d.rectangle([x, ly - 13, x + 16, ly - 1], outline=BORDER, width=3)
    x += 24
    d.text((x, ly - 14), "frame the answer cites", fill=(70, 70, 70), font=f_cap)
    x += 148
    d.line([x, ly - 14, x, ly], fill=NEW_TICK, width=2)
    x += 10
    d.text((x, ly - 14), "tick: first time this round looks there", fill=(70, 70, 70), font=f_cap)
    x += 244
    d.line([x, ly - 14, x, ly], fill=(20, 20, 20), width=2)
    x += 10
    d.text((x, ly - 14), "tick: repeat of an earlier round", fill=(70, 70, 70), font=f_cap)

    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest)
    return dest


# ----------------------------------------------------------------------- main

def _print_trace(index: int, question, trace) -> None:
    """Print the loop mechanics so the terminal demo shows more than a score."""
    answer = extract_choice(trace.answer, question.n_options) or "(none)"
    print(f"\n[{index}] {question.subtask} | {question.clip_id}")
    print(f"    Q: {question.question}")
    for r in trace.rounds:
        p = r["plan"]
        spans = ", ".join(
            f"{s['start']:.2f}-{s['end']:.2f}s" for s in p["spans"])
        verdict = "SUFFICIENT" if r["sufficient"] else "RE-PLAN"
        evidence = ", ".join(r["evidence_ids"]) or "(none)"
        print(f"    R{r['round']} {verdict:<10} | {r['frames_this_round']:2} frames | "
              f"{spans} @ {p['fps']:g} fps | seek: {p['what']}")
        print(f"       evidence: {evidence}")
        if r["missing"]:
            print(f"       missing: {r['missing']}")
    cites = ", ".join(trace.cited) or "(none)"
    print(f"    ANSWER: {answer} (mock key: {question.answer}) | "
          f"total frames: {trace.frames_used} | cites: {cites}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=10, help="number of questions (default 10)")
    ap.add_argument("--frames", type=str, default=None,
                    help="existing frame cache root (frames/<clip_id>/*.jpg)")
    ap.add_argument("--fetch", action="store_true",
                    help="download the demo clips and build the frame cache in --clips-dir")
    ap.add_argument("--clips-dir", type=pathlib.Path, default=ROOT / "demo_clips",
                    help="where --fetch puts videos/ and frames/ (default ./demo_clips)")
    ap.add_argument("--fps", type=float, default=15.0,
                    help="frame-cache fps; must match --frames if both are given "
                         "(default 15: dense enough that the 25-frame budget binds "
                         "on a 2-5 s clip, which a 6 fps cache does not)")
    ap.add_argument("--size", type=int, default=448, help="frame-cache short side (default 448)")
    ap.add_argument("--sheet", action="store_true",
                    help="write results/loop_demo_sheet.png for the slide trace")
    ap.add_argument("--slide", type=int, default=None,
                    help="index of the trace to write as the slide (default: first cognition)")
    args = ap.parse_args()

    questions = load_questions(ROOT / "data" / "fbbench")
    demo = round_robin(questions, args.n)
    frames_root = pathlib.Path(args.frames) if args.frames else None
    note = None

    if frames_root is None and args.fetch:
        print(f"fetching {len(demo)} clips at {args.fps:g} fps, short side {args.size}px")
        frames_root, failed, note = ensure_frames(
            [q.clip_id for q in demo], args.clips_dir, args.fps, args.size)
        if failed:
            demo = [q for q in demo if q.clip_id not in {f.split(" ")[0] for f in failed}]

    if frames_root is None:
        note = ("no frame cache given: frames=[] and duration assumed 10 s; "
                "run with --fetch for real frames and durations")
    elif note is None:
        note = f"frame cache: {frames_root} at {args.fps:g} fps"

    backend = MockAgentBackend(answer_key={q.question: q.answer for q in demo}, seed=7)
    loop = AgentLoop(backend, budget=25, max_rounds=3, clip_fps=args.fps)

    traces = []
    print("=" * 78)
    print("AGENTIC LOOP DEMO | mock backend | no accuracy claimed")
    print(f"questions: {len(demo)} | frame budget: 25 per round | max rounds: 3")
    print("real frame selection + trace plumbing; planner/observer/reflector mocked")
    print("=" * 78)
    for i, q in enumerate(demo):
        frames = q.load_frames(frames_root) if frames_root else []
        tr = loop.run(qid=q.qid, clip_id=q.clip_id, question=q.question,
                      frames=frames, domain=q.domain)
        traces.append(tr)
        _print_trace(i + 1, q, tr)

    OUT.mkdir(exist_ok=True)
    # one JSON object per line: `Trace.to_json` is indented for reading, which
    # is not valid JSONL -- results files here are read line by line
    # encoding="utf-8" explicitly: the default is the locale codec, which on
    # Windows writes cp1252 bytes into a file that is then unreadable as UTF-8
    (OUT / "loop_demo_traces.jsonl").write_text("".join(
        json.dumps(asdict(t), default=str) + "\n" for t in traces), encoding="utf-8")

    if args.slide is None:
        pick = next((i for i, t in enumerate(traces) if t.domain == "cognition"), 0)
    else:
        pick = args.slide
    (OUT / "loop_demo_slide.md").write_text(
        _slide(traces[pick], note, frames_root=frames_root, fps=args.fps),
        encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"traces  -> results/loop_demo_traces.jsonl ({len(traces)})")
    print(f"slide   -> results/loop_demo_slide.md (trace #{pick}: {traces[pick].question_id})")

    if args.sheet:
        if frames_root is None:
            print("sheet   -> skipped (needs --fetch or --frames)")
        else:
            p = contact_sheet(traces[pick], frames_root, args.fps, OUT / "loop_demo_sheet.png")
            print(f"sheet   -> {p.relative_to(ROOT)} ({traces[pick].clip_id}, "
                  f"rounds {len(traces[pick].rounds)}, frames {traces[pick].frames_used})")

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(f"manifest row:\n| {stamp} | e07_loop_demo (qualitative, no accuracy claimed) "
          f"| mock:agent | agentic loop, budget 25/round, max 3 rounds | "
          f"{sum(t.frames_used for t in traces)} total | FBBench n={len(traces)} "
          f"| see git log | loop_demo_traces.jsonl |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
