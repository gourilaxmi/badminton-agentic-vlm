"""Observer -- executes a Plan and returns structured Evidence.

Wraps the VLM backend and the frame cache (roadmap phase 4 adds the pose tool).

Frame selection lives here rather than inside each backend so every round's
frame count is decided in exactly one place and recorded on the Trace: the
project's central claim is "same frames, chosen better" (rule 4), and a count
scattered across backends cannot be audited.

Evidence is structured, never free prose -- `schema.Evidence` is what makes
each observation individually ablatable in the faithfulness study. That
constraint is a design decision (see schema.py), not a convenience.

W3 additions: the plan's `resolution` and `crop` are applied to the frames the
model sees (low = 448 px, high = 720 px; crop boxes are fixed fractions, see
`models.backend.CROP_BOXES`), the true timestamp of every shown frame is passed
explicitly to the backend, and an evidence span the model reports outside the
shown time range is clamped to it and flagged on the Evidence.
"""
from __future__ import annotations

import json
import pathlib

from bavlm.data.schema import Evidence, Plan, Span

_PROMPT = (pathlib.Path(__file__).parent / "prompts" / "observer.txt").read_text()

# Short side sent to the model for each planner resolution choice.
RESOLUTION_SHORT_SIDE = {"low": 448, "high": 720}


def _frame_time(path: str, pos: int, cache_fps: float) -> float:
    """Seconds into the clip. The cache writes `{index:03d}_{t_ms:07d}.jpg`
    (scripts/extract_frames.py), so the timestamp is exact when present; the
    fallbacks assume the cache contract of frames at 1/cache_fps apart."""
    stem = pathlib.Path(path).stem
    parts = stem.split("_")
    try:
        if len(parts) == 2 and parts[1].isdigit():
            return int(parts[1]) / 1000.0
        if stem.isdigit():
            return int(stem) / cache_fps
    except ValueError:
        pass
    return pos / cache_fps


def build_prompt(what: str) -> str:
    """The observer prompt for one round."""
    return _PROMPT.format(what=what)


def select_frames(frames: list[str], plan: Plan, cache_fps: float = 2.0) -> list[str]:
    """Clip frames inside plan.spans, thinned to plan.fps, capped at plan.budget.

    Two rules the selection must not break:
    - never denser than the cache (a 2 fps cache cannot honour 10 fps;
      interpolating would invent frames the uniform baseline never had)
    - never over budget; an over-long selection is subsampled uniformly, the
      same treatment the baseline gives long clips (rule 4)
    """
    if not frames:
        return []
    times = [_frame_time(p, i, cache_fps) for i, p in enumerate(frames)]
    picked: list[str] = []
    seen: set[str] = set()
    for s in plan.spans:
        in_span = [p for t, p in zip(times, frames) if s.start <= t < s.end]
        if not in_span:
            # a span finer than the frame spacing must still look at something:
            # fall back to the single frame nearest the span's midpoint
            mid = (s.start + s.end) / 2.0
            in_span = [min(zip(times, frames), key=lambda tp: abs(tp[0] - mid))[1]]
        for p in in_span:
            if p not in seen:
                seen.add(p)
                picked.append(p)
    if not picked:
        return []
    if plan.fps > 0:
        picked = picked[::max(1, round(cache_fps / plan.fps))]
    if len(picked) > plan.budget:
        stride = -(-len(picked) // plan.budget)  # ceil: uniform, never over
        picked = picked[::stride][: plan.budget]
    return picked


def _as_observation_list(obj) -> list[dict] | None:
    """Accept a list, a wrapper object around a list, or one observation."""
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for key in ("observations", "evidence", "items", "results", "frames"):
            if isinstance(obj.get(key), list):
                return obj[key]
        if any(k in obj for k in ("start", "end", "description")):
            return [obj]
    return None


def parse_observations(raw: str) -> list[dict] | None:
    """The observer's JSON list, or None when the reply carries no JSON.

    None means "parse failure" (the loop may repair-retry); an empty list is a
    valid answer that says the observer found nothing to report.

    The 20-question W3 smoke showed Qwen3-VL often wraps the list in prose or
    a markdown fence, or returns one observation object instead of a list.
    This parser scans for the first decodable JSON value and accepts all those
    shapes instead of failing on the first bracket pair.
    """
    import re

    if not raw:
        return None
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S | re.I)
    candidates = ([fence.group(1).strip()] if fence else []) + [text]
    decoder = json.JSONDecoder()
    for cand in candidates:
        for i, ch in enumerate(cand):
            if ch not in "[{":
                continue
            try:
                obj, _ = decoder.raw_decode(cand[i:])
            except json.JSONDecodeError:
                continue
            rows = _as_observation_list(obj)
            if rows is not None:
                return rows
    # last chance: trailing commas, a common small-model JSON slip
    fixed = re.sub(r",\s*([\]}])", r"\1", text)
    if fixed != text:
        return parse_observations(fixed)
    return None


def _parse_observations(raw: str) -> list[dict]:
    """Compatibility wrapper: unparseable output yields no evidence."""
    return parse_observations(raw) or []


def _span_bounds(times: list[float], duration: float | None = None) -> tuple[float | None, float | None]:
    """The time interval covered by the frames shown in one round."""
    if not times:
        return None, None
    lo = min(times)
    diffs = [b - a for a, b in zip(times, times[1:]) if b > a]
    step = (sum(diffs) / len(diffs)) if diffs else 0.5
    hi = max(times) + step
    if duration:
        hi = min(hi, float(duration))
    if hi <= lo:
        hi = lo + 0.5
    return lo, hi


def evidence_from_items(items: list[dict], times: list[float],
                        duration: float | None = None) -> list[Evidence]:
    """Turn parsed observer rows into Evidence, clamping spans to shown frames.

    A model can report a span outside the times of the frames it was shown
    (W3 task 2). The span is clamped to [first shown frame, last shown frame +
    one step] (and to the clip duration) and the Evidence records both the
    reported span and why it was flagged, so the trace makes the fix visible.
    """
    lo, hi = _span_bounds(times, duration)
    out: list[Evidence] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        try:
            start, end = float(it["start"]), float(it["end"])
        except (KeyError, TypeError, ValueError):
            continue  # one malformed row must not kill the round
        desc = str(it.get("description", "")).strip()
        if not desc:
            continue
        reported = Span(start, end) if end > start else None
        flags: list[str] = []
        if lo is None:
            s, e = start, max(end, start + 1e-3)
            flags.append("no_shown_frames")
        else:
            s = min(max(start, lo), hi)
            e = min(max(end, lo), hi)
            if e <= s:
                step = min(0.5, max(1e-3, hi - lo))
                e = min(hi, s + step)
                if e <= s:
                    s = max(lo, e - step)
            if s != start or e != end:
                flags.append("span_clamped_to_shown_range")
            if not any(s <= t < e for t in times):
                flags.append("span_has_no_shown_frame")
        clamped = bool(s != start or e != end)
        conf = it.get("confidence")
        try:
            conf = None if conf is None else min(1.0, max(0.0, float(conf)))
        except (TypeError, ValueError):
            conf = None
        out.append(Evidence(
            span=Span(s, e),
            description=desc,
            court_region=it.get("court_region") or None,
            hit_type=it.get("hit_type") or None,
            confidence=conf,
            source="vlm",
            reported_span=reported,
            clamped=clamped,
            flags=flags,
        ))
    return out


def execute(plan: Plan, frames: list[str], backend, cache_fps: float = 2.0,
            duration: float | None = None) -> tuple[list[str], list[Evidence]]:
    """Run one observation round: select frames, ask the VLM, parse.

    Returns (frames actually shown, evidence found). Evidence comes back
    without eids -- the loop assigns them so ids stay stable across rounds and
    citations can point at any round's observations.
    """
    selected = select_frames(frames, plan, cache_fps=cache_fps)
    times = [_frame_time(p, i, cache_fps) for i, p in enumerate(selected)]
    side = RESOLUTION_SHORT_SIDE.get(plan.resolution, 448)
    raw = backend.generate(selected, build_prompt(plan.what),
                           short_side=side, crop=plan.crop, timestamps=times)
    items = parse_observations(raw) or []
    return selected, evidence_from_items(items, times, duration)
