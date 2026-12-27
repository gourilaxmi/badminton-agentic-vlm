"""Planner -- turns a query into an observation plan.

Roadmap phase 3. The contribution lives here: `spans`, `fps` and `resolution`
are chosen from the question, within a fixed frame budget.
"""
from __future__ import annotations

import json
import pathlib

from bavlm.data.schema import Plan, Span

_PROMPT = (pathlib.Path(__file__).parent / "prompts" / "planner.txt").read_text()


def build_prompt(question: str, duration: float, budget: int, history: str = "") -> str:
    return _PROMPT.format(question=question, duration=duration, budget=budget,
                          history=f"\nPrevious rounds:\n{history}" if history else "")


def parse(raw: str, budget: int, duration: float | None = None) -> Plan:
    """Parse the planner's JSON reply into a Plan, clamped to the budget.

    Raises ValueError when the reply is not valid JSON or has no usable span;
    the loop then makes one deterministic repair retry (W3 task 1).
    """
    try:
        obj = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    except (AttributeError, ValueError, json.JSONDecodeError) as e:
        raise ValueError(f"planner reply is not valid JSON: {e}") from e
    if not isinstance(obj, dict):
        raise ValueError("planner reply is not a JSON object")
    raw_spans = obj.get("spans")
    if not isinstance(raw_spans, list) or not raw_spans:
        raise ValueError("planner reply has no spans")
    spans: list[Span] = []
    for pair in raw_spans:
        try:
            a, b = float(pair[0]), float(pair[1])
        except (TypeError, ValueError, IndexError, KeyError) as e:
            raise ValueError(f"bad planner span {pair!r}: {e}") from e
        if duration is not None:
            a = max(0.0, min(float(duration), a))
            b = max(0.0, min(float(duration), b))
        if b <= a:
            raise ValueError(f"empty planner span {pair!r}")
        spans.append(Span(a, b))
    res = str(obj.get("resolution", "low")).lower()
    crop = str(obj.get("crop", "full")).lower()
    plan = Plan(
        what=str(obj.get("what", "")).strip() or "inspect the rally",
        spans=spans,
        fps=max(0.1, min(float(obj.get("fps", 2.0)), 25.0)),
        resolution="high" if res == "high" else "low",
        crop=crop if crop in ("full", "player", "net", "rear") else "full",
        use_pose=bool(obj.get("use_pose", False)),
        budget=budget,
    )
    # the budget is a hard cap -- thin fps rather than trusting the model
    est = max(1, plan.estimated_frames())
    if est > budget and est > 0:
        plan.fps = plan.fps * budget / est
    return plan
