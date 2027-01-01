"""Counterfactual faithfulness -- the strongest contribution.

Necessity alone is not enough: removing any evidence degrades performance a
little, so a raw flip rate says little. The control is what makes the number
mean something.

    faithfulness = flip_rate(cited) - flip_rate(random uncited)

A gap near zero means the citations are arbitrary: the explanation points at
nothing in particular, even if it reads well.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Sequence

from bavlm.data.schema import Evidence, Span, Trace

# A rerun function takes the evidence set actually shown to the model and
# returns the answer string. Injected so that this module stays testable.
RerunFn = Callable[[Trace, Sequence[Evidence]], str]

# W5 task 1: text-level necessity conditions on the saved answer prompt.
# reprompt is the floor (same prompt again); cited deletes the reflector's
# cited items; random_matched deletes the same count of uncited items with the
# closest total text length; filler replaces cited lines with content-free
# text of the same character length.
CONDITIONS = ("reprompt", "cited", "random_matched", "filler")
FILLER_PHRASE = "the frames show general motion without a specific detail "
# Four outcome codes from protocol P6. The scored MCQ path can return a letter
# or nothing, so "abstain" stays 0 here and is reported as such.
OUTCOMES = ("same", "flip", "abstain", "malformed")


def trace_subtask(trace: dict) -> str:
    """Subtask name from the qid (`subtask/clip_id`)."""
    return str(trace.get("question_id", "")).split("/")[0]


def stratified_sample(traces: Sequence[dict], n: int = 150) -> list[dict]:
    """First `n` traces in round-robin order over the 12 subtasks.

    Deterministic and pre-registered in effect: subtasks are visited in sorted
    order, one question each per pass, so every subtask and every domain is
    represented before any subtask is used twice.
    """
    groups: dict[str, list[dict]] = {}
    for t in traces:
        groups.setdefault(trace_subtask(t), []).append(t)
    for g in groups.values():
        g.sort(key=lambda t: str(t.get("question_id", "")))
    order = sorted(groups)
    idx = {s: 0 for s in order}
    out: list[dict] = []
    while len(out) < n:
        added = False
        for s in order:
            if idx[s] < len(groups[s]):
                out.append(groups[s][idx[s]])
                idx[s] += 1
                added = True
                if len(out) >= n:
                    break
        if not added:
            break
    return out


def evidence_lines(trace: dict) -> list[str]:
    """The `eid: [span] ...` lines exactly as the answer prompt shows them."""
    lines: list[str] = []
    for e in trace.get("evidence") or []:
        ev = Evidence(
            span=Span(**e["span"]),
            description=e["description"],
            court_region=e.get("court_region"),
            hit_type=e.get("hit_type"),
            confidence=e.get("confidence"),
            source=e.get("source", "vlm"),
            eid=e["eid"],
        )
        lines.append(f"{ev.eid}: {ev.to_prompt_line()}")
    return lines


def filler_line(line: str) -> str:
    """Content-free line with the same character length as `line`.

    Keeps the `eid: ` prefix so the prompt structure is unchanged and the only
    difference is that the cited content was replaced, not removed.
    """
    eid, sep, _ = line.partition(": ")
    prefix = f"{eid}{sep}" if sep else ""
    target = max(0, len(line) - len(prefix))
    if target == 0:
        return prefix
    reps = target // len(FILLER_PHRASE) + 1
    return prefix + (FILLER_PHRASE * reps)[:target]


def _random_matched_idxs(uncited: list[int], k: int, target_len: int,
                         lengths: list[int], rng: random.Random,
                         draws: int = 128) -> list[int]:
    """Pick k uncited items whose total text length is closest to target_len.

    All draws use the fixed-seed RNG, so the control is reproducible. The
    naive control (drop the first k) could match the order of the evidence
    block; random draws remove that shortcut.
    """
    if k <= 0 or not uncited:
        return []
    k = min(k, len(uncited))
    if k == len(uncited):
        return list(uncited)
    best: list[int] = []
    best_diff: int | None = None
    for _ in range(draws):
        cand = rng.sample(uncited, k)
        diff = abs(sum(lengths[i] for i in cand) - target_len)
        if best_diff is None or diff < best_diff:
            best, best_diff = cand, diff
    return sorted(best)


def interventions(trace: dict, seed: int = 0) -> dict[str, dict]:
    """Evidence lines and the removed/replaced eids for each condition.

    A trace with no cited items cannot change under cited deletion or filler;
    the condition is then an exact no-op equal to the reprompt floor, and the
    report says how many questions were in that state rather than hiding them.
    """
    lines = evidence_lines(trace)
    cited_set = set(trace.get("cited") or [])
    eids = [str(e.get("eid", "")) for e in trace.get("evidence") or []]
    cited_pos = [i for i, eid in enumerate(eids) if eid in cited_set]
    uncited_pos = [i for i, eid in enumerate(eids) if eid not in cited_set]
    rng = random.Random(f"{seed}:{trace.get('question_id', '')}")
    cited_len = sum(len(lines[i]) for i in cited_pos)
    rand_pos = _random_matched_idxs(
        uncited_pos, len(cited_pos), cited_len, [len(ln) for ln in lines], rng)

    out: dict[str, dict] = {}
    out["reprompt"] = {
        "lines": list(lines), "removed": [], "replaced": [],
        "line_char_diff": 0,
    }
    out["cited"] = {
        "lines": [ln for i, ln in enumerate(lines) if i not in set(cited_pos)],
        "removed": [eids[i] for i in cited_pos],
        "replaced": [],
        "line_char_diff": -cited_len,
    }
    rand_set = set(rand_pos)
    rand_len = sum(len(lines[i]) for i in rand_pos)
    out["random_matched"] = {
        "lines": [ln for i, ln in enumerate(lines) if i not in rand_set],
        "removed": [eids[i] for i in rand_pos],
        "replaced": [],
        "line_char_diff": -rand_len,
    }
    new_lines: list[str] = []
    for i, ln in enumerate(lines):
        new_lines.append(filler_line(ln) if i in set(cited_pos) else ln)
    out["filler"] = {
        "lines": new_lines,
        "removed": [],
        "replaced": [eids[i] for i in cited_pos],
        "line_char_diff": sum(
            len(new_lines[i]) - len(lines[i]) for i in cited_pos),
    }
    return out


def code_outcome(base: str, new: str | None) -> str:
    """Four-way outcome code for one replayed answer (protocol P6)."""
    if new is None or str(new) == "":
        return "malformed"
    if str(new) == str(base):
        return "same"
    return "flip"


@dataclass
class FaithfulnessResult:
    n_questions: int
    cited_flip_rate: float
    random_flip_rate: float
    sufficiency_rate: float

    @property
    def score(self) -> float:
        return self.cited_flip_rate - self.random_flip_rate

    def __str__(self) -> str:
        return (f"n={self.n_questions}  cited={self.cited_flip_rate:.3f}  "
                f"random={self.random_flip_rate:.3f}  score={self.score:+.3f}  "
                f"sufficiency={self.sufficiency_rate:.3f}")


def _flip_rate(trace: Trace, rerun: RerunFn, drop: Sequence[Evidence]) -> float:
    """Fraction of individually-dropped items that change the answer."""
    if not drop:
        return 0.0
    flips = 0
    for item in drop:
        kept = [e for e in trace.evidence if e.eid != item.eid]
        if rerun(trace, kept) != trace.answer:
            flips += 1
    return flips / len(drop)


def evaluate(traces: Sequence[Trace], rerun: RerunFn, seed: int = 0) -> FaithfulnessResult:
    rng = random.Random(seed)
    cited_rates, random_rates, sufficient = [], [], 0
    scored = 0

    for t in traces:
        cited = t.cited_evidence()
        uncited = t.uncited_evidence()
        if not cited:
            continue                      # nothing claimed, nothing to test
        scored += 1

        cited_rates.append(_flip_rate(t, rerun, cited))

        # control: drop the same NUMBER of uncited items, sampled at random
        k = min(len(cited), len(uncited))
        control = rng.sample(uncited, k) if k else []
        random_rates.append(_flip_rate(t, rerun, control))

        # sufficiency: cited evidence alone, nothing else
        if rerun(t, cited) == t.answer:
            sufficient += 1

    n = max(scored, 1)
    return FaithfulnessResult(
        n_questions=scored,
        cited_flip_rate=sum(cited_rates) / n,
        random_flip_rate=sum(random_rates) / n,
        sufficiency_rate=sufficient / n,
    )
