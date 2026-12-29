"""Loop orchestration. Max 3 rounds; writes a full Trace per question.

AVP found gains saturate at three rounds -- do not raise the cap without
an ablation showing it helps.

The loop is deliberately backend-agnostic: planner, observer and reflector all
call `backend.generate`, so the same loop runs against the mock (this sprint's
demo), Qwen on Kaggle or Gemini -- comparisons are then of observation strategy,
not of plumbing.

Review-3 protocol (docs/PROTOCOL_REVIEW3.md):
- P1: `budget_total` is a hard cap on UNIQUE frames across all rounds (K_q).
  `frame_touches` counts re-shown frames again and is reported separately.
- W3: each JSON reply (planner, observer, reflector) gets one deterministic
  repair retry; parse failures and repairs are counted on the Trace.
- P4: with `answer_mode="scored"` the final answer is the best-scoring option
  letter (log-prob guided decoding, `choices="ABCD"`), never hand-parsed. The
  answer call sees the unique frames the agent chose, each at baseline
  resolution, plus the evidence lines.
"""
from __future__ import annotations

import time
from dataclasses import asdict

from bavlm.agent import observer, planner, reflector
from bavlm.data.schema import Plan, Span, Trace

MAX_ROUNDS = 3
DEFAULT_DURATION = 10.0  # seconds, used only when no frames are on disk:
                         # FBBench clips span roughly 2-12 s under the cap
ANSWER_SHORT_SIDE = 448  # the uniform baseline's short side (e4/e06)
REPAIR_SUFFIX = (
    "\n\nYour previous reply was not valid JSON or did not match the required "
    "schema. Reply again with JSON only, no prose and no markdown fences."
)


def answer_prompt(question: str, options: list[str] | None,
                  evidence_lines: list[str]) -> str:
    """The frozen FBBench prompt plus the gathered evidence lines.

    Options keep the exact order and letters of `Question.prompt`; the answer is
    scored over these letters, so the prompt is identical to the baseline's
    apart from the evidence block the agent collected.
    """
    lines = [
        "You are analysing a badminton rally. Answer using only what is "
        "visible in these frames.",
        "",
        f"Question: {question}",
        "",
    ]
    for i, opt in enumerate(options or []):
        lines.append(f"{chr(ord('A') + i)}. {opt}")
    if evidence_lines:
        lines += ["", "Evidence gathered in earlier rounds:", *evidence_lines]
    lines += ["", "Reply with a single letter and nothing else."]
    return "\n".join(lines)


def _fallback_plan(duration: float, budget: int) -> Plan:
    """Deterministic whole-rally plan used when the planner fails after repair."""
    dur = max(0.1, float(duration))
    return Plan(
        what="whole-rally scan (deterministic fallback)",
        spans=[Span(0.0, dur)],
        fps=max(0.1, min(25.0, float(budget) / dur)),
        resolution="low", crop="full", use_pose=False, budget=budget,
    )


class AgentLoop:
    def __init__(self, backend, budget: int = 25, max_rounds: int = MAX_ROUNDS,
                 clip_fps: float = 2.0, budget_total: int | None = None,
                 answer_mode: str = "reflect") -> None:
        if max_rounds < 1:
            raise ValueError("max_rounds must be >= 1")
        if budget < 1:
            raise ValueError("budget must be >= 1")
        if budget_total is not None and budget_total < 1:
            raise ValueError("budget_total must be >= 1")
        if answer_mode not in ("reflect", "scored"):
            raise ValueError("answer_mode must be 'reflect' or 'scored'")
        self.backend = backend
        self.budget = budget
        self.max_rounds = max_rounds
        self.clip_fps = clip_fps
        # per-question total frame cap (K_q). Defaults to per-round budget *
        # max_rounds so existing callers keep their old behaviour.
        self.budget_total = budget_total if budget_total is not None else budget * max_rounds
        self.answer_mode = answer_mode
        self._tokens = 0

    # ------------------------------------------------------------------ calls
    def _gen(self, frames, prompt: str, qid: str | None, role: str, trace: Trace,
             round_num: int | None, **kw) -> str | None:
        """One backend call; record tokens, frames and timing on the trace."""
        t0 = time.time()
        err: str | None = None
        try:
            out = self.backend.generate(frames, prompt, qid=qid, **kw)
        except Exception as e:  # noqa: BLE001 - a failed call is logged, not fatal
            out = None
            err = f"exc:{type(e).__name__}: {e}"
        stats = getattr(self.backend, "last_stats", None) or {}
        tokens = int(stats.get("input_tokens") or 0)
        self._tokens += tokens
        trace.calls.append({
            "round": round_num,
            "role": role,
            "frames_in": len(frames),
            "frames_shown": stats.get("n_frames", len(frames) if frames else 0),
            "input_tokens": stats.get("input_tokens"),
            "visual_tokens": stats.get("visual_tokens"),
            "output_tokens": stats.get("output_tokens"),
            "seconds": round(time.time() - t0, 3),
            "error": err or stats.get("error"),
            "parse_ok": None,
        })
        return out

    def _gen_json(self, role: str, frames, prompt: str, qid: str | None,
                  trace: Trace, round_num: int | None, parser, **kw):
        """Call the model and parse JSON; one deterministic repair retry.

        Returns (parsed, ok). `ok` is False when both the first reply and the
        repair reply fail, in which case the caller applies its fallback.
        """
        trace.json_calls += 1
        raw = self._gen(frames, prompt, qid, role, trace, round_num, **kw)
        try:
            val = parser(raw) if raw is not None else None
            if val is None:
                raise ValueError("reply was not a valid JSON list")
            trace.calls[-1]["parse_ok"] = True
            return val, True
        except Exception as e:  # noqa: BLE001 - parse failure is a logged outcome
            trace.parse_failures += 1
            trace.calls[-1]["parse_ok"] = False
            trace.calls[-1]["parse_error"] = str(e)[:160]
            trace.calls[-1]["parse_raw"] = (raw or "")[:300]
        raw2 = self._gen(frames, prompt + REPAIR_SUFFIX, qid, role + "_repair",
                         trace, round_num, **kw)
        try:
            val = parser(raw2) if raw2 is not None else None
            if val is None:
                raise ValueError("repair reply was not a valid JSON list")
            trace.repairs += 1
            trace.calls[-1]["parse_ok"] = True
            return val, True
        except Exception as e:  # noqa: BLE001
            trace.calls[-1]["parse_ok"] = False
            trace.calls[-1]["parse_error"] = str(e)[:160]
            trace.calls[-1]["parse_raw"] = (raw2 or "")[:300]
            return None, False

    # ------------------------------------------------------------------- run
    def run(self, *, qid: str, clip_id: str, question: str, frames: list[str] | tuple = (),
            domain: str | None = None, duration: float | None = None,
            options: list[str] | None = None) -> Trace:
        """One question end to end: plan -> observe -> reflect -> (re-plan)*.

        `duration` is the clip length in seconds; without frames it falls back
        to DEFAULT_DURATION and the caller should say so -- a planner shown the
        wrong rally length plans against it. `options` are the answer options
        (order A, B, C, ...) for the frozen prompt used by the scored answer.
        """
        trace = Trace(question_id=qid, clip_id=clip_id, question=question, domain=domain)
        t0 = time.time()
        self._tokens = 0
        frames = list(frames)
        dur = (float(duration) if duration
               else (len(frames) / self.clip_fps if frames else DEFAULT_DURATION))

        seen_frames: set[str] = set()
        seen_order: list[str] = []
        unique_frames = 0

        history = ""
        eid = 0
        final: reflector.Judgement | None = None
        for rnd in range(1, self.max_rounds + 1):
            remaining = self.budget_total - unique_frames
            round_budget = max(1, min(self.budget, remaining)) if remaining > 0 else 1
            plan, ok_plan = self._gen_json(
                "planner", [], planner.build_prompt(question, dur, round_budget, history),
                qid, trace, rnd,
                lambda raw: planner.parse(raw, round_budget, duration=dur),
                max_new_tokens=128,
            )
            if not ok_plan or plan is None:
                plan = _fallback_plan(dur, round_budget)

            selected = observer.select_frames(frames, plan, cache_fps=self.clip_fps)
            # enforce the per-question total frame cap on UNIQUE frames before
            # calling the model, so a cut frame never reaches the observer
            if remaining <= 0:
                selected = [p for p in selected if p in seen_frames]
            else:
                new_candidates = [p for p in selected if p not in seen_frames]
                if len(new_candidates) > remaining:
                    allowed_new = set(new_candidates[:remaining])
                    selected = [p for p in selected
                                if (p in seen_frames) or (p in allowed_new)]

            times = [observer._frame_time(p, i, self.clip_fps)
                     for i, p in enumerate(selected)]
            side = observer.RESOLUTION_SHORT_SIDE.get(plan.resolution, 448)
            items, ok_obs = self._gen_json(
                "observer", selected, observer.build_prompt(plan.what), qid, trace, rnd,
                observer.parse_observations,
                short_side=side, crop=plan.crop, timestamps=times,
                max_new_tokens=256,
            )
            found = observer.evidence_from_items(items, times, duration=dur) if ok_obs else []

            new_this_round = [p for p in selected if p not in seen_frames]
            for p in selected:
                if p not in seen_frames:
                    seen_frames.add(p)
                    seen_order.append(p)
            new_count = len(new_this_round)
            unique_frames += new_count

            for e in found:
                eid += 1
                e.eid = f"e{eid}"
                trace.evidence.append(e)
            trace.frames_used += len(selected)
            trace.frame_touches = trace.frames_used
            trace.unique_frames = unique_frames

            lines = [f"{e.eid}: {e.to_prompt_line()}" for e in trace.evidence]
            j, ok_refl = self._gen_json(
                "reflector", [], reflector.build_prompt(question, lines, rnd, self.max_rounds),
                qid, trace, rnd, lambda raw: reflector.parse(raw, strict=True),
                max_new_tokens=256,
            )
            if not ok_refl or j is None:
                j = reflector.Judgement(sufficient=False, confidence=0.0,
                                        missing="reflector reply was not valid JSON")

            known = {e.eid for e in trace.evidence}
            dropped = [c for c in j.cites if c not in known]
            if dropped:
                j.cites = [c for c in j.cites if c in known]
            trace.rounds.append({
                "round": rnd,
                "plan": asdict(plan),
                "frames_this_round": len(selected),
                "new_frames": new_count,
                "touched_frames": len(selected),
                "evidence_ids": [e.eid for e in found],
                "shown_times": [round(t, 3) for t in times],
                "observer_parse_ok": ok_obs,
                "reflector_parse_ok": ok_refl,
                "sufficient": j.sufficient,
                "confidence": j.confidence,
                "missing": "" if j.sufficient else j.missing,
                **({"dropped_cites": dropped} if dropped else {}),
            })
            final = j
            if j.sufficient:
                break
            history += f"Round {rnd}: sought '{plan.what}'"
            if j.missing:
                history += f"; observer reported missing: {j.missing}"
            history += "\n"

        if final is not None:
            trace.answer = final.answer
            trace.cited = list(final.cites)
            trace.explanation = final.explanation

        # scored answer path (P4): score the letters with guided decoding over
        # the unique frames the agent chose (baseline resolution, full frame)
        # plus the evidence lines; never trust the reflector's free-form letter
        if self.answer_mode == "scored":
            letters = "".join(chr(ord("A") + i) for i in range(len(options or []))) or "ABCD"
            ev_lines = [f"{e.eid}: {e.to_prompt_line()}" for e in trace.evidence]
            prompt = answer_prompt(question, options, ev_lines)
            trace.answer_prompt = prompt
            answer_frames = sorted(
                seen_order,
                key=lambda p: (observer._frame_time(p, 0, self.clip_fps), p),
            )
            a_times = [observer._frame_time(p, i, self.clip_fps)
                       for i, p in enumerate(answer_frames)]
            ans = self._gen(answer_frames, prompt, qid, "answer", trace, None,
                            choices=letters, short_side=ANSWER_SHORT_SIDE,
                            crop="full", timestamps=a_times)
            stats = getattr(self.backend, "last_stats", None) or {}
            trace.answer_frames = len(answer_frames)
            trace.answer_tokens = int(stats.get("input_tokens") or 0)
            if ans is not None and ans in letters:
                trace.answer = ans
                trace.choice_logprobs = stats.get("choice_logprobs")
            else:
                trace.answer = ""   # no scored letter: unparsed, never "A"
                trace.choice_logprobs = None

        trace.input_tokens = self._tokens
        trace.wall_seconds = round(time.time() - t0, 3)
        return trace
