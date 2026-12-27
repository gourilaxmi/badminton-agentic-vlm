"""W3 contract tests for the real-model agent path (no model, no GPU).

They check the parts W3 task 1-3 are judged on: one repair retry on invalid
JSON, the scored answer call over the unique chosen frames with explicit
timestamps, observer spans clamped to shown frames and flagged, and the plan's
resolution/crop reaching the backend.
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from bavlm.agent import observer  # noqa: E402
from bavlm.agent.loop import AgentLoop  # noqa: E402
from bavlm.data.schema import Plan, Span  # noqa: E402

FRAMES = [f"c/000_{i * 500:07d}.jpg" for i in range(6)]  # 0.0 .. 2.5 s at 2 fps

PLAN_OK = {"what": "scan the rally", "spans": [[0.0, 2.0]], "fps": 5.0,
           "resolution": "high", "crop": "player", "use_pose": False}
OBS_OK = [{"start": 0.0, "end": 1.0, "description": "smash at the net",
           "hit_type": "smash", "court_region": "mid court", "confidence": 0.8}]
REFL_OK = {"sufficient": True, "confidence": 0.9, "missing": "",
           "answer": "A", "cites": ["e1"], "explanation": "e1 shows it"}


class ScriptedBackend:
    """Answers the three agent roles from queues; scores the answer call."""

    def __init__(self, planner=None, obs=None, refl=None, answer="B"):
        self.queues = {
            "planner": list(planner) if planner is not None else [PLAN_OK],
            "observer": list(obs) if obs is not None else [OBS_OK],
            "reflector": list(refl) if refl is not None else [REFL_OK],
        }
        self.answer = answer
        self.last_stats = {}
        self.calls = []

    def generate(self, frames, prompt, **kw):
        self.calls.append({"frames": list(frames), "prompt": prompt, **kw})
        if kw.get("choices"):
            self.last_stats = {
                "n_frames": len(frames), "input_tokens": 111, "visual_tokens": 50,
                "choice_logprobs": {c: 0.1 for c in kw["choices"]},
            }
            return self.answer
        if "You are the PLANNER" in prompt:
            role, default = "planner", PLAN_OK
        elif "You are the OBSERVER" in prompt:
            role, default = "observer", OBS_OK
        elif "You are the REFLECTOR" in prompt:
            role, default = "reflector", REFL_OK
        else:
            raise ValueError(f"unexpected prompt: {prompt[:60]}")
        reply = self.queues[role].pop(0) if self.queues[role] else default
        self.last_stats = {"n_frames": len(frames), "input_tokens": 40 + len(frames),
                           "visual_tokens": 10 * len(frames), "output_tokens": 20}
        return reply if isinstance(reply, str) else json.dumps(reply)


def test_planner_parse_failure_gets_one_repair_retry():
    backend = ScriptedBackend(planner=["not json at all", PLAN_OK])
    loop = AgentLoop(backend, budget=3, max_rounds=2, budget_total=6)
    t = loop.run(qid="q1", clip_id="c1", question="What shot was played?",
                 frames=FRAMES, domain="action", duration=3.0)
    assert t.json_calls == 3          # planner, observer, reflector
    assert t.parse_failures == 1
    assert t.repairs == 1
    assert [c["role"] for c in t.calls] == ["planner", "planner_repair",
                                            "observer", "reflector"]
    assert t.rounds and t.rounds[0]["plan"]["resolution"] == "high"
    assert t.answer == "A"
    assert t.unique_frames <= 6


def test_scored_answer_uses_chosen_frames_and_explicit_timestamps():
    backend = ScriptedBackend()
    loop = AgentLoop(backend, budget=3, max_rounds=2, budget_total=6,
                     answer_mode="scored")
    t = loop.run(qid="q1", clip_id="c1", question="What shot was played?",
                 frames=FRAMES, domain="action", duration=3.0,
                 options=["smash", "drop", "clear", "drive"])
    ans_call = backend.calls[-1]
    assert ans_call.get("choices") == "ABCD"
    assert ans_call["short_side"] == 448 and ans_call["crop"] == "full"
    assert len(ans_call["timestamps"]) == len(ans_call["frames"]) == t.unique_frames
    assert set(ans_call["frames"]) <= set(FRAMES)
    assert t.answer == "B"            # scored letter overrides reflector's "A"
    assert t.answer_frames == t.unique_frames
    assert t.answer_tokens == 111
    assert t.choice_logprobs and set(t.choice_logprobs) == set("ABCD")
    assert "A. smash" in t.answer_prompt and "e1:" in t.answer_prompt
    assert "Reply with a single letter and nothing else." in t.answer_prompt
    # an observation round call carries the plan's resolution, crop and times
    obs_call = next(c for c in backend.calls if "You are the OBSERVER" in c["prompt"])
    assert obs_call["short_side"] == 720 and obs_call["crop"] == "player"
    assert obs_call["timestamps"] and len(obs_call["timestamps"]) == len(obs_call["frames"])


def test_scored_answer_is_never_defaulted_to_A():
    backend = ScriptedBackend(answer=None)
    loop = AgentLoop(backend, budget=3, max_rounds=1, budget_total=6,
                     answer_mode="scored")
    t = loop.run(qid="q1", clip_id="c1", question="Q?", frames=FRAMES,
                 options=["a", "b", "c", "d"])
    assert t.answer == ""
    assert t.choice_logprobs is None


def test_observer_clamps_and_flags_out_of_range_span():
    backend = ScriptedBackend(obs=[[{"start": 50.0, "end": 60.0,
                                     "description": "out of range", "confidence": 0.5}]])
    plan = Plan(what="x", spans=[Span(0.0, 2.0)], fps=2.0, budget=10)
    shown, ev = observer.execute(plan, FRAMES, backend, cache_fps=2.0)
    assert ev, "the clamped row must not be dropped"
    e = ev[0]
    assert e.clamped and "span_clamped_to_shown_range" in e.flags
    assert e.reported_span is not None and e.reported_span.start == 50.0
    last_t = int(pathlib.Path(shown[-1]).stem.split("_")[1]) / 1000.0
    assert e.span.start >= 0.0 and e.span.end <= last_t + 0.5 + 1e-6


def test_observer_flags_span_between_shown_frames():
    frames = [f"c/000_{i * 1000:07d}.jpg" for i in range(3)]   # 0, 1, 2 s
    backend = ScriptedBackend(obs=[[{"start": 0.3, "end": 0.6,
                                     "description": "no shown frame", "confidence": 0.5}]])
    plan = Plan(what="x", spans=[Span(0.0, 3.0)], fps=1.0, budget=10)
    _, ev = observer.execute(plan, frames, backend, cache_fps=1.0)
    assert ev and "span_has_no_shown_frame" in ev[0].flags
    assert not ev[0].clamped


def test_observer_parser_accepts_prose_fence_and_object_shapes():
    from bavlm.agent.observer import parse_observations
    row = [{"start": 0.0, "end": 1.0, "description": "x"}]
    assert parse_observations(json.dumps(row)) == row
    assert parse_observations("Here is what I saw:\n```json\n" + json.dumps(row)
                              + "\n```\nDone.") == row
    assert parse_observations(json.dumps({"observations": row})) == row
    assert parse_observations(json.dumps(row[0])) == row
    assert parse_observations(json.dumps(row) + "\nnote [0.0-1.0s]") == row
    assert parse_observations('[{"start": 0.0, "end": 1.0, "description": "x"},]') == row
    assert parse_observations("no json here") is None
    assert parse_observations("[]") == []


def test_loop_never_exceeds_budget_total_with_scored_answer():
    backend = ScriptedBackend(refl=[dict(REFL_OK, sufficient=False, cites=[])] * 3)
    loop = AgentLoop(backend, budget=8, max_rounds=3, budget_total=4,
                     answer_mode="scored")
    t = loop.run(qid="q1", clip_id="c1", question="Q?", frames=FRAMES,
                 duration=3.0, options=["a", "b", "c", "d"])
    assert t.unique_frames <= 4
    assert t.frame_touches == sum(r["frames_this_round"] for r in t.rounds)
    assert len(t.rounds) <= 3
