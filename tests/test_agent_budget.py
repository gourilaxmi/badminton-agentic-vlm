"""Per-question K_q frame cap (W1 task 4).

The hard cap is on UNIQUE frames across all rounds: sum_r |F_r \\ S_{r-1}| <= K_q.
Re-looks are counted separately as frame_touches and may exceed K_q.
A trace that breaks the cap fails these tests before any GPU time is spent.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from bavlm.agent.loop import AgentLoop  # noqa: E402
from bavlm.agent.mock import MockAgentBackend  # noqa: E402
from bavlm.data.schema import Trace  # noqa: E402

FRAMES = [f"clip/000_{i * 500:07d}.jpg" for i in range(20)]


def test_trace_never_exceeds_budget_total():
    q = "How many times did the player smash?"
    backend = MockAgentBackend(answer_key={q: "B"})
    K = 5
    loop = AgentLoop(backend, budget=8, max_rounds=3, budget_total=K)
    t = loop.run(qid="q1", clip_id="c1", question=q, frames=FRAMES, domain="count")
    assert isinstance(t, Trace)
    assert t.unique_frames <= K, (t.unique_frames, K)
    assert t.frame_touches == t.frames_used


def test_round_records_new_and_touched_frames():
    q = "Where did the shuttle land?"
    backend = MockAgentBackend(answer_key={q: "A"})
    loop = AgentLoop(backend, budget=8, max_rounds=3, budget_total=4)
    t = loop.run(qid="q2", clip_id="c2", question=q, frames=FRAMES, domain="position")
    assert t.rounds
    for r in t.rounds:
        assert "new_frames" in r
        assert "touched_frames" in r
        assert r["touched_frames"] == r["frames_this_round"]
    assert t.unique_frames <= 4


def test_budget_total_defaults_to_per_round_times_rounds():
    loop = AgentLoop(MockAgentBackend(mode="random"), budget=4, max_rounds=2)
    assert loop.budget_total == 8


def test_budget_total_rejects_non_positive():
    import pytest
    with pytest.raises(ValueError):
        AgentLoop(MockAgentBackend(), budget=4, budget_total=0)


if __name__ == "__main__":
    for name in ("test_trace_never_exceeds_budget_total",
                 "test_round_records_new_and_touched_frames",
                 "test_budget_total_defaults_to_per_round_times_rounds",
                 "test_budget_total_rejects_non_positive"):
        globals()[name]()
        print("ok", name)
    print("all passed")