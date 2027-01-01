"""W5 task 1 helpers: stratified sample and the four text interventions."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from bavlm.eval.faithfulness import (  # noqa: E402
    CONDITIONS, code_outcome, evidence_lines, filler_line, interventions,
    stratified_sample,
)


def _trace(qid: str, cited: list[str], n_ev: int = 3, domain: str = "count") -> dict:
    ev = []
    for i in range(1, n_ev + 1):
        ev.append({
            "span": {"start": 0.0, "end": 1.0},
            "description": f"player hits a clear shot number {i}",
            "court_region": "mid court",
            "hit_type": "clear",
            "confidence": 0.9,
            "source": "vlm",
            "eid": f"e{i}",
        })
    return {
        "question_id": qid, "clip_id": qid.split("/")[-1],
        "question": "q", "domain": domain, "evidence": ev,
        "cited": cited, "answer": "B",
    }


def test_stratified_sample_covers_every_subtask():
    traces = [_trace(f"sub{s}/video_{i:06d}", [], domain="count")
              for s in range(12) for i in range(20)]
    sel = stratified_sample(traces, 150)
    assert len(sel) == 150
    from collections import Counter
    counts = Counter(t["question_id"].split("/")[0] for t in sel)
    assert set(counts) == {f"sub{s}" for s in range(12)}
    assert max(counts.values()) - min(counts.values()) <= 1


def test_stratified_sample_is_deterministic():
    traces = [_trace(f"sub{s}/video_{i:06d}", []) for s in range(12) for i in range(3)]
    a = [t["question_id"] for t in stratified_sample(traces, 24)]
    b = [t["question_id"] for t in stratified_sample(list(reversed(traces)), 24)]
    assert sorted(a) == sorted(b)


def test_conditions_present_and_cited_removed():
    t = _trace("hitting count/video_000001", ["e2"])
    lines = evidence_lines(t)
    assert lines[0].startswith("e1: ")
    cond = interventions(t, seed=0)
    assert set(cond) == set(CONDITIONS)
    assert cond["reprompt"]["lines"] == lines
    assert all(not ln.startswith("e2: ") for ln in cond["cited"]["lines"])
    assert cond["cited"]["removed"] == ["e2"]
    assert len(cond["cited"]["lines"]) == len(lines) - 1


def test_random_matched_same_count_and_closest_length():
    t = _trace("hitting count/video_000002", ["e1"], n_ev=6)
    cond = interventions(t, seed=0)
    assert len(cond["random_matched"]["removed"]) == 1
    assert "e1" not in cond["random_matched"]["removed"]
    cited_len = len(evidence_lines(t)[0])
    dropped = cond["random_matched"]["removed"][0]
    line = [ln for ln in evidence_lines(t) if ln.startswith(f"{dropped}: ")][0]
    # the control drops the same number of items and keeps the length closest
    # to the cited lines (all lines have the same length in this fixture)
    assert len(line) == cited_len
    assert -cond["random_matched"]["line_char_diff"] == len(line)


def test_filler_is_length_matched_and_content_free():
    line = "e3: [0.00-0.50s] (forehand backcourt) <clear> player hits a clear shot"
    f = filler_line(line)
    assert len(f) == len(line)
    assert f.startswith("e3: ")
    assert "clear" not in f and "backcourt" not in f
    t = _trace("hitting count/video_000003", ["e1"])
    cond = interventions(t, seed=0)
    assert cond["filler"]["replaced"] == ["e1"]
    assert cond["filler"]["line_char_diff"] == 0
    assert len(cond["filler"]["lines"]) == len(evidence_lines(t))


def test_empty_citation_is_noop_equal_to_reprompt():
    t = _trace("hitting count/video_000004", [])
    cond = interventions(t, seed=0)
    for c in CONDITIONS:
        assert cond[c]["lines"] == cond["reprompt"]["lines"]
        assert cond[c]["removed"] == [] and cond[c]["replaced"] == []


def test_code_outcome_four_ways():
    assert code_outcome("B", "B") == "same"
    assert code_outcome("B", "C") == "flip"
    assert code_outcome("B", None) == "malformed"
    assert code_outcome("B", "") == "malformed"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
