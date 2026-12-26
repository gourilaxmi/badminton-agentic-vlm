"""Unit tests for hit_centric sampling fixes (anchor placement and cap)."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from bavlm.sampling.hit_centric import allocate, hit_centric_indices, pick_peaks


def test_integer_peaks_are_frames_not_seconds():
    # A peak early in a 20-step clip must stay at step 2, not be read as
    # 2 seconds and clamped to the end of the clip.
    sel = hit_centric_indices(20, 7.5, [2], 4)
    assert 2 in sel


def test_allocate_keeps_every_anchor():
    # 8 of 12 frames are anchors: the old K//2 cap kept only 6.
    anchors = [0, 2, 4, 6, 8, 10, 12, 14]
    sel = allocate(16, anchors, 12)
    assert len(sel) == 12
    assert set(anchors).issubset(sel)


def test_allocate_thins_to_budget():
    sel = allocate(40, list(range(0, 40, 2)), 5)
    assert len(sel) == 5


def test_pick_peaks_includes_weak_peak():
    probs = [0.1, 0.3, 0.1, 0.9, 0.1]
    assert pick_peaks(probs, fps=7.5) == [1, 3]
