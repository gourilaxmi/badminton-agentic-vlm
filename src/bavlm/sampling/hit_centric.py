"""Hit-centric frame selection (reproduced FineBadminton baseline).

Gold mode (W2 gate B1 level 1): anchors come straight from annotated hit
intervals. Detector mode: a trained per-frame hit probability is turned into
anchors by ``pick_peaks`` and then the same ``allocate`` runs. One allocation
routine for both modes keeps the comparison fair.

Conventions (stated, per PLAN_REVIEW3 W2):
- Contact := start of an annotated hit interval (the intervals tile the rally).
- Soft label: a triangle, 1.0 at the contact frame and 0 at +-0.4 s.
- Peak-picking: local maxima with min distance 0.3 s and probability >= 0.5.
- Allocation: every anchor (peak), up to K, plus (K - M) query frames spread
  over the M - 1 inter-anchor segments proportional to length, at least one
  each. Top up with evenly spaced unused frames if short.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


MIN_ANCHOR_DISTANCE_S = 0.3
# Local maxima above this are anchors. 0.25 (was 0.5): with the anchor cap gone
# the leftover budget absorbs weaker peaks, which recovers contacts whose peak
# the head puts just under 0.5 (val contact coverage 0.9648 -> 0.9701).
PEAK_THRESHOLD = 0.25
DEFAULT_TOLERANCE_S = 0.25
POINT_TARGET_RADIUS_S = 0.4


# ----------------------------------------------------------------- helpers
def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    try:
        return getattr(obj, key)
    except AttributeError:
        return default


def gold_hit_times(rally: Any) -> list[float]:
    """Midpoint time (seconds, relative to rally start) of every hit."""
    start_frame = float(_get(rally, "start_frame", 0) or 0)
    fps = float(_get(rally, "fps", 25.0) or 25.0)
    hits = _get(rally, "hits", None)
    if hits is None:
        hits = _get(rally, "hitting", []) or []
    out: list[float] = []
    for h in hits:
        sf = _get(h, "start_frame", None)
        ef = _get(h, "end_frame", None)
        if sf is None or ef is None:
            s = _get(h, "start", _get(h, "start_sec", 0))
            e = _get(h, "end", _get(h, "end_sec", s))
            try:
                out.append((float(s) + float(e)) / 2.0)
            except (TypeError, ValueError):
                continue
            continue
        mid = (float(sf) + float(ef)) / 2.0
        out.append((mid - start_frame) / fps)
    return out


def gold_hit_frames(rally: Any, dense_fps: float | None = None) -> list[int]:
    """Dense-frame indices of every gold hit midpoint."""
    fps = float(dense_fps if dense_fps is not None else (_get(rally, "fps", 25.0) or 25.0))
    start_frame = float(_get(rally, "start_frame", 0) or 0)
    rally_fps = float(_get(rally, "fps", fps) or fps)
    hits = _get(rally, "hits", None)
    if hits is None:
        hits = _get(rally, "hitting", []) or []
    out: list[int] = []
    for h in hits:
        sf = _get(h, "start_frame", None)
        ef = _get(h, "end_frame", None)
        if sf is None or ef is None:
            continue
        mid = (float(sf) + float(ef)) / 2.0
        rel_frames = (mid - start_frame) * (fps / rally_fps)
        out.append(int(round(rel_frames)))
    return out


def _normalize_interval(start: Any, end: Any, n_frames: int, fps: float) -> tuple[int, int]:
    """Clamp one interval to frame indices.

    Integer endpoints are frame indices; float endpoints are seconds. The old
    guess ("seconds if it fits in the rally duration") treated early step-space
    peaks as seconds and clamped them to the end of the rally.
    """
    s = float(start)
    e = float(end)
    if e < s:
        s, e = e, s
    if s.is_integer() and e.is_integer():
        si = int(s)
        ei = int(e)
    else:
        si = int(round(s * fps))
        ei = int(round(e * fps))
    si = max(0, min(n_frames - 1, si))
    ei = max(0, min(n_frames - 1, ei))
    if ei < si:
        ei = si
    return si, ei


def _relativize_hits(hits: Any, n_frames: int) -> Any:
    if not isinstance(hits, (list, tuple)) or not hits:
        return hits
    if isinstance(hits[0], dict) and ("start_frame" in hits[0] or "end_frame" in hits[0]):
        starts = [h.get("start_frame", h.get("start", 0)) for h in hits]
        try:
            if max(starts) >= n_frames:
                off = min(starts)
                out = []
                for h in hits:
                    hh = dict(h)
                    if "start_frame" in hh:
                        hh["start_frame"] = hh["start_frame"] - off
                    if "end_frame" in hh:
                        hh["end_frame"] = hh["end_frame"] - off
                    out.append(hh)
                return out
        except (TypeError, ValueError):
            pass
        return hits
    if isinstance(hits[0], (list, tuple)) and len(hits[0]) >= 2:
        try:
            starts = [h[0] for h in hits]
            if max(starts) >= n_frames:
                off = min(starts)
                return [(h[0] - off, h[1] - off) + tuple(h[2:]) for h in hits]
        except (TypeError, ValueError):
            pass
    return hits


def _intervals_to_frames(hits: Any, n_frames: int, fps: float) -> list[tuple[int, int]]:
    hits = _relativize_hits(hits, n_frames)
    out: list[tuple[int, int]] = []
    if hits is None:
        return out
    if isinstance(hits, tuple) and len(hits) == 2 and not isinstance(hits[0], (list, tuple, dict)):
        hits = [hits]
    for h in hits:
        if isinstance(h, (list, tuple)):
            if len(h) >= 2:
                s, e = h[0], h[1]
            else:
                s = e = h[0]
        elif isinstance(h, dict):
            if "start_frame" in h or "end_frame" in h:
                s = h.get("start_frame", h.get("start", 0))
                e = h.get("end_frame", h.get("end", s))
            else:
                s = h.get("start", h.get("start_sec", h.get("t0", 0)))
                e = h.get("end", h.get("end_sec", h.get("t1", s)))
        else:
            sf = _get(h, "start_frame", None)
            if sf is not None:
                s = sf
                e = _get(h, "end_frame", sf)
            else:
                s = _get(h, "start", _get(h, "start_sec", 0))
                e = _get(h, "end", _get(h, "end_sec", s))
        try:
            si, ei = _normalize_interval(s, e, n_frames, fps)
        except (TypeError, ValueError):
            continue
        out.append((si, ei))
    return out


def anchors_from_hits(hits: Any, n_frames: int, fps: float) -> list[int]:
    """Convert hit intervals to anchor frame indices (min distance enforced)."""
    intervals = _intervals_to_frames(hits, n_frames, fps)
    anchors: list[int] = []
    min_dist = max(1, int(round(MIN_ANCHOR_DISTANCE_S * fps)))
    last = None
    for (si, ei) in sorted(intervals, key=lambda x: (x[0] + x[1]) / 2.0):
        mid = (si + ei) // 2
        if last is not None and abs(mid - last) < min_dist:
            continue
        anchors.append(mid)
        last = mid
    return anchors


# ----------------------------------------------------------------- allocation
def _cap_anchors(anchors: list[int], cap: int) -> list[int]:
    anchors = sorted(set(anchors))
    if cap <= 0:
        return []
    if len(anchors) <= cap:
        return anchors
    step = len(anchors) / float(cap)
    out = []
    for i in range(cap):
        out.append(anchors[min(len(anchors) - 1, int(round(i * step)))])
    return sorted(set(out))


def _evenly_spaced(lo: int, hi: int, q: int) -> list[int]:
    if q <= 0 or lo > hi:
        return []
    span = hi - lo
    if q == 1:
        return [lo + span // 2]
    if q >= span + 1:
        return list(range(lo, hi + 1))
    return sorted({lo + int(round(i * span / (q - 1))) for i in range(q)})


def allocate(n_frames: int, *args) -> list[int]:
    """Allocate K frames given anchors.

    Accepted forms (for compatibility):
      allocate(n_frames, anchors, K)
      allocate(n_frames, fps, anchors, K)   (fps is ignored)
    """
    if len(args) == 2:
        anchors, K = args
        fps = None
    elif len(args) == 3:
        fps, anchors, K = args
    else:
        raise TypeError("allocate() expects (n_frames, anchors, K) or (n_frames, fps, anchors, K)")
    n_frames = max(0, int(n_frames))
    if n_frames == 0:
        return []
    K = max(1, min(int(K), n_frames))
    anchors = sorted({a for a in anchors if 0 <= a < n_frames})
    # Keep every anchor, up to the budget. The old cap at K//2 dropped real
    # hits (305 of 1615 on 20K val) and lost coverage against uniform.
    anchors = _cap_anchors(anchors, K)
    M = len(anchors)

    selected: set[int] = set(anchors)

    if M > 0 and M < K:
        segs: list[tuple[int, int, int]] = []
        for i in range(M - 1):
            left = anchors[i] + 1
            right = anchors[i + 1] - 1
            if right >= left:
                segs.append((left, right, right - left + 1))
        n_seg = len(segs)
        total_len = sum(s[2] for s in segs)
        remaining = K - M
        alloc: list[int] = [0] * n_seg
        if n_seg > 0 and remaining > 0:
            if remaining >= n_seg:
                for i in range(n_seg):
                    alloc[i] = 1
                rem = remaining - n_seg
                if total_len > 0 and rem > 0:
                    raw = [segs[i][2] / total_len * rem for i in range(n_seg)]
                    floors = [int(math.floor(x)) for x in raw]
                    for i in range(n_seg):
                        alloc[i] += floors[i]
                    rem2 = rem - sum(floors)
                    order = sorted(range(n_seg), key=lambda i: raw[i] - floors[i], reverse=True)
                    for j in range(rem2):
                        alloc[order[j % n_seg]] += 1
            else:
                order = sorted(range(n_seg), key=lambda i: segs[i][2], reverse=True)
                for j in range(remaining):
                    alloc[order[j]] += 1
        for (left, right, _), q in zip(segs, alloc):
            for idx in _evenly_spaced(left, right, q):
                selected.add(idx)
            if len(selected) >= K:
                break

    if len(selected) < K:
        unused = [i for i in range(n_frames) if i not in selected]
        need = K - len(selected)
        if unused:
            if need >= len(unused):
                selected.update(unused)
            else:
                if need == 1:
                    positions = [len(unused) // 2]
                else:
                    positions = [int(round(i * (len(unused) - 1) / (need - 1)))
                                 for i in range(need)]
                for p in positions:
                    p = max(0, min(len(unused) - 1, p))
                    selected.add(unused[p])
                    if len(selected) >= K:
                        break
    out = sorted(selected)
    return out[:K]


def hit_centric_indices(n_frames: int, fps: float, hits: Any, K: int) -> list[int]:
    """Select K frame indices using hit-centric sampling.

    Integer hits (indices or (start, end) frame pairs) are used as frames
    directly; float endpoints are seconds. Detector callers should map peaks
    to target frames and call ``allocate`` themselves (see 08_w2_arm.py).
    """
    n_frames = max(0, int(n_frames))
    if n_frames == 0:
        return []
    fps = float(fps) if fps else 25.0
    # hits may be a list of frame indices
    if isinstance(hits, (list, tuple)) and hits and isinstance(hits[0], int):
        hits = [(h, h) for h in hits]
    anchors = anchors_from_hits(hits, n_frames, fps)
    return allocate(n_frames, fps, anchors, K)


# ----------------------------------------------------------------- coverage
def hit_coverage(selected: Sequence[int], hits: Any, n_frames: int, fps: float,
                 tolerance_s: float = DEFAULT_TOLERANCE_S) -> float:
    intervals = _intervals_to_frames(hits, n_frames, fps)
    if not intervals:
        return 1.0 if not selected else 0.0
    tol = max(1, int(round(tolerance_s * fps)))
    covered = 0
    for (si, ei) in intervals:
        mid = (si + ei) // 2
        if any(abs(int(f) - mid) <= tol for f in selected):
            covered += 1
    return covered / len(intervals)


def uniform_k_indices(n_frames: int, K: int) -> list[int]:
    n_frames = max(0, int(n_frames))
    if n_frames == 0:
        return []
    K = max(1, min(int(K), n_frames))
    if K == 1:
        return [0]
    return sorted({int(round(i * (n_frames - 1) / (K - 1))) for i in range(K)})


# ----------------------------------------------------------------- targets
def soft_hit_labels(intervals: Any, n_frames: int, fps: float = 1.0) -> np.ndarray:
    labels = np.zeros(n_frames, dtype=np.float64)
    ivs = _intervals_to_frames(intervals, n_frames, fps)
    for (si, ei) in ivs:
        mid = (si + ei) / 2.0
        half = max((ei - si) / 2.0, 0.5)
        for i in range(n_frames):
            dist = abs(i - mid)
            if dist <= half:
                labels[i] = max(labels[i], 1.0 - dist / half)
    return labels


def point_hit_labels(contacts: Sequence[int], n_frames: int, radius: int = 3) -> np.ndarray:
    """Soft target: a triangle peaking at 1.0 on each hit contact step.

    The 20K hit intervals tile each rally back to back, so the contact is the
    start of the interval, not its midpoint. The midpoint label put the peak
    up to half a shot segment (~0.6 s) away from the contact and never lined
    up with the motion signal in VideoMAE features. The falloff radius (default
    3 steps = 0.4 s at 7.5 steps/s) matches the W2 +-0.4 s tolerance.
    """
    labels = np.zeros(n_frames, dtype=np.float64)
    if n_frames <= 0:
        return labels
    r = max(1, int(radius))
    for c in contacts:
        c = int(c)
        for j in range(max(0, c - r), min(n_frames - 1, c + r) + 1):
            v = 1.0 - abs(j - c) / float(r)
            if v > labels[j]:
                labels[j] = v
    return labels


def pick_peaks(probs: Sequence[float], fps: float,
               min_distance_s: float = MIN_ANCHOR_DISTANCE_S,
               threshold: float = PEAK_THRESHOLD) -> list[int]:
    p = np.asarray(probs, dtype=float).ravel()
    n = len(p)
    if n == 0:
        return []
    min_dist = max(1, int(round(min_distance_s * fps)))
    cands: list[int] = []
    for i in range(n):
        if p[i] < threshold:
            continue
        left = p[i - 1] if i > 0 else -np.inf
        right = p[i + 1] if i < n - 1 else -np.inf
        if p[i] >= left and p[i] >= right:
            cands.append(i)
    cands.sort(key=lambda i: p[i], reverse=True)
    chosen: list[int] = []
    for i in cands:
        if all(abs(i - c) >= min_dist for c in chosen):
            chosen.append(i)
    return sorted(chosen)


def sample_from_probs(probs: Sequence[float], fps: float, K: int, *,
                      min_distance_s: float = MIN_ANCHOR_DISTANCE_S,
                      threshold: float = PEAK_THRESHOLD) -> list[int]:
    peaks = pick_peaks(probs, fps, min_distance_s=min_distance_s, threshold=threshold)
    return allocate(len(probs), fps, peaks, K)


__all__ = [
    "allocate",
    "anchors_from_hits",
    "gold_hit_times",
    "gold_hit_frames",
    "hit_centric_indices",
    "hit_coverage",
    "pick_peaks",
    "point_hit_labels",
    "sample_from_probs",
    "soft_hit_labels",
    "uniform_k_indices",
]
