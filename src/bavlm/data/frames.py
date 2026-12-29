"""Dense frame pool: decode a clip once at its native fps, cache on disk, LRU-evict.

P3 of the Review 3 protocol: every arm draws from the same dense candidate
pool, decoded at the clip's own frame rate (never hard-coded to 25 or 30).
Decoding happens on first use, the frames are reused, then evicted when the
cache is full. No 13 GB upload; exact timestamps; one superset for all arms.

The cache layout matches `scripts/extract_frames.py` so a frame's timestamp
can be read from its `{index:03d}_{t_ms:07d}.jpg` name by `observer._frame_time`
and `frames_fps`.
"""
from __future__ import annotations

import json
import pathlib
import shutil
import time
from collections import OrderedDict
from typing import Sequence

DEFAULT_SIZE = 448
DEFAULT_QUALITY = 88


def _clip_id(video: pathlib.Path) -> str:
    return pathlib.Path(video).stem


def _decode(video: pathlib.Path, out_dir: pathlib.Path, size: int, quality: int) -> tuple[int, str]:
    """Decode `video` at native fps into `out_dir/<clip_id>/`. Returns (n_frames, status)."""
    import decord
    from PIL import Image

    clip_id = _clip_id(video)
    dest = out_dir / clip_id
    if dest.exists() and any(dest.glob("*.jpg")):
        return len(list(dest.glob("*.jpg"))), "skipped"

    try:
        vr = decord.VideoReader(str(video), num_threads=1)
        src_fps = float(vr.get_avg_fps()) or 25.0
        # native fps: step = 1, no downsampling
        idx = list(range(0, len(vr)))
        if not idx:
            return 0, "empty"
        batch = vr.get_batch(idx).asnumpy()
        dest.mkdir(parents=True, exist_ok=True)
        for n, (frame, src_i) in enumerate(zip(batch, idx)):
            im = Image.fromarray(frame)
            w, h = im.size
            scale = size / min(w, h)
            im = im.resize((round(w * scale), round(h * scale)), Image.BICUBIC)
            t_ms = round(src_i / src_fps * 1000)
            im.save(dest / f"{n:03d}_{t_ms:07d}.jpg", quality=quality)
        return len(idx), "ok"
    except Exception as e:  # noqa: BLE001
        return 0, f"error: {type(e).__name__}: {e}"


class FramePool:
    """On-disk cache of densely decoded frames with LRU eviction.

    `max_clips` / `max_bytes` bound the cache; when exceeded the least
    recently used clip directories are removed. Pass None to disable a bound.
    """

    def __init__(self, root, *, size: int = DEFAULT_SIZE, quality: int = DEFAULT_QUALITY,
                 max_clips: int | None = None, max_bytes: int | None = None) -> None:
        self.root = pathlib.Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.size = size
        self.quality = quality
        self.max_clips = max_clips
        self.max_bytes = max_bytes
        self._index_path = self.root / ".lru.json"
        self._order: OrderedDict[str, float] = self._load_index()

    # ----------------------------------------------------------------- index
    def _load_index(self) -> OrderedDict[str, float]:
        try:
            raw = json.loads(self._index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            raw = {}
        return OrderedDict(sorted(raw.items(), key=lambda kv: kv[1]))

    def _save_index(self) -> None:
        self._index_path.write_text(json.dumps(self._order), encoding="utf-8")

    def _touch(self, clip_id: str) -> None:
        self._order.pop(clip_id, None)
        self._order[clip_id] = time.time()
        self._save_index()

    # ----------------------------------------------------------------- size
    def _bytes_used(self) -> int:
        total = 0
        for cid in self._order:
            d = self.root / cid
            if d.exists():
                total += sum(f.stat().st_size for f in d.rglob("*.jpg"))
        return total

    def _evict(self) -> None:
        while True:
            clips = [c for c in list(self._order) if (self.root / c).exists()]
            over_clips = self.max_clips is not None and len(clips) > self.max_clips
            over_bytes = (self.max_bytes is not None
                          and self._bytes_used() > self.max_bytes)
            if not (over_clips or over_bytes):
                break
            if len(clips) <= 1:
                break
            # remove oldest
            oldest = next(iter(self._order))
            d = self.root / oldest
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)
            self._order.pop(oldest, None)
            self._save_index()

    # ----------------------------------------------------------------- api
    def get(self, video) -> list[pathlib.Path]:
        """Return dense frame paths for `video`, decoding on first use."""
        video = pathlib.Path(video)
        clip_id = _clip_id(video)
        dest = self.root / clip_id
        if not (dest.exists() and any(dest.glob("*.jpg"))):
            _decode(video, self.root, self.size, self.quality)
        self._touch(clip_id)
        self._evict()
        return sorted(dest.glob("*.jpg"))

    def evict(self) -> None:
        self._evict()

    @staticmethod
    def subsample(frames: Sequence[pathlib.Path], fps: float, cache_fps: float | None = None) -> list[pathlib.Path]:
        """Pick frames from a dense list at `fps` frames/sec.

        If `cache_fps` is None it is inferred from the frame filenames.
        Returns a subset of `frames` (never invents frames).
        """
        frames = list(frames)
        if not frames or fps <= 0:
            return list(frames)
        if cache_fps is None:
            # infer from timestamps
            ts = []
            for p in frames:
                parts = pathlib.Path(p).stem.split("_")
                if len(parts) == 2 and parts[1].isdigit():
                    ts.append(int(parts[1]) / 1000.0)
                else:
                    ts = None
                    break
            if ts and len(ts) > 1 and ts[-1] > ts[0]:
                cache_fps = (len(ts) - 1) / (ts[-1] - ts[0])
            else:
                cache_fps = fps
        step = max(1, round(cache_fps / fps))
        return frames[::step]


# ---------------------------------------------------------------- module api

def dense_frames(video, cache_root, *, size: int = DEFAULT_SIZE, quality: int = DEFAULT_QUALITY) -> list[pathlib.Path]:
    """Convenience: decode `video` at native fps into `cache_root`, return paths."""
    pool = FramePool(cache_root, size=size, quality=quality)
    return pool.get(video)


def decode_one(video, out_dir, *, size: int = DEFAULT_SIZE, quality: int = DEFAULT_QUALITY):
    """Parity with scripts.extract_frames.extract_one, but at native fps."""
    clip_id = _clip_id(pathlib.Path(video))
    n, status = _decode(pathlib.Path(video), pathlib.Path(out_dir), size, quality)
    return clip_id, n, status
