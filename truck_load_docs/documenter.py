"""Load manifest documentation.

The documenter is the "AI documentation" layer of the MVP: when a tracked
object has been seen on enough consecutive frames it is considered confirmed,
a cropped snapshot is saved to disk, and an entry is appended to a JSONL
event log. At the end of a session a manifest summarises totals per class.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from .tracker import TrackedObject


@dataclass
class LoadEvent:
    track_id: int
    class_name: str
    category: str
    confidence: float
    bbox: tuple[int, int, int, int]
    timestamp: float
    iso_time: str
    frame_index: int
    snapshot_path: str | None


@dataclass
class LoadManifest:
    session_id: str
    started_at: str
    ended_at: str | None = None
    total_frames: int = 0
    counts_by_class: dict[str, int] = field(default_factory=dict)
    counts_by_category: dict[str, int] = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)


class LoadDocumenter:
    """Confirms tracked objects, saves snapshots, writes manifest."""

    def __init__(
        self,
        output_dir: str | Path = "output",
        confirm_after_frames: int = 5,
        save_snapshots: bool = True,
        session_id: str | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.snapshots_dir = self.output_dir / "snapshots"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if save_snapshots:
            self.snapshots_dir.mkdir(parents=True, exist_ok=True)

        self.confirm_after_frames = confirm_after_frames
        self.save_snapshots = save_snapshots

        self.session_id = session_id or time.strftime("%Y%m%d_%H%M%S")
        self.manifest = LoadManifest(
            session_id=self.session_id,
            started_at=_iso_now(),
        )

        self._track_seen_count: dict[int, int] = {}
        self._events_path = self.output_dir / f"events_{self.session_id}.jsonl"
        # Truncate any stale events file for this session.
        self._events_path.write_text("")

    def update(
        self,
        frame: np.ndarray,
        tracks: Iterable[TrackedObject],
        frame_index: int,
    ) -> list[LoadEvent]:
        """Confirm new tracks; return events emitted on this frame."""
        self.manifest.total_frames = max(self.manifest.total_frames, frame_index + 1)
        emitted: list[LoadEvent] = []

        for track in tracks:
            if track.counted:
                continue
            self._track_seen_count[track.track_id] = (
                self._track_seen_count.get(track.track_id, 0) + 1
            )
            if self._track_seen_count[track.track_id] < self.confirm_after_frames:
                continue

            track.counted = True
            snapshot_path = (
                self._save_snapshot(frame, track, frame_index)
                if self.save_snapshots
                else None
            )
            now = time.time()
            event = LoadEvent(
                track_id=track.track_id,
                class_name=track.class_name,
                category=track.category,
                confidence=round(track.confidence, 4),
                bbox=track.bbox,
                timestamp=now,
                iso_time=_iso_now(),
                frame_index=frame_index,
                snapshot_path=str(snapshot_path) if snapshot_path else None,
            )
            self._record(event)
            emitted.append(event)
        return emitted

    def _save_snapshot(
        self, frame: np.ndarray, track: TrackedObject, frame_index: int
    ) -> Path | None:
        x1, y1, x2, y2 = track.bbox
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        crop = frame[y1:y2, x1:x2]
        path = self.snapshots_dir / (
            f"{self.session_id}_f{frame_index:06d}_id{track.track_id}_"
            f"{track.class_name.replace(' ', '_')}.jpg"
        )
        cv2.imwrite(str(path), crop)
        return path

    def _record(self, event: LoadEvent) -> None:
        # Update aggregate counts (only count load_items + vehicles, not people).
        if event.category in ("load_item", "vehicle"):
            self.manifest.counts_by_class[event.class_name] = (
                self.manifest.counts_by_class.get(event.class_name, 0) + 1
            )
            self.manifest.counts_by_category[event.category] = (
                self.manifest.counts_by_category.get(event.category, 0) + 1
            )

        record = asdict(event)
        self.manifest.events.append(record)
        with self._events_path.open("a") as fh:
            fh.write(json.dumps(record) + "\n")

    def finalize(self) -> Path:
        """Write the final manifest JSON and return its path."""
        self.manifest.ended_at = _iso_now()
        manifest_path = self.output_dir / f"manifest_{self.session_id}.json"
        with manifest_path.open("w") as fh:
            json.dump(asdict(self.manifest), fh, indent=2)
        return manifest_path


def _iso_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())
