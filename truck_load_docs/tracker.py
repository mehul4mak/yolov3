"""Lightweight centroid tracker.

A real production system would use DeepSORT / ByteTrack. For an MVP we keep
state minimal: each tracked object has a stable ID, a class, a centroid, and
a "missed" counter so we can drop it after it leaves the frame. This is enough
to count unique items being loaded without double-counting across frames.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from .detector import Detection


@dataclass
class TrackedObject:
    track_id: int
    class_name: str
    category: str
    centroid: tuple[int, int]
    bbox: tuple[int, int, int, int]
    confidence: float
    missed: int = 0
    counted: bool = False
    history: list[tuple[int, int]] = field(default_factory=list)


class CentroidTracker:
    """Greedy nearest-centroid tracker with class-aware matching."""

    def __init__(self, max_distance: float = 75.0, max_missed: int = 15) -> None:
        self.max_distance = max_distance
        self.max_missed = max_missed
        self._next_id = 1
        self.tracks: dict[int, TrackedObject] = {}

    def update(
        self,
        detections: Iterable[Detection],
        category_of,
    ) -> dict[int, TrackedObject]:
        detections = list(detections)

        # Mark every active track as missed; matched ones get reset below.
        for track in self.tracks.values():
            track.missed += 1

        unmatched_dets: list[int] = list(range(len(detections)))

        if self.tracks and detections:
            track_ids = list(self.tracks.keys())
            track_centroids = np.array(
                [self.tracks[tid].centroid for tid in track_ids], dtype=float
            )
            det_centroids = np.array([d.centroid for d in detections], dtype=float)

            # Pairwise distances; mask cross-class pairs out.
            dists = np.linalg.norm(
                track_centroids[:, None, :] - det_centroids[None, :, :], axis=2
            )
            for i, tid in enumerate(track_ids):
                t_class = self.tracks[tid].class_name
                for j, det in enumerate(detections):
                    if det.class_name != t_class:
                        dists[i, j] = np.inf

            # Greedy assignment: smallest distance first.
            used_tracks: set[int] = set()
            used_dets: set[int] = set()
            flat = np.argsort(dists, axis=None)
            for idx in flat:
                i, j = divmod(int(idx), dists.shape[1])
                if dists[i, j] > self.max_distance or not np.isfinite(dists[i, j]):
                    break
                if i in used_tracks or j in used_dets:
                    continue
                used_tracks.add(i)
                used_dets.add(j)

                tid = track_ids[i]
                det = detections[j]
                track = self.tracks[tid]
                track.centroid = det.centroid
                track.bbox = (det.x1, det.y1, det.x2, det.y2)
                track.confidence = det.confidence
                track.missed = 0
                track.history.append(det.centroid)
                if len(track.history) > 64:
                    track.history = track.history[-64:]

            unmatched_dets = [j for j in range(len(detections)) if j not in used_dets]

        # Spawn tracks for unmatched detections.
        for j in unmatched_dets:
            det = detections[j]
            tid = self._next_id
            self._next_id += 1
            self.tracks[tid] = TrackedObject(
                track_id=tid,
                class_name=det.class_name,
                category=category_of(det.class_name),
                centroid=det.centroid,
                bbox=(det.x1, det.y1, det.x2, det.y2),
                confidence=det.confidence,
                history=[det.centroid],
            )

        # Drop stale tracks.
        stale = [tid for tid, t in self.tracks.items() if t.missed > self.max_missed]
        for tid in stale:
            del self.tracks[tid]

        return self.tracks
