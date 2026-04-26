"""Frame annotation helpers."""

from __future__ import annotations

import cv2
import numpy as np

from .tracker import TrackedObject

_CATEGORY_COLOR = {
    "vehicle": (0, 165, 255),   # orange
    "person": (255, 200, 0),    # cyan-blue
    "load_item": (0, 220, 0),   # green
    "other": (200, 200, 200),
}


def annotate(
    frame: np.ndarray,
    tracks: dict[int, TrackedObject],
    counts_by_category: dict[str, int],
    frame_index: int,
) -> np.ndarray:
    out = frame.copy()
    for track in tracks.values():
        color = _CATEGORY_COLOR.get(track.category, (200, 200, 200))
        x1, y1, x2, y2 = track.bbox
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"#{track.track_id} {track.class_name} {track.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(
            out, label, (x1 + 2, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA,
        )

    hud_lines = [f"frame {frame_index}"]
    for cat in ("vehicle", "load_item", "person"):
        hud_lines.append(f"{cat}: {counts_by_category.get(cat, 0)}")
    y = 24
    for line in hud_lines:
        cv2.putText(
            out, line, (12, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA,
        )
        cv2.putText(
            out, line, (12, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA,
        )
        y += 22
    return out
