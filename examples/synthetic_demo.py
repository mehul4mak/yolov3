"""End-to-end pipeline demo using synthetic detections.

This bypasses YOLO so the tracker + documenter can be exercised without
downloading model weights or running inference. It generates a simulated
loading scene where boxes move across the frame, ensuring the system
documents each unique item exactly once.

Run:
    python examples/synthetic_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from truck_load_docs.detector import Detection
from truck_load_docs.documenter import LoadDocumenter
from truck_load_docs.tracker import CentroidTracker
from truck_load_docs.visualize import annotate


def fake_category_of(class_name: str) -> str:
    return {
        "truck": "vehicle",
        "person": "person",
    }.get(class_name, "load_item")


def make_frame(t: int) -> tuple[np.ndarray, list[Detection]]:
    frame = np.full((360, 640, 3), 32, dtype=np.uint8)
    cv2.rectangle(frame, (0, 250), (640, 360), (60, 60, 60), -1)  # ground
    cv2.rectangle(frame, (430, 90), (640, 280), (40, 80, 140), -1)  # truck shape

    detections: list[Detection] = []

    # A static truck on the right.
    detections.append(Detection(
        class_id=7, class_name="truck", confidence=0.92,
        x1=430, y1=90, x2=640, y2=280,
    ))

    # A person walking right.
    px = 60 + (t * 3) % 360
    cv2.rectangle(frame, (px, 200), (px + 30, 270), (220, 220, 220), -1)
    detections.append(Detection(
        class_id=0, class_name="person", confidence=0.88,
        x1=px, y1=200, x2=px + 30, y2=270,
    ))

    # Three boxes moving toward the truck on a conveyor.
    for i, offset in enumerate((0, 60, 120)):
        bx = 80 + (t * 4 + offset) % 380
        by = 230
        cv2.rectangle(frame, (bx, by), (bx + 40, by + 35), (40, 140, 40), -1)
        cv2.rectangle(frame, (bx, by), (bx + 40, by + 35), (10, 80, 10), 2)
        detections.append(Detection(
            class_id=24 + i, class_name="suitcase", confidence=0.80,
            x1=bx, y1=by, x2=bx + 40, y2=by + 35,
        ))

    return frame, detections


def main() -> int:
    out_dir = Path(__file__).resolve().parents[1] / "output" / "synthetic"
    tracker = CentroidTracker(max_distance=80, max_missed=10)
    documenter = LoadDocumenter(
        output_dir=out_dir,
        confirm_after_frames=3,
        save_snapshots=True,
    )

    total_frames = 90
    for t in range(total_frames):
        frame, detections = make_frame(t)
        tracks = tracker.update(detections, fake_category_of)
        events = documenter.update(frame, tracks.values(), t)
        for ev in events:
            print(f"frame {t:3d}: documented {ev.class_name} id={ev.track_id}")

        annotated = annotate(frame, tracks, documenter.manifest.counts_by_category, t)
        # Save an occasional debug image so we can inspect output offline.
        if t in (0, total_frames // 2, total_frames - 1):
            cv2.imwrite(str(out_dir / f"preview_f{t:03d}.jpg"), annotated)

    manifest_path = documenter.finalize()
    print(f"\nManifest: {manifest_path}")
    print(f"Counts by class:    {documenter.manifest.counts_by_class}")
    print(f"Counts by category: {documenter.manifest.counts_by_category}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
