"""Video stream wrapper supporting webcam, file, or RTSP source."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import cv2
import numpy as np


class VideoStream:
    """Iterable wrapper around cv2.VideoCapture."""

    def __init__(self, source: str | int = 0) -> None:
        # Accept numeric strings ("0") for webcam indexes.
        if isinstance(source, str) and source.isdigit():
            source = int(source)
        self.source = source
        self.cap: cv2.VideoCapture | None = None

    def open(self) -> "VideoStream":
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video source: {self.source!r}")
        return self

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    @property
    def fps(self) -> float:
        if self.cap is None:
            return 0.0
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        return fps if fps and fps > 0 else 30.0

    @property
    def frame_size(self) -> tuple[int, int]:
        if self.cap is None:
            return (0, 0)
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (w, h)

    def __iter__(self) -> Iterator[np.ndarray]:
        if self.cap is None:
            raise RuntimeError("Stream not opened. Call open() or use as context manager.")
        while True:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                break
            yield frame

    def __enter__(self) -> "VideoStream":
        return self.open()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


@contextmanager
def writer(path: str, fps: float, frame_size: tuple[int, int]):
    """Context manager that yields an mp4 writer."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(path, fourcc, fps, frame_size)
    try:
        yield out
    finally:
        out.release()
