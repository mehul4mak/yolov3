"""YOLO object detector wrapper for truck load documentation.

Uses Ultralytics YOLO with COCO-pretrained weights. The MVP focuses on
classes likely to appear at a loading dock: truck, person, and a configurable
set of "load item" classes (boxes, suitcases, backpacks, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass
class Detection:
    """A single bounding-box detection in image coordinates."""

    class_id: int
    class_name: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def centroid(self) -> tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)


# COCO classes that are meaningful for a truck-loading scene.
DEFAULT_LOAD_CLASSES = (
    "backpack",
    "handbag",
    "suitcase",
    "bottle",
    "vase",
    "book",
    "laptop",
    "tv",
    "microwave",
    "oven",
    "refrigerator",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "sports ball",
)
DEFAULT_VEHICLE_CLASSES = ("truck", "car", "bus")
DEFAULT_PERSON_CLASSES = ("person",)


class Detector:
    """Thin wrapper around an Ultralytics YOLO model."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        device: str | None = None,
        load_classes: Iterable[str] = DEFAULT_LOAD_CLASSES,
        vehicle_classes: Iterable[str] = DEFAULT_VEHICLE_CLASSES,
        person_classes: Iterable[str] = DEFAULT_PERSON_CLASSES,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required. Install with: pip install ultralytics"
            ) from exc

        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device

        self.load_classes = set(load_classes)
        self.vehicle_classes = set(vehicle_classes)
        self.person_classes = set(person_classes)
        self.relevant_classes = (
            self.load_classes | self.vehicle_classes | self.person_classes
        )

    def category_of(self, class_name: str) -> str:
        if class_name in self.vehicle_classes:
            return "vehicle"
        if class_name in self.person_classes:
            return "person"
        if class_name in self.load_classes:
            return "load_item"
        return "other"

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run inference on a single BGR frame and return relevant detections."""
        kwargs = {"conf": self.conf_threshold, "iou": self.iou_threshold, "verbose": False}
        if self.device is not None:
            kwargs["device"] = self.device

        results = self.model.predict(frame, **kwargs)
        if not results:
            return []

        result = results[0]
        names = result.names
        detections: list[Detection] = []
        if result.boxes is None:
            return detections

        for box in result.boxes:
            cls_id = int(box.cls.item())
            cls_name = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else names[cls_id]
            if cls_name not in self.relevant_classes:
                continue
            conf = float(box.conf.item())
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            detections.append(
                Detection(
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=conf,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )
        return detections
