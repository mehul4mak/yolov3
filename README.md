# Truck Load Documentation — AI CV (Real-Time MVP)

A proof-of-concept that documents what is loaded onto/off a truck in real time
using computer vision. Each unique item that crosses the camera is logged with
a timestamp, a confidence score, a cropped snapshot, and an aggregated count
in a session manifest. The repo also keeps the original YOLOv3 PyTorch
implementation under `YOLOv3/` for reference and as an alternate detector
backend.

## What it does

```
  ┌──────────────┐   ┌──────────┐   ┌──────────────┐   ┌────────────────┐
  │ Video stream │ → │ Detector │ → │   Tracker    │ → │  Documenter    │
  │ webcam/file/ │   │  (YOLO)  │   │  (centroid,  │   │ (manifest.json │
  │   RTSP       │   │          │   │  per-class)  │   │  + snapshots)  │
  └──────────────┘   └──────────┘   └──────────────┘   └────────────────┘
```

- **Detector** — Ultralytics YOLO (default `yolov8n.pt`, COCO-pretrained).
  Filters detections to `truck`, `person`, and a configurable list of
  load-item classes (boxes, suitcases, appliances, …).
- **Tracker** — class-aware greedy centroid tracker that assigns stable IDs so
  the same object is not counted on every frame.
- **Documenter** — once a track has persisted for `--confirm-frames` frames it
  is written to a JSONL event log and an aggregated `manifest_<session>.json`,
  with a cropped snapshot saved per item.
- **Visualizer** — annotated preview window and optional MP4 recording.

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
# Webcam (device 0)
python -m truck_load_docs.app --source 0

# Video file
python -m truck_load_docs.app --source ./loading_dock.mp4 --save-video output/run.mp4

# RTSP IP camera
python -m truck_load_docs.app --source rtsp://user:pass@host/stream --no-display

# Headless smoke test (no model, no camera) — synthetic detections
python examples/synthetic_demo.py
```

Press `q` in the preview window to stop. Outputs land in `--output`
(default `./output`):

```
output/
├── manifest_<session>.json     # full session summary + every event
├── events_<session>.jsonl      # streaming event log (one JSON per line)
└── snapshots/
    └── <session>_f000123_id7_suitcase.jpg
```

### Sample manifest

```json
{
  "session_id": "20260426_143448",
  "started_at": "2026-04-26T14:34:48",
  "ended_at":   "2026-04-26T14:35:12",
  "total_frames": 90,
  "counts_by_class":    {"truck": 1, "suitcase": 5},
  "counts_by_category": {"vehicle": 1, "load_item": 5},
  "events": [
    {"track_id": 1, "class_name": "truck", "category": "vehicle",
     "confidence": 0.92, "frame_index": 2, "iso_time": "...",
     "snapshot_path": "output/snapshots/..._truck.jpg",
     "bbox": [430, 90, 640, 280], "timestamp": 1777214088.08}
  ]
}
```

## CLI reference

| Flag | Default | Description |
|------|---------|-------------|
| `--source` | `0` | Webcam index, file path, or RTSP URL |
| `--model` | `yolov8n.pt` | Ultralytics YOLO weights |
| `--output` | `output` | Directory for manifest + snapshots |
| `--conf` | `0.35` | Detection confidence threshold |
| `--iou` | `0.45` | NMS IoU threshold |
| `--device` | auto | `cpu`, `0`, etc. |
| `--confirm-frames` | `5` | Frames an object must persist before being logged |
| `--max-distance` | `75` | Max centroid distance (px) for tracker association |
| `--max-missed` | `15` | Frames a track may go unmatched before being dropped |
| `--save-video` | – | Write annotated MP4 |
| `--no-display` | off | Headless mode |
| `--no-snapshots` | off | Skip cropping per-item images |
| `--max-frames` | `0` | Stop after N frames (0 = unlimited) |

## Package layout

```
truck_load_docs/
├── app.py          # CLI entry: `python -m truck_load_docs.app`
├── detector.py     # YOLO wrapper, COCO class allow-lists
├── tracker.py      # Class-aware centroid tracker
├── documenter.py   # JSONL events + manifest.json + snapshots
├── stream.py       # cv2.VideoCapture wrapper
└── visualize.py    # Bounding-box / HUD annotation
examples/
└── synthetic_demo.py   # Run pipeline without a model or camera
YOLOv3/              # Original YOLOv3 PyTorch implementation (unchanged)
```

## Scope of the MVP

In scope: real-time detection → tracking → per-item documentation, manifest
output, snapshot capture, headless and live modes.

Out of scope (next steps):
- OCR of license plates / shipping labels.
- A directional "loading vs unloading" line crossing rule.
- A swap from centroid tracking to ByteTrack/DeepSORT for occlusion robustness.
- Domain-specific weights (pallets, crates, bins) — currently uses COCO classes.
- Server / dashboard for multi-camera fleets.

## License

See `LICENSE.txt`. The YOLOv3 implementation under `YOLOv3/` retains its
original attribution.
