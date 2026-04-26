"""Real-time truck load documentation entry point.

Usage:
    python -m truck_load_docs.app --source 0          # webcam
    python -m truck_load_docs.app --source video.mp4  # video file
    python -m truck_load_docs.app --source rtsp://... # IP camera

Press 'q' in the preview window to stop early. A manifest JSON and per-item
snapshots are written to --output (default: ./output).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from .detector import Detector
from .documenter import LoadDocumenter
from .stream import VideoStream, writer
from .tracker import CentroidTracker
from .visualize import annotate


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Truck load documentation MVP (real-time CV)")
    p.add_argument("--source", default="0", help="Video source: webcam index, file path, or RTSP URL")
    p.add_argument("--model", default="yolov8n.pt", help="Ultralytics YOLO weights path")
    p.add_argument("--output", default="output", help="Directory for manifest and snapshots")
    p.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold")
    p.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    p.add_argument("--device", default=None, help="Inference device (e.g. 'cpu', '0')")
    p.add_argument("--confirm-frames", type=int, default=5,
                   help="Frames an object must persist before it is documented")
    p.add_argument("--max-distance", type=float, default=75.0,
                   help="Max centroid distance (px) for tracker association")
    p.add_argument("--max-missed", type=int, default=15,
                   help="Frames a track may be missed before being dropped")
    p.add_argument("--no-display", action="store_true", help="Disable preview window")
    p.add_argument("--no-snapshots", action="store_true", help="Disable saving cropped snapshots")
    p.add_argument("--save-video", default=None, help="Optional path to save annotated mp4")
    p.add_argument("--max-frames", type=int, default=0,
                   help="Stop after N frames (0 = unlimited)")
    return p.parse_args(argv)


def run(args: argparse.Namespace) -> int:
    detector = Detector(
        model_path=args.model,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        device=args.device,
    )
    tracker = CentroidTracker(max_distance=args.max_distance, max_missed=args.max_missed)
    documenter = LoadDocumenter(
        output_dir=args.output,
        confirm_after_frames=args.confirm_frames,
        save_snapshots=not args.no_snapshots,
    )

    print(f"[truck-load-docs] session={documenter.session_id} source={args.source!r}")
    stream = VideoStream(args.source)
    video_writer_ctx = None

    try:
        stream.open()
    except RuntimeError as exc:
        print(f"[truck-load-docs] ERROR: {exc}", file=sys.stderr)
        return 2

    try:
        if args.save_video:
            Path(args.save_video).parent.mkdir(parents=True, exist_ok=True)
            video_writer_ctx = writer(args.save_video, stream.fps or 30.0, stream.frame_size)
            video_out = video_writer_ctx.__enter__()
        else:
            video_out = None

        last_log = time.time()
        frame_count = 0
        for frame_index, frame in enumerate(stream):
            detections = detector.detect(frame)
            tracks = tracker.update(detections, detector.category_of)
            events = documenter.update(frame, tracks.values(), frame_index)

            for ev in events:
                print(
                    f"[truck-load-docs] +{ev.category}/{ev.class_name} "
                    f"id={ev.track_id} conf={ev.confidence:.2f} frame={frame_index}"
                )

            annotated = annotate(
                frame, tracks, documenter.manifest.counts_by_category, frame_index
            )
            if video_out is not None:
                video_out.write(annotated)
            if not args.no_display:
                cv2.imshow("truck-load-docs", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[truck-load-docs] stop requested by user")
                    break

            frame_count += 1
            if time.time() - last_log >= 5.0:
                last_log = time.time()
                print(
                    f"[truck-load-docs] frame={frame_index} "
                    f"active_tracks={len(tracks)} "
                    f"counts={documenter.manifest.counts_by_category}"
                )
            if args.max_frames and frame_count >= args.max_frames:
                break
    finally:
        if video_writer_ctx is not None:
            video_writer_ctx.__exit__(None, None, None)
        stream.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        manifest_path = documenter.finalize()
        print(f"[truck-load-docs] manifest written to {manifest_path}")
        print(f"[truck-load-docs] totals by class: {documenter.manifest.counts_by_class}")
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
