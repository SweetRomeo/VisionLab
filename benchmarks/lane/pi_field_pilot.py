"""Record an IMX296 clip while displaying live ego-lane results on the Pi."""

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp
from threading import Event, Thread
from time import monotonic, monotonic_ns

import cv2
import numpy as np

from benchmarks.experiments.ai_hat_preflight import collect_environment, identify_hailo
from benchmarks.realtime.latest_frame_queue import LatestFrameQueue, ScheduledFrame
from benchmarks.realtime.picamera2_camera import iter_picamera2_frames

CAPTURE_SIZE = (1280, 720)
INPUT_SIZE = (640, 224)
TARGET_FPS = 30
CAPTURE_METADATA_FIELDS = {
    "sensor_timestamp_ns": "SensorTimestamp",
    "exposure_time_us": "ExposureTime",
    "analogue_gain": "AnalogueGain",
    "digital_gain": "DigitalGain",
}


def make_predictor(name, checkpoint, detector_config=None, *, recover_left_fit=False):
    details = {"detector": name, "inference_device": "CPU", "input": "original"}
    if name == "v2":
        pure_python = str(Path(__file__).resolve().parents[2] / "pure-python")
        if pure_python not in sys.path:
            sys.path.insert(0, pure_python)
        from lane_detection_compare import load_detector_parameters
        from lane_detection_v2 import LaneDetectorV2

        config_path = detector_config.expanduser().resolve() if detector_config else None
        detector = LaneDetectorV2(load_detector_parameters(config_path))
        details.update(detector_config=str(config_path) if config_path else None,
                       lane_detector_parameters=asdict(detector.parameters))

        def predict(frame):
            result = detector.detect(frame)
            return result.output_frame, result.status, result.left_lane, result.right_lane

    else:
        import torch
        from benchmarks.lane.learning.compare_lane_detectors import (
            CHECKPOINT, THRESHOLD, LaneDetector, TinyUNet, learned_mask, learned_pair,
        )
        from benchmarks.lane.learning.replay_tiny_unet import draw_result

        checkpoint = checkpoint or CHECKPOINT
        device = torch.device("cpu")
        model = TinyUNet().eval()
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(state["model_state_dict"])
        details.update(checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                       threshold=THRESHOLD, torch=str(torch.__version__))

        if name == "adaptive-hybrid":
            from benchmarks.lane.learning.tape_refinement import (
                GAMMA, LEFT_RADIUS_SCALE, PROFILE, evaluate_adaptive_mask, wider_left,
            )
            from lane_detection_compare import load_detector_parameters

            detector = LaneDetector(load_detector_parameters(PROFILE))
            stages = Counter()
            details.update(detector_config=str(PROFILE), gamma=GAMMA,
                           recover_left_fit=recover_left_fit,
                           left_radius_scale=LEFT_RADIUS_SCALE if recover_left_fit else None,
                           lane_detector_parameters=asdict(detector.parameters),
                           wide_parameters=asdict(wider_left(detector.parameters)),
                           adaptive_final_stage=stages)

            def segment(frame):
                return learned_mask(model, device, frame)

            def detect(frame):
                result = evaluate_adaptive_mask(segment(frame), frame, detector, segment,
                                                recover_left_fit=recover_left_fit)
                stages[result.stage] += 1
                return result.pair
        else:
            detector = LaneDetector()

            def detect(frame):
                return learned_pair(model, device, detector, frame)

        @torch.inference_mode()
        def predict(frame):
            pair = detect(frame)
            draw_result(frame, pair)
            return frame, pair.status, pair.left, pair.right

    return predict, details


def verify_recording(path, count):
    capture = cv2.VideoCapture(str(path))
    try:
        decoded = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape[1::-1] != CAPTURE_SIZE:
                raise RuntimeError(f"Unexpected image dimensions in {path}")
            decoded += 1
        if decoded != count:
            raise RuntimeError(f"Expected {count} recorded frames, read {decoded} from {path}")
        return decoded
    finally:
        capture.release()


def run_capture(source, predict, folder, seconds, preview, report):
    queue = LatestFrameQueue()
    stop = Event()
    errors = []
    video = folder / (folder.name + ".avi")
    statuses = Counter()
    metadata_frames = dict.fromkeys(CAPTURE_METADATA_FIELDS, 0)
    latencies = []
    captured = skipped = 0
    first_ns = last_ns = last_result_ns = 0
    duration_reached = False
    report.update(video=video.name, captured_frames=0)

    def record():
        nonlocal captured, skipped, first_ns, last_ns, duration_reached
        writer = None
        try:
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), TARGET_FPS, CAPTURE_SIZE)
            if not writer.isOpened():
                raise RuntimeError("Could not open the MJPEG/AVI writer")
            with (folder / "capture.csv").open("x", newline="") as file:
                rows = csv.writer(file)
                rows.writerow(["frame", "received_monotonic_ns", *CAPTURE_METADATA_FIELDS])
                for sample in source:
                    now = monotonic_ns()
                    if stop.is_set():
                        break
                    if captured and (now - first_ns) / 1e9 >= seconds:
                        duration_reached = True
                        break
                    if not captured:
                        first_ns = now
                    last_ns = now
                    frame, metadata = sample if isinstance(sample, tuple) else (sample, {})
                    captured += 1
                    writer.write(frame)
                    values = []
                    for column, key in CAPTURE_METADATA_FIELDS.items():
                        value = metadata.get(key)
                        values.append(value)
                        if value is not None:
                            metadata_frames[column] += 1
                    rows.writerow([captured, now, *values])
                    item = ScheduledFrame(captured, now, monotonic_ns(), frame)
                    if queue.put(item) is not None:
                        skipped += 1
        except Exception as error:
            errors.append(error)
        finally:
            try:
                try:
                    if writer is not None:
                        writer.release()
                finally:
                    source.close()
            except Exception as error:
                errors.append(error)
            finally:
                queue.close()

    worker = Thread(target=record, name="camera-recorder")
    worker.start()
    reason = "source_ended"
    try:
        with (folder / "lanes.csv").open("x", newline="") as file:
            rows = csv.writer(file)
            rows.writerow(["frame", "status", "received_to_result_ms",
                           "lx1", "ly1", "lx2", "ly2", "rx1", "ry1", "rx2", "ry2"])
            next_log = 0.0
            while (item := queue.get()) is not None:
                resized = cv2.resize(item.payload, INPUT_SIZE, interpolation=cv2.INTER_AREA)
                overlay, status, left, right = predict(resized)
                quit_requested = False
                if preview:
                    cv2.putText(overlay, status, (10, 48), cv2.FONT_HERSHEY_SIMPLEX,
                                0.55, (255, 255, 255), 1)
                    cv2.imshow("VisionLab lane pilot", overlay)
                    quit_requested = (cv2.waitKey(1) & 0xff) in (27, ord("q"))
                last_result_ns = monotonic_ns()
                latency = (last_result_ns - item.scheduled_timestamp_ns) / 1e6
                latencies.append(latency)
                statuses[status] += 1
                endpoints = []
                for line in (left, right):
                    endpoints.extend([line.x1, line.y1, line.x2, line.y2] if line else [""] * 4)
                rows.writerow([item.frame_index, status, round(latency, 3), *endpoints])
                if monotonic() >= next_log:
                    print(f"Frame {item.frame_index}: {status}, {latency:.1f} ms", flush=True)
                    next_log = monotonic() + 1
                if quit_requested:
                    reason = "stopped_by_user"
                    break
    except KeyboardInterrupt:
        reason = "stopped_by_user"
    finally:
        stop.set()
        worker.join()
        if preview:
            cv2.destroyAllWindows()
        report.update(
            captured_frames=captured, processed_frames=len(latencies),
            replaced_before_inference=skipped, unprocessed_at_stop=captured - skipped - len(latencies),
            statuses=dict(statuses), camera_metadata_frame_counts=metadata_frames,
        )
    if errors:
        raise errors[0]
    if not captured or not latencies:
        raise RuntimeError("No usable camera frames or lane results")
    elapsed = (last_ns - first_ns) / 1e9
    processing_window = (last_result_ns - first_ns) / 1e9
    print(f"Checking {captured} recorded frames...", flush=True)
    report.update(
        decoded_video_frames=verify_recording(video, captured),
        video_bytes=video.stat().st_size,
        acquired_fps=(captured - 1) / elapsed if elapsed > 0 else None,
        processed_fps=len(latencies) / processing_window if processing_window > 0 else None,
        received_to_result_ms_p50=float(np.percentile(latencies, 50)),
        received_to_result_ms_p95=float(np.percentile(latencies, 95)),
        stop_reason="duration_reached" if duration_reached and reason != "stopped_by_user" else reason,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--preview", action="store_true", help="Show overlays on the Pi desktop")
    parser.add_argument("--detector", choices=("v2", "tiny-unet", "adaptive-hybrid"), default="v2")
    parser.add_argument("--recover-left-fit", action="store_true",
                        help="Enable V2-confirmed left tape recovery in adaptive hybrid")
    parser.add_argument("--detector-config", type=Path, help="JSON parameter overrides for the V2 detector")
    parser.add_argument("--checkpoint", type=Path, help="Tiny U-Net weights (defaults to the PC pilot checkpoint)")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results/lane/field"))
    args = parser.parse_args()
    if args.recover_left_fit and args.detector != "adaptive-hybrid":
        parser.error("--recover-left-fit requires --detector adaptive-hybrid")
    if args.detector_config and args.detector != "v2":
        parser.error("--detector-config requires --detector v2")
    if not math.isfinite(args.seconds) or args.seconds <= 0 or args.camera_index < 0:
        parser.error("Choose a positive duration and non-negative camera index")
    if args.preview and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        parser.error("Use the Pi desktop for --preview, or omit it for a terminal-only run")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    start = datetime.now(timezone.utc)
    folder = Path(mkdtemp(dir=args.output_dir, prefix=start.strftime("field_%Y%m%d_%H%M%S_")))
    print(f"Run directory: {folder.resolve()}", flush=True)
    metadata = {
        "started_utc": start.isoformat(), "seconds_requested": args.seconds,
        "requested_capture_size": CAPTURE_SIZE, "requested_fps": TARGET_FPS,
        "input_size": INPUT_SIZE, "preview": args.preview, "opencv": cv2.__version__,
        "camera_index": args.camera_index, "environment": collect_environment(),
    }
    metadata["environment"]["accelerator_detection"] = identify_hailo()

    def camera_model(model):
        metadata["camera_model"] = model
        if model and "imx296" not in model.lower():
            raise RuntimeError(f"Selected camera {args.camera_index} reports {model}; expected IMX296")

    def capture_mode(width, height, fps):
        metadata["effective_capture_mode"] = {"width": width, "height": height, "configured_fps": fps}

    try:
        predict, details = make_predictor(args.detector, args.checkpoint, args.detector_config,
                                         recover_left_fit=args.recover_left_fit)
        metadata.update(details)
        predict(np.zeros((INPUT_SIZE[1], INPUT_SIZE[0], 3), np.uint8))
        if "adaptive_final_stage" in metadata:
            metadata["adaptive_final_stage"].clear()  # Exclude the warm-up frame.
        source = iter_picamera2_frames(args.camera_index, width=CAPTURE_SIZE[0], height=CAPTURE_SIZE[1],
                                      fps=TARGET_FPS, camera_model_reporter=camera_model,
                                      capture_mode_reporter=capture_mode, include_frame_metadata=True)
        run_capture(source, predict, folder, args.seconds, args.preview, metadata)
        if metadata["stop_reason"] == "source_ended":
            raise RuntimeError("Camera stopped delivering frames before the requested duration")
        metadata["environment"]["camera_validation"] = "frames_recorded"
        metadata["status"] = "complete"
        print(f"Recorded {metadata['decoded_video_frames']} frames. "
              f"Processed {metadata['processed_frames']} at {metadata['processed_fps']:.1f} FPS.", flush=True)
    except Exception as error:
        metadata.update(status="failed", error=str(error))
        raise
    finally:
        (folder / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(f"Run summary: {(folder / 'summary.json').resolve()}", flush=True)


if __name__ == "__main__":
    main()
