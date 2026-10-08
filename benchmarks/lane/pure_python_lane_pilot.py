import csv
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PURE_PYTHON_DIRECTORY = (
    PROJECT_ROOT / "pure-python"
)

if str(PURE_PYTHON_DIRECTORY) not in sys.path:
    sys.path.insert(
        0,
        str(PURE_PYTHON_DIRECTORY),
    )


from image_process import (  # noqa: E402
    ImageProcess,
    ProcessingAlgorithm,
    ProcessingParameters,
)
from lane_detection import (  # noqa: E402
    LaneDetector,
    LaneLine,
)
from lane_evaluation import (  # noqa: E402
    LaneEvaluator,
)


WIDTH = 1280
HEIGHT = 720

WARMUP_FRAMES = 30
MEASURED_FRAMES = 100

TARGET_FPS = 30.0
DEADLINE_MS = 1000.0 / TARGET_FPS

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "benchmarks"
    / "results"
    / "lane"
)

FRAME_RESULTS_PATH = (
    OUTPUT_DIRECTORY
    / "pure_python_lane_pilot_frames.csv"
)

SUMMARY_RESULTS_PATH = (
    OUTPUT_DIRECTORY
    / "pure_python_lane_pilot_summary.csv"
)


LEFT_GROUND_TRUTH = LaneLine(
    x1=250,
    y1=719,
    x2=540,
    y2=430,
)

RIGHT_GROUND_TRUTH = LaneLine(
    x1=1030,
    y1=719,
    x2=740,
    y2=430,
)


ALGORITHMS = [
    (
        "original",
        ProcessingAlgorithm.ORIGINAL,
    ),
    (
        "gamma_correction",
        ProcessingAlgorithm.GAMMA,
    ),
    (
        "histogram_equalization",
        ProcessingAlgorithm.HISTOGRAM,
    ),
    (
        "clahe",
        ProcessingAlgorithm.CLAHE,
    ),
]


def create_low_light_road() -> np.ndarray:
    frame = np.full(
        (HEIGHT, WIDTH, 3),
        30,
        dtype=np.uint8,
    )

    cv2.line(
        frame,
        (
            LEFT_GROUND_TRUTH.x1,
            LEFT_GROUND_TRUTH.y1,
        ),
        (
            LEFT_GROUND_TRUTH.x2,
            LEFT_GROUND_TRUTH.y2,
        ),
        (220, 220, 220),
        12,
    )

    cv2.line(
        frame,
        (
            RIGHT_GROUND_TRUTH.x1,
            RIGHT_GROUND_TRUTH.y1,
        ),
        (
            RIGHT_GROUND_TRUTH.x2,
            RIGHT_GROUND_TRUTH.y2,
        ),
        (220, 220, 220),
        12,
    )

    return np.clip(
        frame.astype(np.float32) * 0.18,
        0,
        255,
    ).astype(np.uint8)


def percentile_95(
    values: list[float],
) -> float:
    if not values:
        raise ValueError(
            "Cannot calculate percentile "
            "for an empty list."
        )

    return float(
        np.percentile(
            values,
            95,
        )
    )


def mean_or_none(
    values: list[float],
) -> float | None:
    if not values:
        return None

    return float(
        statistics.mean(values)
    )


def csv_metric(
    value: float | None,
) -> str:
    if value is None:
        return ""

    return f"{value:.6f}"


def display_metric(
    value: float | None,
    unit: str,
) -> str:
    if value is None:
        return "N/A"

    return f"{value:.3f} {unit}"


def run_algorithm(
    *,
    source: np.ndarray,
    algorithm_name: str,
    algorithm: ProcessingAlgorithm,
    parameters: ProcessingParameters,
) -> tuple[
    list[dict[str, object]],
    dict[str, object],
]:
    image_processor = ImageProcess()
    lane_detector = LaneDetector()

    print()
    print(
        f"Running: {algorithm_name}"
    )

    print(
        f"Warm-up: {WARMUP_FRAMES} frames"
    )

    for _ in range(WARMUP_FRAMES):
        enhanced_frame = (
            image_processor.process(
                source,
                algorithm,
                parameters,
            )
        )

        lane_detector.detect(
            enhanced_frame
        )

    print(
        f"Measured: {MEASURED_FRAMES} frames"
    )

    frame_rows: list[
        dict[str, object]
    ] = []

    enhancement_times: list[float] = []
    lane_detection_times: list[float] = []
    total_pipeline_times: list[float] = []

    successful_position_errors: list[
        float
    ] = []

    successful_angle_errors: list[
        float
    ] = []

    successful_frames = 0
    deadline_misses = 0

    for frame_index in range(
        1,
        MEASURED_FRAMES + 1,
    ):
        enhancement_start_ns = (
            perf_counter_ns()
        )

        enhanced_frame = (
            image_processor.process(
                source,
                algorithm,
                parameters,
            )
        )

        enhancement_end_ns = (
            perf_counter_ns()
        )

        lane_start_ns = (
            perf_counter_ns()
        )

        lane_result = lane_detector.detect(
            enhanced_frame
        )

        lane_end_ns = (
            perf_counter_ns()
        )

        enhancement_time_ms = (
            enhancement_end_ns
            - enhancement_start_ns
        ) / 1_000_000.0

        lane_detection_time_ms = (
            lane_end_ns
            - lane_start_ns
        ) / 1_000_000.0

        total_pipeline_time_ms = (
            enhancement_time_ms
            + lane_detection_time_ms
        )

        evaluation = (
            LaneEvaluator.evaluate(
                detected_left=(
                    lane_result.left_lane
                ),
                detected_right=(
                    lane_result.right_lane
                ),
                ground_truth_left=(
                    LEFT_GROUND_TRUTH
                ),
                ground_truth_right=(
                    RIGHT_GROUND_TRUTH
                ),
            )
        )

        deadline_miss = (
            total_pipeline_time_ms
            > DEADLINE_MS
        )

        enhancement_times.append(
            enhancement_time_ms
        )

        lane_detection_times.append(
            lane_detection_time_ms
        )

        total_pipeline_times.append(
            total_pipeline_time_ms
        )

        if deadline_miss:
            deadline_misses += 1

        if evaluation.success:
            successful_frames += 1

            if (
                evaluation
                .mean_position_error_px
                is not None
            ):
                successful_position_errors.append(
                    evaluation
                    .mean_position_error_px
                )

            if (
                evaluation
                .mean_angle_error_deg
                is not None
            ):
                successful_angle_errors.append(
                    evaluation
                    .mean_angle_error_deg
                )

        frame_rows.append(
            {
                "architecture": (
                    "pure_python"
                ),
                "algorithm": (
                    algorithm_name
                ),
                "resolution": (
                    f"{WIDTH}x{HEIGHT}"
                ),
                "frame_index": (
                    frame_index
                ),
                "detection_success": (
                    evaluation.success
                ),
                "detected_boundaries": (
                    evaluation
                    .detected_boundary_count
                ),
                "mean_position_error_px": (
                    csv_metric(
                        evaluation
                        .mean_position_error_px
                    )
                ),
                "mean_angle_error_deg": (
                    csv_metric(
                        evaluation
                        .mean_angle_error_deg
                    )
                ),
                "enhancement_time_ms": (
                    f"{enhancement_time_ms:.6f}"
                ),
                "lane_detection_time_ms": (
                    f"{lane_detection_time_ms:.6f}"
                ),
                "total_pipeline_time_ms": (
                    f"{total_pipeline_time_ms:.6f}"
                ),
                "deadline_ms": (
                    f"{DEADLINE_MS:.6f}"
                ),
                "deadline_miss": (
                    deadline_miss
                ),
            }
        )

    detection_success_rate = (
        successful_frames
        / MEASURED_FRAMES
        * 100.0
    )

    deadline_miss_rate = (
        deadline_misses
        / MEASURED_FRAMES
        * 100.0
    )

    summary_row = {
        "architecture": "pure_python",
        "algorithm": algorithm_name,
        "resolution": (
            f"{WIDTH}x{HEIGHT}"
        ),
        "warmup_frames": (
            WARMUP_FRAMES
        ),
        "measured_frames": (
            MEASURED_FRAMES
        ),
        "target_fps": (
            f"{TARGET_FPS:.3f}"
        ),
        "deadline_ms": (
            f"{DEADLINE_MS:.6f}"
        ),
        "successful_frames": (
            successful_frames
        ),
        "detection_success_rate_pct": (
            f"{detection_success_rate:.6f}"
        ),
        "mean_position_error_px": (
            csv_metric(
                mean_or_none(
                    successful_position_errors
                )
            )
        ),
        "mean_angle_error_deg": (
            csv_metric(
                mean_or_none(
                    successful_angle_errors
                )
            )
        ),
        "enhancement_mean_ms": (
            f"{statistics.mean(enhancement_times):.6f}"
        ),
        "enhancement_median_ms": (
            f"{statistics.median(enhancement_times):.6f}"
        ),
        "enhancement_p95_ms": (
            f"{percentile_95(enhancement_times):.6f}"
        ),
        "lane_detection_mean_ms": (
            f"{statistics.mean(lane_detection_times):.6f}"
        ),
        "lane_detection_median_ms": (
            f"{statistics.median(lane_detection_times):.6f}"
        ),
        "lane_detection_p95_ms": (
            f"{percentile_95(lane_detection_times):.6f}"
        ),
        "total_pipeline_mean_ms": (
            f"{statistics.mean(total_pipeline_times):.6f}"
        ),
        "total_pipeline_median_ms": (
            f"{statistics.median(total_pipeline_times):.6f}"
        ),
        "total_pipeline_p95_ms": (
            f"{percentile_95(total_pipeline_times):.6f}"
        ),
        "deadline_misses": (
            deadline_misses
        ),
        "deadline_miss_rate_pct": (
            f"{deadline_miss_rate:.6f}"
        ),
    }

    print(
        "Detection success rate: "
        f"{detection_success_rate:.1f}%"
    )

    print(
        "Mean position error: "
        + display_metric(
            mean_or_none(
                successful_position_errors
            ),
            "px",
        )
    )

    print(
        "Mean angle error: "
        + display_metric(
            mean_or_none(
                successful_angle_errors
            ),
            "deg",
        )
    )

    print()
    print("Enhancement timing")
    print(
        "  Mean:   "
        f"{statistics.mean(enhancement_times):.3f} ms"
    )
    print(
        "  Median: "
        f"{statistics.median(enhancement_times):.3f} ms"
    )
    print(
        "  P95:    "
        f"{percentile_95(enhancement_times):.3f} ms"
    )

    print()
    print("Lane detection timing")
    print(
        "  Mean:   "
        f"{statistics.mean(lane_detection_times):.3f} ms"
    )
    print(
        "  Median: "
        f"{statistics.median(lane_detection_times):.3f} ms"
    )
    print(
        "  P95:    "
        f"{percentile_95(lane_detection_times):.3f} ms"
    )

    print()
    print("Total pipeline timing")
    print(
        "  Mean:   "
        f"{statistics.mean(total_pipeline_times):.3f} ms"
    )
    print(
        "  Median: "
        f"{statistics.median(total_pipeline_times):.3f} ms"
    )
    print(
        "  P95:    "
        f"{percentile_95(total_pipeline_times):.3f} ms"
    )

    print(
        "Deadline misses: "
        f"{deadline_misses}/"
        f"{MEASURED_FRAMES}"
    )

    return (
        frame_rows,
        summary_row,
    )


def main() -> None:
    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    source = create_low_light_road()

    parameters = ProcessingParameters(
        gamma_value=0.6,
        clahe_clip_limit=4.0,
        clahe_grid_size=8,
    )

    all_frame_rows: list[
        dict[str, object]
    ] = []

    summary_rows: list[
        dict[str, object]
    ] = []

    print(
        "=== Pure Python lane pilot benchmark ==="
    )

    print(
        f"Resolution: {WIDTH}x{HEIGHT}"
    )

    print(
        f"Target FPS: {TARGET_FPS:.1f}"
    )

    print(
        f"Deadline: {DEADLINE_MS:.3f} ms"
    )

    for (
        algorithm_name,
        algorithm,
    ) in ALGORITHMS:

        (
            frame_rows,
            summary_row,
        ) = run_algorithm(
            source=source,
            algorithm_name=algorithm_name,
            algorithm=algorithm,
            parameters=parameters,
        )

        all_frame_rows.extend(
            frame_rows
        )

        summary_rows.append(
            summary_row
        )

    frame_fieldnames = [
        "architecture",
        "algorithm",
        "resolution",
        "frame_index",
        "detection_success",
        "detected_boundaries",
        "mean_position_error_px",
        "mean_angle_error_deg",
        "enhancement_time_ms",
        "lane_detection_time_ms",
        "total_pipeline_time_ms",
        "deadline_ms",
        "deadline_miss",
    ]

    with FRAME_RESULTS_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as frame_file:
        writer = csv.DictWriter(
            frame_file,
            fieldnames=frame_fieldnames,
        )

        writer.writeheader()

        writer.writerows(
            all_frame_rows
        )

    summary_fieldnames = [
        "architecture",
        "algorithm",
        "resolution",
        "warmup_frames",
        "measured_frames",
        "target_fps",
        "deadline_ms",
        "successful_frames",
        "detection_success_rate_pct",
        "mean_position_error_px",
        "mean_angle_error_deg",
        "enhancement_mean_ms",
        "enhancement_median_ms",
        "enhancement_p95_ms",
        "lane_detection_mean_ms",
        "lane_detection_median_ms",
        "lane_detection_p95_ms",
        "total_pipeline_mean_ms",
        "total_pipeline_median_ms",
        "total_pipeline_p95_ms",
        "deadline_misses",
        "deadline_miss_rate_pct",
    ]

    with SUMMARY_RESULTS_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as summary_file:
        writer = csv.DictWriter(
            summary_file,
            fieldnames=summary_fieldnames,
        )

        writer.writeheader()

        writer.writerows(
            summary_rows
        )

    print()
    print(
        "Frame results: "
        f"{FRAME_RESULTS_PATH}"
    )

    print(
        "Summary results: "
        f"{SUMMARY_RESULTS_PATH}"
    )


if __name__ == "__main__":
    main()