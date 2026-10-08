import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from image_process import (
    ImageProcess,
    ProcessingAlgorithm,
    ProcessingParameters,
)
from lane_detection import (
    LaneDetector,
    LaneLine,
)
from lane_evaluation import LaneEvaluator


OUTPUT_DIRECTORY = Path(
    "lane_enhancement_outputs"
)

CSV_OUTPUT_PATH = (
    OUTPUT_DIRECTORY
    / "lane_enhancement_results.csv"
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


def create_low_light_road() -> np.ndarray:
    frame = np.full(
        (720, 1280, 3),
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

    low_light = np.clip(
        frame.astype(np.float32) * 0.18,
        0,
        255,
    ).astype(np.uint8)

    return low_light


def format_metric(
    value: float | None,
    unit: str,
) -> str:
    if value is None:
        return "N/A"

    return f"{value:.3f} {unit}"


def metric_for_csv(
    value: float | None,
) -> str:
    if value is None:
        return ""

    return f"{value:.6f}"


def main() -> None:
    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    source = create_low_light_road()

    image_processor = ImageProcess()
    lane_detector = LaneDetector()

    parameters = ProcessingParameters(
        gamma_value=0.6,
        clahe_clip_limit=4.0,
        clahe_grid_size=8,
    )

    algorithms = {
        "original": ProcessingAlgorithm.ORIGINAL,
        "gamma": ProcessingAlgorithm.GAMMA,
        "histogram_equalization": (
            ProcessingAlgorithm.HISTOGRAM
        ),
        "clahe": ProcessingAlgorithm.CLAHE,
    }

    cv2.imwrite(
        str(
            OUTPUT_DIRECTORY
            / "00_low_light_source.png"
        ),
        source,
    )

    rows: list[dict[str, object]] = []

    print(
        "=== Low-light enhancement + "
        "lane detection evaluation pilot ==="
    )

    for name, algorithm in algorithms.items():

        enhancement_start = perf_counter()

        enhanced_frame = image_processor.process(
            source,
            algorithm,
            parameters,
        )

        enhancement_end = perf_counter()

        lane_detection_start = perf_counter()

        lane_result = lane_detector.detect(
            enhanced_frame
        )

        lane_detection_end = perf_counter()

        enhancement_time_ms = (
            enhancement_end
            - enhancement_start
        ) * 1000.0

        lane_detection_time_ms = (
            lane_detection_end
            - lane_detection_start
        ) * 1000.0

        total_pipeline_time_ms = (
            enhancement_time_ms
            + lane_detection_time_ms
        )

        evaluation = LaneEvaluator.evaluate(
            detected_left=lane_result.left_lane,
            detected_right=lane_result.right_lane,
            ground_truth_left=LEFT_GROUND_TRUTH,
            ground_truth_right=RIGHT_GROUND_TRUTH,
        )

        mean_intensity = float(
            enhanced_frame.mean()
        )

        print()
        print(f"Algorithm: {name}")

        print(
            "Detection success: "
            f"{lane_result.success}"
        )

        print(
            "Detected boundaries: "
            f"{evaluation.detected_boundary_count}/2"
        )

        print(
            "Mean position error: "
            + format_metric(
                evaluation.mean_position_error_px,
                "px",
            )
        )

        print(
            "Mean angle error: "
            + format_metric(
                evaluation.mean_angle_error_deg,
                "deg",
            )
        )

        print(
            "Mean intensity: "
            f"{mean_intensity:.2f}"
        )

        print(
            "Enhancement time: "
            f"{enhancement_time_ms:.3f} ms"
        )

        print(
            "Lane detection time: "
            f"{lane_detection_time_ms:.3f} ms"
        )

        print(
            "Total pipeline time: "
            f"{total_pipeline_time_ms:.3f} ms"
        )

        print(
            f"Left lane: "
            f"{lane_result.left_lane}"
        )

        print(
            f"Right lane: "
            f"{lane_result.right_lane}"
        )

        rows.append(
            {
                "algorithm": name,
                "detection_success": (
                    lane_result.success
                ),
                "detected_boundaries": (
                    evaluation.detected_boundary_count
                ),
                "mean_position_error_px": (
                    metric_for_csv(
                        evaluation
                        .mean_position_error_px
                    )
                ),
                "mean_angle_error_deg": (
                    metric_for_csv(
                        evaluation
                        .mean_angle_error_deg
                    )
                ),
                "mean_intensity": (
                    f"{mean_intensity:.6f}"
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
            }
        )

        cv2.imwrite(
            str(
                OUTPUT_DIRECTORY
                / f"{name}_enhanced.png"
            ),
            enhanced_frame,
        )

        cv2.imwrite(
            str(
                OUTPUT_DIRECTORY
                / f"{name}_edges.png"
            ),
            lane_result.edge_frame,
        )

        cv2.imwrite(
            str(
                OUTPUT_DIRECTORY
                / f"{name}_lane_output.png"
            ),
            lane_result.output_frame,
        )

    with CSV_OUTPUT_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "algorithm",
                "detection_success",
                "detected_boundaries",
                "mean_position_error_px",
                "mean_angle_error_deg",
                "mean_intensity",
                "enhancement_time_ms",
                "lane_detection_time_ms",
                "total_pipeline_time_ms",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    print()
    print(
        "CSV results written to: "
        f"{CSV_OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()