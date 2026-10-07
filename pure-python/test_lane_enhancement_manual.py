from pathlib import Path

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

    print(
        "=== Low-light enhancement + "
        "lane detection evaluation pilot ==="
    )

    for name, algorithm in algorithms.items():
        enhanced_frame = image_processor.process(
            source,
            algorithm,
            parameters,
        )

        lane_result = lane_detector.detect(
            enhanced_frame
        )

        evaluation = LaneEvaluator.evaluate(
            detected_left=lane_result.left_lane,
            detected_right=lane_result.right_lane,
            ground_truth_left=LEFT_GROUND_TRUTH,
            ground_truth_right=RIGHT_GROUND_TRUTH,
        )

        print()
        print(f"Algorithm: {name}")

        print(
            f"Detection success: "
            f"{lane_result.success}"
        )

        print(
            f"Detected lanes: "
            f"{evaluation.detected_lane_count}/2"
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
            f"{enhanced_frame.mean():.2f}"
        )

        print(
            f"Left lane: "
            f"{lane_result.left_lane}"
        )

        print(
            f"Right lane: "
            f"{lane_result.right_lane}"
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


if __name__ == "__main__":
    main()