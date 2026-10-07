from pathlib import Path

import cv2
import numpy as np

from image_process import (
    ImageProcess,
    ProcessingAlgorithm,
    ProcessingParameters,
)
from lane_detection import LaneDetector


OUTPUT_DIRECTORY = Path(
    "lane_enhancement_outputs"
)


def create_low_light_road() -> np.ndarray:
    frame = np.full(
        (720, 1280, 3),
        30,
        dtype=np.uint8,
    )

    cv2.line(
        frame,
        (250, 719),
        (540, 430),
        (220, 220, 220),
        12,
    )

    cv2.line(
        frame,
        (1030, 719),
        (740, 430),
        (220, 220, 220),
        12,
    )

    # Simulate a low-light image.
    low_light = np.clip(
        frame.astype(np.float32) * 0.18,
        0,
        255,
    ).astype(np.uint8)

    return low_light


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
        "lane detection pilot ==="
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

        print()
        print(f"Algorithm: {name}")
        print(
            f"Success: {lane_result.success}"
        )
        print(
            f"Left lane: {lane_result.left_lane}"
        )
        print(
            f"Right lane: {lane_result.right_lane}"
        )
        print(
            "Mean intensity: "
            f"{enhanced_frame.mean():.2f}"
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