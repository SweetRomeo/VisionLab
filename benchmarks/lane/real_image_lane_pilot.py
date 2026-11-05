import argparse
from dataclasses import asdict
import json
import sys
from pathlib import Path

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
from lane_detection import LaneDetector  # noqa: E402
from lane_detection_compare import load_detector_parameters  # noqa: E402


WIDTH = 1280
HEIGHT = 720

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "benchmarks"
    / "results"
    / "lane"
    / "real_image"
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


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run VisionLab lane detection on "
            "a real road image."
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to the input road image.",
    )
    parser.add_argument(
        "--detector-config",
        type=Path,
        help="Validated detector JSON, applied unchanged to all four methods.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIRECTORY,
        help="Directory for diagnostic images and results.json.",
    )

    return parser.parse_args()


def load_image(
    image_path: Path,
) -> np.ndarray:
    resolved_path = image_path.resolve()

    if not resolved_path.is_file():
        raise FileNotFoundError(
            f"Input image not found: "
            f"{resolved_path}"
        )

    frame = cv2.imread(
        str(resolved_path)
    )

    if frame is None or frame.size == 0:
        raise RuntimeError(
            "Input image could not be read."
        )

    return cv2.resize(
        frame,
        (WIDTH, HEIGHT),
        interpolation=cv2.INTER_LINEAR,
    )


def main() -> None:
    arguments = parse_arguments()
    config_path = (
        arguments.detector_config.expanduser().resolve()
        if arguments.detector_config else None
    )
    detector_parameters = load_detector_parameters(config_path)
    lane_detector = LaneDetector(detector_parameters)
    output_directory = arguments.output_dir.expanduser().resolve()

    source = load_image(
        arguments.input
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    image_processor = ImageProcess()

    parameters = ProcessingParameters(
        gamma_value=0.6,
        clahe_clip_limit=4.0,
        clahe_grid_size=8,
    )

    cv2.imwrite(
        str(
            output_directory
            / "00_source.png"
        ),
        source,
    )

    print(
        "=== Real image lane pilot ==="
    )

    print(
        f"Input: "
        f"{arguments.input.resolve()}"
    )

    print(
        f"Resolution: "
        f"{WIDTH}x{HEIGHT}"
    )

    report = {
        "schema_version": 1,
        "source_image": str(arguments.input.resolve()),
        "detector_config": str(config_path) if config_path else None,
        "frame_size": {"width": WIDTH, "height": HEIGHT},
        "lane_detector_parameters": asdict(detector_parameters),
        "processing_parameters": asdict(parameters),
        "algorithms": {},
        "note": "Accepted boundaries require visual verification; this is not an accuracy metric.",
    }

    for (
        algorithm_name,
        algorithm,
    ) in ALGORITHMS:

        enhanced_frame = (
            image_processor.process(
                source,
                algorithm,
                parameters,
            )
        )

        lane_result = (
            lane_detector.detect(
                enhanced_frame
            )
        )

        print()
        print(
            f"Algorithm: "
            f"{algorithm_name}"
        )

        print(
            "Detection success: "
            f"{lane_result.success}"
        )
        print(f"Status: {lane_result.status}")
        report["algorithms"][algorithm_name] = {
            "success": lane_result.success,
            "status": lane_result.status,
            "left_lane": asdict(lane_result.left_lane) if lane_result.left_lane else None,
            "right_lane": asdict(lane_result.right_lane) if lane_result.right_lane else None,
        }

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
                output_directory
                / (
                    f"{algorithm_name}"
                    "_enhanced.png"
                )
            ),
            enhanced_frame,
        )

        cv2.imwrite(
            str(
                output_directory
                / (
                    f"{algorithm_name}"
                    "_edges.png"
                )
            ),
            lane_result.edge_frame,
        )

        cv2.imwrite(
            str(
                output_directory
                / (
                    f"{algorithm_name}"
                    "_roi.png"
                )
            ),
            lane_result.roi_edge_frame,
        )

        cv2.imwrite(
            str(
                output_directory
                / (
                    f"{algorithm_name}"
                    "_lane_output.png"
                )
            ),
            lane_result.output_frame,
        )

    (output_directory / "results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8",
    )
    print()
    print(
        "Outputs written to: "
        f"{output_directory}"
    )


if __name__ == "__main__":
    main()
