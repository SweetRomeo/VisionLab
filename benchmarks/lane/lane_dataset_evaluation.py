import argparse
import csv
import statistics
import sys
from collections import Counter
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


from dataset_adapters.culane import (  # noqa: E402
    CulaneBoundary,
    load_culane_target_lane,
)
from image_process import (  # noqa: E402
    ImageProcess,
    ProcessingAlgorithm,
    ProcessingParameters,
)
from lane_detection import (  # noqa: E402
    LaneDetectionParameters,
    LaneDetector,
    LaneLine,
)
from lane_detection_v2 import (  # noqa: E402
    LaneDetectorV2,
)
from lane_evaluation import (  # noqa: E402
    LaneEvaluator,
)


DEFAULT_DATASET_ROOT = (
    PROJECT_ROOT
    / "benchmarks"
    / "data"
    / "lane_dataset"
)

DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "benchmarks"
    / "results"
    / "lane"
    / "culane"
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


CULANE_SPLIT_FILES = {
    "normal": "test0_normal.txt",
    "crowd": "test1_crowd.txt",
    "hlight": "test2_hlight.txt",
    "shadow": "test3_shadow.txt",
    "noline": "test4_noline.txt",
    "arrow": "test5_arrow.txt",
    "curve": "test6_curve.txt",
    "cross": "test7_cross.txt",
    "night": "test8_night.txt",
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate VisionLab lane detection "
            "on CULane dataset images."
        )
    )

    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help=(
            "Directory containing CULane "
            "driver_* directories."
        ),
    )

    parser.add_argument(
        "--max-images-per-driver",
        type=int,
        default=25,
        help=(
            "Maximum number of images sampled "
            "from each driver directory. "
            "Use 0 for all images."
        ),
    )

    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )

    parser.add_argument(
        "--disable-color-filter",
        action="store_true",
        help=(
            "Disable the lane-marking color filter "
            "for diagnostic evaluation."
        ),
    )

    parser.add_argument(
        "--detector-version",
        choices=("v1", "v2"),
        default="v1",
        help=(
            "Lane detector implementation to evaluate. "
            "Defaults to the frozen V1 baseline."
        ),
    )

    parser.add_argument(
        "--culane-split",
        choices=sorted(
            CULANE_SPLIT_FILES
        ),
        default=None,
        help=(
            "Use an official CULane test split "
            "from list/test_split."
        ),
    )

    parser.add_argument(
        "--save-debug-images",
        action="store_true",
        help=(
            "Save representative lane-detection "
            "debug visualizations."
        ),
    )

    parser.add_argument(
        "--max-debug-per-status",
        type=int,
        default=5,
        help=(
            "Maximum debug images saved per "
            "algorithm and detector status. "
            "Use 0 for unlimited."
        ),
    )

    parser.add_argument(
        "--write-calibration-manifest",
        action="store_true",
        help=(
            "Write the exact sampled image paths to "
            "calibration_manifest.csv so they can be "
            "excluded from later held-out evaluation."
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Allow existing CULane CSV output files "
            "to be replaced."
        ),
    )

    return parser.parse_args()


def discover_driver_directories(
    dataset_root: Path,
) -> list[Path]:
    if not dataset_root.is_dir():
        raise FileNotFoundError(
            f"Dataset root not found: "
            f"{dataset_root}"
        )

    directories = sorted(
        path
        for path in dataset_root.iterdir()
        if (
            path.is_dir()
            and path.name.startswith(
                "driver_"
            )
        )
    )

    if not directories:
        raise RuntimeError(
            "No CULane driver_* directories "
            f"found under {dataset_root}"
        )

    return directories


def discover_annotations(
    driver_directory: Path,
) -> list[Path]:
    return sorted(
        driver_directory.rglob(
            "*.lines.txt"
        )
    )


def sample_evenly(
    items: list[Path],
    maximum_count: int,
) -> list[Path]:
    if maximum_count < 0:
        raise ValueError(
            "maximum_count cannot be negative."
        )

    if (
        maximum_count == 0
        or len(items) <= maximum_count
    ):
        return list(items)

    indexes = np.linspace(
        0,
        len(items) - 1,
        num=maximum_count,
        dtype=int,
    )

    return [
        items[int(index)]
        for index in indexes
    ]


def image_path_for_annotation(
    annotation_path: Path,
) -> Path:
    suffix = ".lines.txt"

    if not annotation_path.name.endswith(
        suffix
    ):
        raise ValueError(
            "Expected a .lines.txt "
            "CULane annotation."
        )

    image_name = (
        annotation_path.name[
            :-len(suffix)
        ]
        + ".jpg"
    )

    return annotation_path.with_name(
        image_name
    )


def discover_valid_annotations(
    driver_directory: Path,
) -> list[Path]:
    return [
        annotation_path
        for annotation_path in discover_annotations(
            driver_directory
        )
        if image_path_for_annotation(
            annotation_path
        ).is_file()
    ]


def annotation_path_for_image(
    image_path: Path,
) -> Path:
    return image_path.with_suffix(
        ".lines.txt"
    )


def discover_split_annotations(
    dataset_root: Path,
    split_name: str,
) -> dict[str, list[Path]]:
    if split_name not in CULANE_SPLIT_FILES:
        raise ValueError(
            f"Unsupported CULane split: {split_name}"
        )

    split_path = (
        dataset_root
        / "list"
        / "test_split"
        / CULANE_SPLIT_FILES[split_name]
    )

    if not split_path.is_file():
        raise FileNotFoundError(
            "CULane split file not found: "
            f"{split_path}"
        )

    grouped: dict[
        str,
        list[Path],
    ] = {}

    listed_count = 0
    missing_count = 0

    for raw_line in split_path.read_text(
        encoding="utf-8"
    ).splitlines():
        stripped = raw_line.strip()

        if not stripped:
            continue

        listed_count += 1

        relative_image = Path(
            stripped.lstrip("/")
        )

        image_path = (
            dataset_root
            / relative_image
        )

        annotation_path = (
            annotation_path_for_image(
                image_path
            )
        )

        if (
            not image_path.is_file()
            or not annotation_path.is_file()
        ):
            missing_count += 1
            continue

        driver_name = (
            relative_image.parts[0]
        )

        grouped.setdefault(
            driver_name,
            [],
        ).append(
            annotation_path
        )

    if not grouped:
        raise RuntimeError(
            "No available image/annotation pairs "
            f"found for CULane split '{split_name}'."
        )

    print(
        f"CULane split '{split_name}': "
        f"{listed_count} listed, "
        f"{listed_count - missing_count} available, "
        f"{missing_count} missing"
    )

    return grouped


def boundary_to_lane_line(
    boundary: CulaneBoundary,
    *,
    roi_top_y: int,
    roi_bottom_y: int,
) -> LaneLine:
    return LaneLine(
        x1=round(
            boundary.x_at_y(
                roi_bottom_y
            )
        ),
        y1=roi_bottom_y,
        x2=round(
            boundary.x_at_y(
                roi_top_y
            )
        ),
        y2=roi_top_y,
    )


def lane_line_x_at_y(
    line: LaneLine,
    y: int,
) -> float:
    denominator = (
        line.y1 - line.y2
    )

    if denominator == 0:
        raise ValueError(
            "Lane line cannot be horizontal."
        )

    return (
        line.x2
        + (
            y - line.y2
        )
        * (
            line.x1 - line.x2
        )
        / denominator
    )


def normalize_detected_line(
    line: LaneLine | None,
    *,
    roi_top_y: int,
    roi_bottom_y: int,
) -> LaneLine | None:
    if line is None:
        return None

    return LaneLine(
        x1=round(
            lane_line_x_at_y(
                line,
                roi_bottom_y,
            )
        ),
        y1=roi_bottom_y,
        x2=round(
            lane_line_x_at_y(
                line,
                roi_top_y,
            )
        ),
        y2=roi_top_y,
    )


def _draw_lane_line(
    frame: np.ndarray,
    line: LaneLine | None,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    if line is None:
        return

    cv2.line(
        frame,
        (line.x1, line.y1),
        (line.x2, line.y2),
        color,
        thickness,
        cv2.LINE_AA,
    )


def build_debug_visualization(
    *,
    source: np.ndarray,
    enhanced_frame: np.ndarray,
    roi_edge_frame: np.ndarray,
    detector_left: LaneLine | None,
    detector_right: LaneLine | None,
    ground_truth_left: LaneLine | None,
    ground_truth_right: LaneLine | None,
    detector_parameters: LaneDetectionParameters,
    algorithm_name: str,
    ground_truth_status: str,
    detector_status: str,
) -> np.ndarray:
    height, width = source.shape[:2]

    source_panel = source.copy()
    enhanced_panel = enhanced_frame.copy()
    edge_panel = cv2.cvtColor(
        roi_edge_frame,
        cv2.COLOR_GRAY2BGR,
    )
    overlay_panel = enhanced_frame.copy()

    top_y = int(
        height
        * detector_parameters.roi_top_y_ratio
    )
    bottom_y = min(
        height - 1,
        int(
            height
            * detector_parameters.roi_bottom_y_ratio
        ),
    )

    roi_polygon = np.asarray(
        [
            (
                int(
                    width
                    * detector_parameters.roi_bottom_left_x_ratio
                ),
                bottom_y,
            ),
            (
                int(
                    width
                    * detector_parameters.roi_top_left_x_ratio
                ),
                top_y,
            ),
            (
                int(
                    width
                    * detector_parameters.roi_top_right_x_ratio
                ),
                top_y,
            ),
            (
                int(
                    width
                    * detector_parameters.roi_bottom_right_x_ratio
                ),
                bottom_y,
            ),
        ],
        dtype=np.int32,
    )

    cv2.polylines(
        overlay_panel,
        [roi_polygon],
        True,
        (255, 255, 0),
        2,
        cv2.LINE_AA,
    )

    anchor_x = int(
        round(
            width
            * detector_parameters.ego_anchor_x_ratio
        )
    )

    cv2.line(
        overlay_panel,
        (anchor_x, top_y),
        (anchor_x, bottom_y),
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    _draw_lane_line(
        overlay_panel,
        ground_truth_left,
        (255, 0, 255),
        5,
    )
    _draw_lane_line(
        overlay_panel,
        ground_truth_right,
        (255, 0, 255),
        5,
    )
    _draw_lane_line(
        overlay_panel,
        detector_left,
        (0, 255, 0),
        3,
    )
    _draw_lane_line(
        overlay_panel,
        detector_right,
        (0, 255, 0),
        3,
    )

    label_settings = {
        "fontFace": cv2.FONT_HERSHEY_SIMPLEX,
        "fontScale": 0.75,
        "color": (255, 255, 255),
        "thickness": 2,
        "lineType": cv2.LINE_AA,
    }

    for panel, title in (
        (source_panel, "SOURCE"),
        (
            enhanced_panel,
            f"ENHANCED: {algorithm_name}",
        ),
        (edge_panel, "ROI EDGES"),
        (
            overlay_panel,
            (
                "OVERLAY "
                "[GT=magenta DET=green "
                "ROI=cyan ANCHOR=yellow]"
            ),
        ),
    ):
        cv2.rectangle(
            panel,
            (0, 0),
            (width, 42),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            panel,
            title,
            (12, 29),
            **label_settings,
        )

    status_text = (
        f"GT={ground_truth_status} "
        f"DET={detector_status}"
    )

    cv2.rectangle(
        overlay_panel,
        (0, height - 42),
        (width, height),
        (0, 0, 0),
        -1,
    )
    cv2.putText(
        overlay_panel,
        status_text,
        (12, height - 13),
        **label_settings,
    )

    return np.vstack(
        (
            np.hstack(
                (
                    source_panel,
                    enhanced_panel,
                )
            ),
            np.hstack(
                (
                    edge_panel,
                    overlay_panel,
                )
            ),
        )
    )


def save_debug_visualization(
    *,
    debug_directory: Path,
    relative_image_path: Path,
    algorithm_name: str,
    detector_status: str,
    image: np.ndarray,
    sequence_number: int,
) -> Path:
    status_directory = (
        debug_directory
        / algorithm_name
        / detector_status
    )

    status_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    safe_image_name = (
        relative_image_path
        .as_posix()
        .replace("/", "__")
    )

    output_path = (
        status_directory
        / (
            f"{sequence_number:03d}_"
            f"{safe_image_name}"
        )
    )

    if not cv2.imwrite(
        str(output_path),
        image,
    ):
        raise RuntimeError(
            "Failed to write debug image: "
            f"{output_path}"
        )

    return output_path


def metric_for_csv(
    value: float | None,
) -> str:
    if value is None:
        return ""

    return f"{value:.6f}"


def percentile_95(
    values: list[float],
) -> float | None:
    if not values:
        return None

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
        statistics.mean(
            values
        )
    )


def diagnostics_for_csv(
    detection_result: object,
) -> dict[str, object]:
    diagnostics = getattr(
        detection_result,
        "diagnostics",
        None,
    )

    field_names = (
        "rejection_reason",
        "raw_segment_count",
        "geometric_segment_count",
        "geometric_left_count",
        "geometric_right_count",
        "geometric_anchor_count",
        "grouped_candidate_count",
        "grouped_left_count",
        "grouped_right_count",
        "grouped_anchor_count",
        "coverage_rejected_count",
        "coverage_rejected_left_count",
        "coverage_rejected_right_count",
        "coverage_rejected_anchor_count",
        "pre_support_left_count",
        "pre_support_right_count",
        "pre_support_anchor_count",
        "support_rejected_count",
        "support_rejected_left_count",
        "support_rejected_right_count",
        "support_rejected_anchor_count",
        "refinement_rejected_count",
        "geometry_rejected_count",
        "supported_candidate_count",
        "supported_left_count",
        "supported_right_count",
        "supported_anchor_count",
        "anchor_candidate_count",
        "left_candidate_count",
        "right_candidate_count",
        "selected_bottom_width_ratio",
        "selected_top_bottom_width_ratio",
        "selected_left_clearance_ratio",
        "selected_right_clearance_ratio",
        "selected_anchor_balance_ratio",
    )

    if diagnostics is None:
        return {
            field_name: ""
            for field_name in field_names
        }

    return {
        field_name: (
            getattr(
                diagnostics,
                field_name,
                "",
            )
            if getattr(
                diagnostics,
                field_name,
                None,
            )
            is not None
            else ""
        )
        for field_name in field_names
    }


def evaluate_dataset(
    *,
    dataset_root: Path,
    max_images_per_driver: int,
    disable_color_filter: bool = False,
    detector_version: str = "v1",
    culane_split: str | None = None,
    debug_output_directory: Path | None = None,
    max_debug_per_status: int = 5,
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
]:
    if max_debug_per_status < 0:
        raise ValueError(
            "max_debug_per_status cannot "
            "be negative."
        )

    if detector_version not in {
        "v1",
        "v2",
    }:
        raise ValueError(
            "detector_version must be "
            "'v1' or 'v2'."
        )

    selected_annotations: list[
        tuple[str, Path]
    ] = []

    if culane_split is not None:
        grouped_annotations = (
            discover_split_annotations(
                dataset_root,
                culane_split,
            )
        )

        for driver_name in sorted(
            grouped_annotations
        ):
            valid_annotations = (
                grouped_annotations[
                    driver_name
                ]
            )

            sampled = sample_evenly(
                valid_annotations,
                max_images_per_driver,
            )

            print(
                f"{driver_name}: "
                f"{len(sampled)}/"
                f"{len(valid_annotations)} "
                f"'{culane_split}' pairs"
            )

            selected_annotations.extend(
                (
                    driver_name,
                    annotation_path,
                )
                for annotation_path
                in sampled
            )
    else:
        driver_directories = (
            discover_driver_directories(
                dataset_root
            )
        )

        for driver_directory in (
            driver_directories
        ):
            annotations = (
                discover_annotations(
                    driver_directory
                )
            )

            valid_annotations = (
                discover_valid_annotations(
                    driver_directory
                )
            )

            sampled = sample_evenly(
                valid_annotations,
                max_images_per_driver,
            )

            print(
                f"{driver_directory.name}: "
                f"{len(sampled)}/"
                f"{len(valid_annotations)} valid pairs "
                f"({len(annotations)} annotations discovered)"
            )

            selected_annotations.extend(
                (
                    driver_directory.name,
                    annotation_path,
                )
                for annotation_path
                in sampled
            )

    if not selected_annotations:
        raise RuntimeError(
            "No CULane annotations found."
        )

    detector_parameters = (
        LaneDetectionParameters(
            use_color_filter=(
                not disable_color_filter
            )
        )
    )

    image_processor = ImageProcess()

    processing_parameters = (
        ProcessingParameters(
            gamma_value=0.6,
            clahe_clip_limit=4.0,
            clahe_grid_size=8,
        )
    )

    run_configuration = {
        "detector_version": (
            detector_version
        ),
        "dataset_split": (
            culane_split
            if culane_split is not None
            else "all"
        ),
        "use_color_filter": (
            detector_parameters.use_color_filter
        ),
        "ego_anchor_x_ratio": (
            f"{detector_parameters.ego_anchor_x_ratio:.6f}"
        ),
        "minimum_lane_width_ratio": (
            f"{detector_parameters.minimum_lane_width_ratio:.6f}"
        ),
        "maximum_lane_width_ratio": (
            f"{detector_parameters.maximum_lane_width_ratio:.6f}"
        ),
        "gamma_value": (
            f"{processing_parameters.gamma_value:.6f}"
        ),
        "clahe_clip_limit": (
            f"{processing_parameters.clahe_clip_limit:.6f}"
        ),
        "clahe_grid_size": (
            processing_parameters.clahe_grid_size
        ),
    }

    frame_rows: list[
        dict[str, object]
    ] = []

    ground_truth_statuses: Counter[
        str
    ] = Counter()

    debug_counts: Counter[
        tuple[str, str]
    ] = Counter()

    algorithm_statistics: dict[
        str,
        dict[str, object],
    ] = {}

    for algorithm_name, _ in ALGORITHMS:
        algorithm_statistics[
            algorithm_name
        ] = {
            "sampled_images": 0,
            "evaluable_images": 0,
            "pair_found_count": 0,
            "position_errors": [],
            "angle_errors": [],
            "enhancement_times": [],
            "lane_detection_times": [],
            "total_times": [],
        }

    total_images = len(
        selected_annotations
    )

    print()
    print(
        "=== CULane dataset evaluation ==="
    )
    print(
        f"Selected images: {total_images}"
    )
    print(
        f"Algorithms: {len(ALGORITHMS)}"
    )
    print()

    for image_index, (
        driver_name,
        annotation_path,
    ) in enumerate(
        selected_annotations,
        start=1,
    ):
        image_path = (
            image_path_for_annotation(
                annotation_path
            )
        )

        if not image_path.is_file():
            print(
                "Skipping missing image: "
                f"{image_path}"
            )
            continue

        source = cv2.imread(
            str(image_path)
        )

        if (
            source is None
            or source.size == 0
        ):
            print(
                "Skipping unreadable image: "
                f"{image_path}"
            )
            continue

        height, width = (
            source.shape[:2]
        )

        target_lane = (
            load_culane_target_lane(
                annotation_path,
                image_width=width,
                image_height=height,
                roi_top_y_ratio=(
                    detector_parameters
                    .roi_top_y_ratio
                ),
                roi_bottom_y_ratio=(
                    detector_parameters
                    .roi_bottom_y_ratio
                ),
                ego_anchor_x_ratio=(
                    detector_parameters
                    .ego_anchor_x_ratio
                ),
                anchor_clearance_ratio=(
                    detector_parameters
                    .anchor_clearance_ratio
                ),
                minimum_lane_width_ratio=(
                    detector_parameters
                    .minimum_lane_width_ratio
                ),
                maximum_lane_width_ratio=(
                    detector_parameters
                    .maximum_lane_width_ratio
                ),
            )
        )

        ground_truth_statuses[
            target_lane.status
        ] += 1

        ground_truth_left = None
        ground_truth_right = None

        if target_lane.success:
            ground_truth_left = (
                boundary_to_lane_line(
                    target_lane.left_boundary,
                    roi_top_y=(
                        target_lane.roi_top_y
                    ),
                    roi_bottom_y=(
                        target_lane.roi_bottom_y
                    ),
                )
            )

            ground_truth_right = (
                boundary_to_lane_line(
                    target_lane.right_boundary,
                    roi_top_y=(
                        target_lane.roi_top_y
                    ),
                    roi_bottom_y=(
                        target_lane.roi_bottom_y
                    ),
                )
            )

        relative_image_path = (
            image_path.relative_to(
                dataset_root
            )
        )

        print(
            f"[{image_index}/{total_images}] "
            f"{relative_image_path} "
            f"GT={target_lane.status}"
        )

        for (
            algorithm_name,
            algorithm,
        ) in ALGORITHMS:
            stats = (
                algorithm_statistics[
                    algorithm_name
                ]
            )

            stats[
                "sampled_images"
            ] += 1

            enhancement_start_ns = (
                perf_counter_ns()
            )

            enhanced_frame = (
                image_processor.process(
                    source,
                    algorithm,
                    processing_parameters,
                )
            )

            enhancement_end_ns = (
                perf_counter_ns()
            )

            if detector_version == "v2":
                lane_detector = (
                    LaneDetectorV2(
                        detector_parameters
                    )
                )
            else:
                lane_detector = (
                    LaneDetector(
                        detector_parameters
                    )
                )

            detection_start_ns = (
                perf_counter_ns()
            )

            detection_result = (
                lane_detector.detect(
                    enhanced_frame
                )
            )

            detection_end_ns = (
                perf_counter_ns()
            )

            enhancement_time_ms = (
                enhancement_end_ns
                - enhancement_start_ns
            ) / 1_000_000.0

            lane_detection_time_ms = (
                detection_end_ns
                - detection_start_ns
            ) / 1_000_000.0

            total_time_ms = (
                enhancement_time_ms
                + lane_detection_time_ms
            )

            stats[
                "enhancement_times"
            ].append(
                enhancement_time_ms
            )

            stats[
                "lane_detection_times"
            ].append(
                lane_detection_time_ms
            )

            stats[
                "total_times"
            ].append(
                total_time_ms
            )

            detected_boundary_count = (
                int(
                    detection_result
                    .left_lane
                    is not None
                )
                + int(
                    detection_result
                    .right_lane
                    is not None
                )
            )

            pair_found = False
            mean_position_error = None
            mean_angle_error = None

            if target_lane.success:
                stats[
                    "evaluable_images"
                ] += 1

                detected_left = (
                    normalize_detected_line(
                        detection_result
                        .left_lane,
                        roi_top_y=(
                            target_lane
                            .roi_top_y
                        ),
                        roi_bottom_y=(
                            target_lane
                            .roi_bottom_y
                        ),
                    )
                )

                detected_right = (
                    normalize_detected_line(
                        detection_result
                        .right_lane,
                        roi_top_y=(
                            target_lane
                            .roi_top_y
                        ),
                        roi_bottom_y=(
                            target_lane
                            .roi_bottom_y
                        ),
                    )
                )

                evaluation = (
                    LaneEvaluator.evaluate(
                        detected_left=(
                            detected_left
                        ),
                        detected_right=(
                            detected_right
                        ),
                        ground_truth_left=(
                            ground_truth_left
                        ),
                        ground_truth_right=(
                            ground_truth_right
                        ),
                    )
                )

                pair_found = (
                    evaluation.success
                )

                mean_position_error = (
                    evaluation
                    .mean_position_error_px
                )

                mean_angle_error = (
                    evaluation
                    .mean_angle_error_deg
                )

                if pair_found:
                    stats[
                        "pair_found_count"
                    ] += 1

                    if (
                        mean_position_error
                        is not None
                    ):
                        stats[
                            "position_errors"
                        ].append(
                            mean_position_error
                        )

                    if (
                        mean_angle_error
                        is not None
                    ):
                        stats[
                            "angle_errors"
                        ].append(
                            mean_angle_error
                        )

            if (
                debug_output_directory
                is not None
                and target_lane.success
            ):
                debug_key = (
                    algorithm_name,
                    detection_result.status,
                )

                debug_count = (
                    debug_counts[
                        debug_key
                    ]
                )

                if (
                    max_debug_per_status == 0
                    or debug_count
                    < max_debug_per_status
                ):
                    debug_image = (
                        build_debug_visualization(
                            source=source,
                            enhanced_frame=(
                                enhanced_frame
                            ),
                            roi_edge_frame=(
                                detection_result
                                .roi_edge_frame
                            ),
                            detector_left=(
                                detection_result
                                .left_lane
                            ),
                            detector_right=(
                                detection_result
                                .right_lane
                            ),
                            ground_truth_left=(
                                ground_truth_left
                            ),
                            ground_truth_right=(
                                ground_truth_right
                            ),
                            detector_parameters=(
                                detector_parameters
                            ),
                            algorithm_name=(
                                algorithm_name
                            ),
                            ground_truth_status=(
                                target_lane.status
                            ),
                            detector_status=(
                                detection_result.status
                            ),
                        )
                    )

                    save_debug_visualization(
                        debug_directory=(
                            debug_output_directory
                        ),
                        relative_image_path=(
                            relative_image_path
                        ),
                        algorithm_name=(
                            algorithm_name
                        ),
                        detector_status=(
                            detection_result.status
                        ),
                        image=debug_image,
                        sequence_number=(
                            debug_count + 1
                        ),
                    )

                    debug_counts[
                        debug_key
                    ] += 1

            diagnostic_values = (
                diagnostics_for_csv(
                    detection_result
                )
            )

            frame_rows.append(
                {
                    "driver": (
                        driver_name
                    ),
                    "image": str(
                        relative_image_path
                    ),
                    "resolution": (
                        f"{width}x{height}"
                    ),
                    "algorithm": (
                        algorithm_name
                    ),
                    **run_configuration,
                    "ground_truth_status": (
                        target_lane.status
                    ),
                    "evaluable": (
                        target_lane.success
                    ),
                    "detector_status": (
                        detection_result.status
                    ),
                    "detector_success": (
                        detection_result.success
                    ),
                    "detected_boundaries": (
                        detected_boundary_count
                    ),
                    **diagnostic_values,
                    "pair_found": (
                        pair_found
                    ),
                    "mean_position_error_px": (
                        metric_for_csv(
                            mean_position_error
                        )
                    ),
                    "mean_angle_error_deg": (
                        metric_for_csv(
                            mean_angle_error
                        )
                    ),
                    "enhancement_time_ms": (
                        f"{enhancement_time_ms:.6f}"
                    ),
                    "lane_detection_time_ms": (
                        f"{lane_detection_time_ms:.6f}"
                    ),
                    "total_pipeline_time_ms": (
                        f"{total_time_ms:.6f}"
                    ),
                }
            )

    summary_rows: list[
        dict[str, object]
    ] = []

    for (
        algorithm_name,
        _
    ) in ALGORITHMS:
        stats = (
            algorithm_statistics[
                algorithm_name
            ]
        )

        sampled_images = int(
            stats[
                "sampled_images"
            ]
        )

        evaluable_images = int(
            stats[
                "evaluable_images"
            ]
        )

        pair_found_count = int(
            stats[
                "pair_found_count"
            ]
        )

        ground_truth_coverage = (
            (
                evaluable_images
                / sampled_images
                * 100.0
            )
            if sampled_images
            else 0.0
        )

        pair_found_rate = (
            (
                pair_found_count
                / evaluable_images
                * 100.0
            )
            if evaluable_images
            else 0.0
        )

        summary_rows.append(
            {
                "algorithm": (
                    algorithm_name
                ),
                **run_configuration,
                "sampled_images": (
                    sampled_images
                ),
                "evaluable_images": (
                    evaluable_images
                ),
                "ground_truth_coverage_pct": (
                    f"{ground_truth_coverage:.6f}"
                ),
                "pair_found_count": (
                    pair_found_count
                ),
                "pair_found_rate_pct": (
                    f"{pair_found_rate:.6f}"
                ),
                "mean_position_error_px": (
                    metric_for_csv(
                        mean_or_none(
                            stats[
                                "position_errors"
                            ]
                        )
                    )
                ),
                "mean_angle_error_deg": (
                    metric_for_csv(
                        mean_or_none(
                            stats[
                                "angle_errors"
                            ]
                        )
                    )
                ),
                "enhancement_mean_ms": (
                    metric_for_csv(
                        mean_or_none(
                            stats[
                                "enhancement_times"
                            ]
                        )
                    )
                ),
                "lane_detection_mean_ms": (
                    metric_for_csv(
                        mean_or_none(
                            stats[
                                "lane_detection_times"
                            ]
                        )
                    )
                ),
                "total_pipeline_mean_ms": (
                    metric_for_csv(
                        mean_or_none(
                            stats[
                                "total_times"
                            ]
                        )
                    )
                ),
                "total_pipeline_median_ms": (
                    metric_for_csv(
                        (
                            float(
                                statistics.median(
                                    stats[
                                        "total_times"
                                    ]
                                )
                            )
                            if stats[
                                "total_times"
                            ]
                            else None
                        )
                    )
                ),
                "total_pipeline_p95_ms": (
                    metric_for_csv(
                        percentile_95(
                            stats[
                                "total_times"
                            ]
                        )
                    )
                ),
            }
        )

    print()
    print(
        "Ground-truth statuses:"
    )

    for status, count in sorted(
        ground_truth_statuses.items()
    ):
        print(
            f"  {status}: {count}"
        )

    return (
        frame_rows,
        summary_rows,
    )


def build_calibration_manifest_rows(
    frame_rows: list[
        dict[str, object]
    ],
) -> list[dict[str, object]]:
    manifest_rows: list[
        dict[str, object]
    ] = []

    seen_images: set[str] = set()

    for row in frame_rows:
        image = str(
            row.get(
                "image",
                "",
            )
        )

        if (
            not image
            or image in seen_images
        ):
            continue

        seen_images.add(
            image
        )

        manifest_rows.append(
            {
                "sample_index": (
                    len(manifest_rows) + 1
                ),
                "driver": row.get(
                    "driver",
                    "",
                ),
                "image": image,
                "dataset_split": row.get(
                    "dataset_split",
                    "",
                ),
            }
        )

    return manifest_rows


def write_results(
    *,
    output_directory: Path,
    frame_rows: list[
        dict[str, object]
    ],
    summary_rows: list[
        dict[str, object]
    ],
    write_calibration_manifest: bool = False,
    overwrite: bool = False,
) -> None:
    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame_path = (
        output_directory
        / "culane_frames.csv"
    )

    summary_path = (
        output_directory
        / "culane_summary.csv"
    )

    calibration_manifest_path = (
        output_directory
        / "calibration_manifest.csv"
    )

    output_paths = [
        frame_path,
        summary_path,
    ]

    if write_calibration_manifest:
        output_paths.append(
            calibration_manifest_path
        )

    existing_paths = [
        path
        for path in output_paths
        if path.exists()
    ]

    if existing_paths and not overwrite:
        joined_paths = ", ".join(
            str(path)
            for path in existing_paths
        )

        raise FileExistsError(
            "Refusing to overwrite existing CULane "
            f"results: {joined_paths}. "
            "Use --overwrite to replace them."
        )

    frame_fieldnames = [
        "driver",
        "image",
        "resolution",
        "algorithm",
        "detector_version",
        "dataset_split",
        "use_color_filter",
        "ego_anchor_x_ratio",
        "minimum_lane_width_ratio",
        "maximum_lane_width_ratio",
        "gamma_value",
        "clahe_clip_limit",
        "clahe_grid_size",
        "ground_truth_status",
        "evaluable",
        "detector_status",
        "detector_success",
        "detected_boundaries",
        "rejection_reason",
        "raw_segment_count",
        "geometric_segment_count",
        "geometric_left_count",
        "geometric_right_count",
        "geometric_anchor_count",
        "grouped_candidate_count",
        "grouped_left_count",
        "grouped_right_count",
        "grouped_anchor_count",
        "coverage_rejected_count",
        "coverage_rejected_left_count",
        "coverage_rejected_right_count",
        "coverage_rejected_anchor_count",
        "pre_support_left_count",
        "pre_support_right_count",
        "pre_support_anchor_count",
        "support_rejected_count",
        "support_rejected_left_count",
        "support_rejected_right_count",
        "support_rejected_anchor_count",
        "refinement_rejected_count",
        "geometry_rejected_count",
        "supported_candidate_count",
        "supported_left_count",
        "supported_right_count",
        "supported_anchor_count",
        "anchor_candidate_count",
        "left_candidate_count",
        "right_candidate_count",
        "selected_bottom_width_ratio",
        "selected_top_bottom_width_ratio",
        "selected_left_clearance_ratio",
        "selected_right_clearance_ratio",
        "selected_anchor_balance_ratio",
        "pair_found",
        "mean_position_error_px",
        "mean_angle_error_deg",
        "enhancement_time_ms",
        "lane_detection_time_ms",
        "total_pipeline_time_ms",
    ]

    summary_fieldnames = [
        "algorithm",
        "detector_version",
        "dataset_split",
        "use_color_filter",
        "ego_anchor_x_ratio",
        "minimum_lane_width_ratio",
        "maximum_lane_width_ratio",
        "gamma_value",
        "clahe_clip_limit",
        "clahe_grid_size",
        "sampled_images",
        "evaluable_images",
        "ground_truth_coverage_pct",
        "pair_found_count",
        "pair_found_rate_pct",
        "mean_position_error_px",
        "mean_angle_error_deg",
        "enhancement_mean_ms",
        "lane_detection_mean_ms",
        "total_pipeline_mean_ms",
        "total_pipeline_median_ms",
        "total_pipeline_p95_ms",
    ]

    with frame_path.open(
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
            frame_rows
        )

    with summary_path.open(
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

    if write_calibration_manifest:
        manifest_rows = (
            build_calibration_manifest_rows(
                frame_rows
            )
        )

        with calibration_manifest_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as manifest_file:
            writer = csv.DictWriter(
                manifest_file,
                fieldnames=[
                    "sample_index",
                    "driver",
                    "image",
                    "dataset_split",
                ],
            )

            writer.writeheader()
            writer.writerows(
                manifest_rows
            )

    print()
    print(
        f"Frame results: {frame_path}"
    )
    print(
        f"Summary results: {summary_path}"
    )

    if write_calibration_manifest:
        print(
            "Calibration manifest: "
            f"{calibration_manifest_path}"
        )


def main() -> None:
    arguments = parse_arguments()

    (
        frame_rows,
        summary_rows,
    ) = evaluate_dataset(
        dataset_root=(
            arguments.dataset_root
        ),
        max_images_per_driver=(
            arguments
            .max_images_per_driver
        ),
        disable_color_filter=(
            arguments.disable_color_filter
        ),
        detector_version=(
            arguments.detector_version
        ),
        culane_split=(
            arguments.culane_split
        ),
        debug_output_directory=(
            arguments.output_directory
            / "debug"
            if arguments.save_debug_images
            else None
        ),
        max_debug_per_status=(
            arguments.max_debug_per_status
        ),
    )

    write_results(
        output_directory=(
            arguments.output_directory
        ),
        frame_rows=frame_rows,
        summary_rows=summary_rows,
        write_calibration_manifest=(
            arguments
            .write_calibration_manifest
        ),
        overwrite=(
            arguments.overwrite
        ),
    )


if __name__ == "__main__":
    main()
