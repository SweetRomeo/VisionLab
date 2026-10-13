import csv
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


LANE_DIRECTORY = (
    Path(__file__).resolve().parents[1]
)

if str(LANE_DIRECTORY) not in sys.path:
    sys.path.insert(
        0,
        str(LANE_DIRECTORY),
    )


from lane_dataset_evaluation import (  # noqa: E402
    build_calibration_manifest_rows,
    build_debug_visualization,
    diagnostics_for_csv,
    discover_split_annotations,
    discover_valid_annotations,
    sample_evenly,
    write_results,
)
from lane_detection import (  # noqa: E402
    LaneDetectionParameters,
    LaneLine,
)


class LaneDatasetEvaluationTests(
    unittest.TestCase
):

    def test_discover_valid_annotations_excludes_missing_images(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            driver_directory = (
                Path(directory)
                / "driver_test"
                / "clip.MP4"
            )

            driver_directory.mkdir(
                parents=True
            )

            valid_annotation = (
                driver_directory
                / "00000.lines.txt"
            )

            missing_image_annotation = (
                driver_directory
                / "00030.lines.txt"
            )

            valid_annotation.write_text(
                "",
                encoding="utf-8",
            )

            missing_image_annotation.write_text(
                "",
                encoding="utf-8",
            )

            (
                driver_directory
                / "00000.jpg"
            ).write_bytes(
                b"test"
            )

            result = (
                discover_valid_annotations(
                    Path(directory)
                    / "driver_test"
                )
            )

            self.assertEqual(
                result,
                [valid_annotation],
            )

    def test_discover_split_annotations_groups_available_pairs(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            dataset_root = Path(
                directory
            )

            split_directory = (
                dataset_root
                / "list"
                / "test_split"
            )

            split_directory.mkdir(
                parents=True
            )

            image_paths = [
                Path(
                    "driver_100_30frame"
                    "/clip_a.MP4/00000.jpg"
                ),
                Path(
                    "driver_193_90frame"
                    "/clip_b.MP4/00030.jpg"
                ),
            ]

            for relative_image in image_paths:
                image_path = (
                    dataset_root
                    / relative_image
                )

                image_path.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                image_path.write_bytes(
                    b"test"
                )

                image_path.with_suffix(
                    ".lines.txt"
                ).write_text(
                    "",
                    encoding="utf-8",
                )

            (
                split_directory
                / "test8_night.txt"
            ).write_text(
                "\n".join(
                    str(path).replace(
                        "\\",
                        "/",
                    )
                    for path in image_paths
                ),
                encoding="utf-8",
            )

            grouped = (
                discover_split_annotations(
                    dataset_root,
                    "night",
                )
            )

            self.assertEqual(
                sorted(grouped),
                [
                    "driver_100_30frame",
                    "driver_193_90frame",
                ],
            )

            self.assertEqual(
                sum(
                    len(paths)
                    for paths in grouped.values()
                ),
                2,
            )

    def test_debug_visualization_builds_two_by_two_panel(
        self,
    ) -> None:
        source = np.zeros(
            (100, 200, 3),
            dtype=np.uint8,
        )

        ground_truth_left = LaneLine(
            x1=50,
            y1=99,
            x2=80,
            y2=65,
        )

        ground_truth_right = LaneLine(
            x1=150,
            y1=99,
            x2=120,
            y2=65,
        )

        debug_image = (
            build_debug_visualization(
                source=source,
                enhanced_frame=(
                    source.copy()
                ),
                roi_edge_frame=np.zeros(
                    (100, 200),
                    dtype=np.uint8,
                ),
                detector_left=(
                    ground_truth_left
                ),
                detector_right=(
                    ground_truth_right
                ),
                ground_truth_left=(
                    ground_truth_left
                ),
                ground_truth_right=(
                    ground_truth_right
                ),
                detector_parameters=(
                    LaneDetectionParameters()
                ),
                algorithm_name="clahe",
                ground_truth_status=(
                    "detected"
                ),
                detector_status="detected",
            )
        )

        self.assertEqual(
            debug_image.shape,
            (200, 400, 3),
        )

    def test_diagnostics_for_csv_is_blank_for_v1_result(
        self,
    ) -> None:
        result = diagnostics_for_csv(
            SimpleNamespace()
        )

        self.assertEqual(
            result["rejection_reason"],
            "",
        )

        self.assertEqual(
            result["raw_segment_count"],
            "",
        )

    def test_diagnostics_for_csv_records_v2_values(
        self,
    ) -> None:
        diagnostics = SimpleNamespace(
            rejection_reason=(
                "missing_right_boundary"
            ),
            raw_segment_count=12,
            geometric_segment_count=8,
            geometric_left_count=5,
            geometric_right_count=3,
            geometric_anchor_count=0,
            grouped_candidate_count=4,
            grouped_left_count=3,
            grouped_right_count=1,
            grouped_anchor_count=0,
            coverage_rejected_count=1,
            coverage_rejected_left_count=0,
            coverage_rejected_right_count=1,
            coverage_rejected_anchor_count=0,
            pre_support_left_count=1,
            pre_support_right_count=2,
            pre_support_anchor_count=0,
            support_rejected_count=2,
            support_rejected_left_count=0,
            support_rejected_right_count=2,
            support_rejected_anchor_count=0,
            refinement_rejected_count=0,
            geometry_rejected_count=0,
            supported_candidate_count=1,
            supported_left_count=1,
            supported_right_count=0,
            supported_anchor_count=0,
            anchor_candidate_count=0,
            left_candidate_count=1,
            right_candidate_count=0,
            selected_bottom_width_ratio=0.60,
            selected_top_bottom_width_ratio=0.33,
            selected_left_clearance_ratio=0.25,
            selected_right_clearance_ratio=0.35,
            selected_anchor_balance_ratio=0.71,
        )

        result = diagnostics_for_csv(
            SimpleNamespace(
                diagnostics=diagnostics
            )
        )

        self.assertEqual(
            result["rejection_reason"],
            "missing_right_boundary",
        )

        self.assertEqual(
            result["raw_segment_count"],
            12,
        )

        self.assertEqual(
            result["geometric_right_count"],
            3,
        )

        self.assertEqual(
            result["grouped_right_count"],
            1,
        )

        self.assertEqual(
            result["left_candidate_count"],
            1,
        )

        self.assertEqual(
            result["right_candidate_count"],
            0,
        )

        self.assertEqual(
            result["support_rejected_right_count"],
            2,
        )

        self.assertEqual(
            result["supported_left_count"],
            1,
        )

        self.assertEqual(
            result["selected_bottom_width_ratio"],
            0.60,
        )

        self.assertEqual(
            result["selected_top_bottom_width_ratio"],
            0.33,
        )

        self.assertEqual(
            result["selected_anchor_balance_ratio"],
            0.71,
        )

    def test_sample_evenly_returns_requested_count(
        self,
    ) -> None:
        items = [
            Path(f"{index}.lines.txt")
            for index in range(10)
        ]

        result = sample_evenly(
            items,
            4,
        )

        self.assertEqual(
            len(result),
            4,
        )

        self.assertEqual(
            result[0],
            items[0],
        )

        self.assertEqual(
            result[-1],
            items[-1],
        )

    def test_build_calibration_manifest_rows_deduplicates_algorithms(
        self,
    ) -> None:
        rows = [
            {
                "driver": "driver_a",
                "image": "driver_a/clip/00000.jpg",
                "dataset_split": "night",
                "algorithm": "original",
            },
            {
                "driver": "driver_a",
                "image": "driver_a/clip/00000.jpg",
                "dataset_split": "night",
                "algorithm": "clahe",
            },
            {
                "driver": "driver_b",
                "image": "driver_b/clip/00030.jpg",
                "dataset_split": "night",
                "algorithm": "original",
            },
        ]

        manifest_rows = (
            build_calibration_manifest_rows(
                rows
            )
        )

        self.assertEqual(
            len(manifest_rows),
            2,
        )

        self.assertEqual(
            manifest_rows[0]["sample_index"],
            1,
        )

        self.assertEqual(
            manifest_rows[1]["sample_index"],
            2,
        )

        self.assertEqual(
            manifest_rows[0]["image"],
            "driver_a/clip/00000.jpg",
        )

    def test_write_results_can_write_calibration_manifest(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_directory = Path(
                directory
            )

            write_results(
                output_directory=(
                    output_directory
                ),
                frame_rows=[
                    {
                        "driver": "driver_a",
                        "image": "driver_a/clip/00000.jpg",
                        "dataset_split": "night",
                    },
                    {
                        "driver": "driver_a",
                        "image": "driver_a/clip/00000.jpg",
                        "dataset_split": "night",
                    },
                ],
                summary_rows=[],
                write_calibration_manifest=True,
            )

            manifest_path = (
                output_directory
                / "calibration_manifest.csv"
            )

            self.assertTrue(
                manifest_path.is_file()
            )

            with manifest_path.open(
                newline="",
                encoding="utf-8",
            ) as manifest_file:
                rows = list(
                    csv.DictReader(
                        manifest_file
                    )
                )

            self.assertEqual(
                len(rows),
                1,
            )

            self.assertEqual(
                rows[0]["dataset_split"],
                "night",
            )

            self.assertEqual(
                rows[0]["image"],
                "driver_a/clip/00000.jpg",
            )

    def test_write_results_uses_pair_found_names_and_records_configuration(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_directory = Path(
                directory
            )

            write_results(
                output_directory=(
                    output_directory
                ),
                frame_rows=[
                    {
                        "algorithm": "original",
                        "use_color_filter": False,
                        "pair_found": True,
                    }
                ],
                summary_rows=[
                    {
                        "algorithm": "original",
                        "use_color_filter": False,
                        "pair_found_count": 1,
                        "pair_found_rate_pct": (
                            "100.000000"
                        ),
                    }
                ],
            )

            with (
                output_directory
                / "culane_frames.csv"
            ).open(
                newline="",
                encoding="utf-8",
            ) as frame_file:
                frame_header = next(
                    csv.reader(
                        frame_file
                    )
                )

            with (
                output_directory
                / "culane_summary.csv"
            ).open(
                newline="",
                encoding="utf-8",
            ) as summary_file:
                summary_header = next(
                    csv.reader(
                        summary_file
                    )
                )

            self.assertIn(
                "pair_found",
                frame_header,
            )

            self.assertIn(
                "pair_found_rate_pct",
                summary_header,
            )

            self.assertIn(
                "detector_version",
                frame_header,
            )

            self.assertIn(
                "detector_version",
                summary_header,
            )

            self.assertIn(
                "rejection_reason",
                frame_header,
            )

            self.assertIn(
                "raw_segment_count",
                frame_header,
            )

            self.assertIn(
                "geometric_right_count",
                frame_header,
            )

            self.assertIn(
                "grouped_right_count",
                frame_header,
            )

            self.assertIn(
                "support_rejected_right_count",
                frame_header,
            )

            self.assertIn(
                "supported_left_count",
                frame_header,
            )

            self.assertIn(
                "use_color_filter",
                frame_header,
            )

            self.assertIn(
                "use_color_filter",
                summary_header,
            )

            self.assertNotIn(
                "evaluation_success",
                frame_header,
            )

            self.assertNotIn(
                "detection_success_rate_pct",
                summary_header,
            )

    def test_write_results_refuses_accidental_overwrite(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_directory = Path(
                directory
            )

            write_results(
                output_directory=(
                    output_directory
                ),
                frame_rows=[],
                summary_rows=[],
            )

            with self.assertRaises(
                FileExistsError
            ):
                write_results(
                    output_directory=(
                        output_directory
                    ),
                    frame_rows=[],
                    summary_rows=[],
                )

            write_results(
                output_directory=(
                    output_directory
                ),
                frame_rows=[],
                summary_rows=[],
                overwrite=True,
            )

if __name__ == "__main__":
    unittest.main()
