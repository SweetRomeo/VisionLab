import csv
import sys
import tempfile
import unittest
from pathlib import Path


LANE_DIRECTORY = (
    Path(__file__).resolve().parents[1]
)

if str(LANE_DIRECTORY) not in sys.path:
    sys.path.insert(
        0,
        str(LANE_DIRECTORY),
    )


from lane_dataset_evaluation import (  # noqa: E402
    discover_valid_annotations,
    sample_evenly,
    write_results,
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
