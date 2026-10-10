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


from dataset_adapters.culane import (  # noqa: E402
    load_culane_target_lane,
    parse_culane_annotation,
)


ANNOTATION = """\
-21.4433 370 20.431 360 62.2658 350 105.074 340 146.876 330 188.711 320 230.546 310 273.353 300
85.5648 590 95.056 580 103.834 570 113.288 560 122.066 550 131.52 540 140.298 530 149.752 520 158.53 510 167.984 500 177.437 490 186.216 480 195.669 470 204.448 460 213.901 450 223.155 440 231.933 430 241.387 420 250.165 410 259.619 400 268.397 390 277.85 380 287.304 370 296.082 360 305.536 350 314.314 340 323.768 330 332.546 320 342 310 350.778 300
1678.62 550 1631.2 540 1584.25 530 1537.3 520 1490.35 510 1443.4 500 1396.45 490 1349.5 480 1302.55 470 1255.6 460 1208.65 450 1161.7 440 1114.75 430 1066.82 420 1020.75 410 972.819 400 925.869 390 878.919 380 831.969 370 785.018 360 738.068 350 691.118 340 644.168 330 597.218 320 550.268 310 503.318 300
"""


class CulaneAdapterTests(
    unittest.TestCase
):

    def _write_annotation(
        self,
        content: str,
    ) -> Path:
        temporary_file = tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".lines.txt",
            delete=False,
            encoding="utf-8",
        )

        temporary_file.write(
            content
        )

        temporary_file.close()

        self.addCleanup(
            lambda: Path(
                temporary_file.name
            ).unlink(
                missing_ok=True
            )
        )

        return Path(
            temporary_file.name
        )

    def test_parse_annotation_reads_polylines(
        self,
    ) -> None:
        path = self._write_annotation(
            ANNOTATION
        )

        polylines = (
            parse_culane_annotation(
                path
            )
        )

        self.assertEqual(
            len(polylines),
            3,
        )

        self.assertEqual(
            polylines[0][0],
            (-21.4433, 370.0),
        )

        self.assertEqual(
            polylines[1][0],
            (85.5648, 590.0),
        )

    def test_out_of_image_x_coordinates_are_preserved(
        self,
    ) -> None:
        path = self._write_annotation(
            ANNOTATION
        )

        polylines = (
            parse_culane_annotation(
                path
            )
        )

        self.assertLess(
            polylines[0][0][0],
            0.0,
        )

        self.assertGreater(
            polylines[2][0][0],
            1640.0,
        )

    def test_wide_target_lane_is_rejected(
    self,
) -> None:
        path = self._write_annotation(
            ANNOTATION
        )

        result = (
            load_culane_target_lane(
                path,
                image_width=1640,
                image_height=590,
            )
        )

        self.assertFalse(
            result.success
        )

        self.assertEqual(
            result.status,
            "lane_width_out_of_range",
        )

    def test_empty_annotation_has_no_boundaries(
        self,
    ) -> None:
        path = self._write_annotation(
            ""
        )

        result = (
            load_culane_target_lane(
                path,
                image_width=1640,
                image_height=590,
            )
        )

        self.assertFalse(
            result.success
        )

        self.assertEqual(
            result.status,
            "no_supported_boundaries",
        )

    def test_odd_coordinate_count_is_rejected(
        self,
    ) -> None:
        path = self._write_annotation(
            "100 500 200"
        )

        with self.assertRaises(
            ValueError
        ):
            parse_culane_annotation(
                path
            )

    def test_valid_target_lane_is_detected(
    self,
) -> None:
        annotation = """\
    500 589 550 520 600 450 650 383
    1140 589 1090 520 1040 450 990 383
    """

        path = self._write_annotation(
            annotation
        )

        result = (
            load_culane_target_lane(
                path,
                image_width=1640,
                image_height=590,
            )
        )

        self.assertTrue(
            result.success
        )

        self.assertEqual(
            result.status,
            "detected",
        )


if __name__ == "__main__":
    unittest.main()