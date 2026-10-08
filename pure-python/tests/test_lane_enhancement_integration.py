import sys
import unittest
from pathlib import Path

import cv2
import numpy as np


PURE_PYTHON_DIRECTORY = (
    Path(__file__).resolve().parents[1]
)

if str(PURE_PYTHON_DIRECTORY) not in sys.path:
    sys.path.insert(
        0,
        str(PURE_PYTHON_DIRECTORY),
    )


from image_process import (
    ImageProcess,
    ProcessingAlgorithm,
    ProcessingParameters,
)
from lane_detection import (
    LaneDetector,
    LaneDetectionResult,
)


class LaneEnhancementIntegrationTests(
    unittest.TestCase
):

    @staticmethod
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

        return np.clip(
            frame.astype(np.float32) * 0.18,
            0,
            255,
        ).astype(np.uint8)

    def setUp(self) -> None:
        self.image_processor = ImageProcess()

        self.lane_detector = LaneDetector()

        self.processing_parameters = (
            ProcessingParameters(
                gamma_value=0.6,
                clahe_clip_limit=4.0,
                clahe_grid_size=8,
            )
        )

        self.algorithms = [
            ProcessingAlgorithm.ORIGINAL,
            ProcessingAlgorithm.GAMMA,
            ProcessingAlgorithm.HISTOGRAM,
            ProcessingAlgorithm.CLAHE,
        ]

    def test_all_enhancement_methods_can_be_evaluated(
        self,
    ) -> None:
        source = self.create_low_light_road()

        for algorithm in self.algorithms:
            with self.subTest(
                algorithm=algorithm.name
            ):
                enhanced = (
                    self.image_processor.process(
                        source,
                        algorithm,
                        self.processing_parameters,
                    )
                )

                self.assertEqual(
                    enhanced.shape,
                    source.shape,
                )

                self.assertEqual(
                    enhanced.dtype,
                    np.uint8,
                )

                result = (
                    self.lane_detector.detect(
                        enhanced
                    )
                )

                self.assertIsInstance(
                    result,
                    LaneDetectionResult,
                )

                self.assertEqual(
                    result.output_frame.shape,
                    source.shape,
                )

                self.assertEqual(
                    result.output_frame.dtype,
                    np.uint8,
                )

                self.assertEqual(
                    result.edge_frame.shape,
                    source.shape[:2],
                )

                self.assertEqual(
                    result.roi_edge_frame.shape,
                    source.shape[:2],
                )

                self.assertIsInstance(
                    result.success,
                    bool,
                )

    def test_enhancement_pipeline_does_not_modify_source(
        self,
    ) -> None:
        source = self.create_low_light_road()

        original_source = source.copy()

        for algorithm in self.algorithms:
            with self.subTest(
                algorithm=algorithm.name
            ):
                self.image_processor.process(
                    source,
                    algorithm,
                    self.processing_parameters,
                )

                np.testing.assert_array_equal(
                    source,
                    original_source,
                )


if __name__ == "__main__":
    unittest.main()