
import unittest

import cv2
import numpy as np
from fastapi.testclient import TestClient

from tools.image_enhancement_api.app import (
    MAX_UPLOAD_BYTES,
    app,
)
from tools.image_enhancement_api.enhancement_adapter import (
    enhance_frame,
)


class ImageEnhancementAPITests(unittest.TestCase):

    def setUp(self):
        self.client = TestClient(app)

        gray = np.tile(
            np.linspace(15, 90, 64, dtype=np.uint8),
            (32, 1),
        )

        self.image = cv2.cvtColor(
            gray, cv2.COLOR_GRAY2BGR
        )

        success, encoded = cv2.imencode(
            ".png", self.image
        )

        self.assertTrue(success)
        self.image_bytes = encoded.tobytes()

    def send_image(
        self,
        algorithm="GAMMA",
        image_bytes=None,
        content_type="image/png",
    ):
        if image_bytes is None:
            image_bytes = self.image_bytes

        return self.client.post(
            "/enhance",
            data={"algorithm": algorithm},
            files={
                "image": (
                    "input.png",
                    image_bytes,
                    content_type,
                )
            },
        )

    def test_health_endpoint(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"status": "ok"},
        )

    def test_all_algorithms(self):
        algorithms = {
            "ORIGINAL": "original",
            "GAMMA": "gamma",
            "HIST_EQ": "histogram",
            "CLAHE": "clahe",
        }

        for api_name, adapter_name in algorithms.items():
            with self.subTest(algorithm=api_name):
                response = self.send_image(api_name)

                self.assertEqual(
                    response.status_code, 200
                )

                self.assertEqual(
                    response.headers["content-type"],
                    "image/png",
                )

                result = cv2.imdecode(
                    np.frombuffer(
                        response.content,
                        dtype=np.uint8,
                    ),
                    cv2.IMREAD_COLOR,
                )

                self.assertIsNotNone(result)
                self.assertEqual(
                    result.shape,
                    self.image.shape,
                )

                expected = enhance_frame(
                    self.image,
                    adapter_name,
                )

                self.assertTrue(
                    np.array_equal(result, expected),
                    f"Output mismatch: {api_name}",
                )

    def test_invalid_algorithm(self):
        response = self.send_image("UNKNOWN")

        self.assertEqual(response.status_code, 400)

    def test_unsupported_file_type(self):
        response = self.send_image(
            content_type="text/plain",
        )

        self.assertEqual(response.status_code, 415)

    def test_corrupted_image(self):
        response = self.send_image(
            image_bytes=b"not a valid image",
        )

        self.assertEqual(response.status_code, 400)

    def test_empty_image(self):
        response = self.send_image(
            image_bytes=b"",
        )

        self.assertEqual(response.status_code, 400)

    def test_oversized_image(self):
        response = self.send_image(
            image_bytes=b"x" * (MAX_UPLOAD_BYTES + 1),
        )

        self.assertEqual(response.status_code, 413)


if __name__ == "__main__":
    unittest.main()
