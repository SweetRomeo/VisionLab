import json
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen


PREVIEW_DIRECTORY = (
    Path(__file__).resolve().parents[1]
)

if str(PREVIEW_DIRECTORY) not in sys.path:
    sys.path.insert(
        0,
        str(PREVIEW_DIRECTORY),
    )


from preview_server import PreviewRequestHandler


class FakePreview:
    def __init__(
        self,
        *,
        snapshot: bytes | None = None,
    ) -> None:
        self._snapshot = snapshot

    def status(self) -> dict[str, object]:
        return {
            "status": "running",
            "camera_index": 0,
            "resolution": "1280x720",
            "target_fps": 30.0,
            "preview_fps": 29.8,
            "server_uptime_seconds": 12.3,
            "error": None,
        }

    def latest_snapshot(self) -> bytes | None:
        return self._snapshot

    def wait_for_frame(
        self,
        previous_frame_id: int,
        timeout: float = 5.0,
    ) -> tuple[int, bytes | None, bool]:
        del previous_frame_id
        del timeout

        return (
            1,
            b"test-jpeg",
            True,
        )


class PreviewHttpTests(unittest.TestCase):

    def setUp(self) -> None:
        self.preview = FakePreview()

        class TestRequestHandler(
            PreviewRequestHandler
        ):
            preview = self.preview

        self.server = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            TestRequestHandler,
        )

        self.server.daemon_threads = True

        self.server_thread = threading.Thread(
            target=self.server.serve_forever,
            daemon=True,
        )

        self.server_thread.start()

        host, port = self.server.server_address

        self.base_url = (
            f"http://{host}:{port}"
        )

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

        self.server_thread.join(
            timeout=5.0,
        )

        self.assertFalse(
            self.server_thread.is_alive()
        )

    def test_index_returns_html(
        self,
    ) -> None:
        with urlopen(
            f"{self.base_url}/",
            timeout=2.0,
        ) as response:
            body = response.read().decode(
                "utf-8"
            )

            self.assertEqual(
                response.status,
                200,
            )

            self.assertEqual(
                response.headers.get_content_type(),
                "text/html",
            )

            self.assertEqual(
                response.headers.get(
                    "Cache-Control"
                ),
                "no-store",
            )

            self.assertIn(
                "VisionLab Camera Preview",
                body,
            )

            self.assertIn(
                "/stream.mjpg",
                body,
            )

    def test_status_returns_json(
        self,
    ) -> None:
        with urlopen(
            f"{self.base_url}/status",
            timeout=2.0,
        ) as response:
            payload = json.loads(
                response.read().decode(
                    "utf-8"
                )
            )

            self.assertEqual(
                response.status,
                200,
            )

            self.assertEqual(
                response.headers.get_content_type(),
                "application/json",
            )

            self.assertEqual(
                response.headers.get(
                    "Cache-Control"
                ),
                "no-store",
            )

            self.assertEqual(
                payload["status"],
                "running",
            )

            self.assertEqual(
                payload["camera_index"],
                0,
            )

            self.assertEqual(
                payload["resolution"],
                "1280x720",
            )

            self.assertEqual(
                payload["target_fps"],
                30.0,
            )

            self.assertEqual(
                payload["preview_fps"],
                29.8,
            )

            self.assertEqual(
                payload[
                    "server_uptime_seconds"
                ],
                12.3,
            )

            self.assertIsNone(
                payload["error"]
            )

    def test_snapshot_returns_503_without_frame(
        self,
    ) -> None:
        with self.assertRaises(
            HTTPError
        ) as context:
            urlopen(
                (
                    f"{self.base_url}"
                    "/snapshot.jpg"
                ),
                timeout=2.0,
            )

        self.assertEqual(
            context.exception.code,
            503,
        )

    def test_snapshot_returns_jpeg(
        self,
    ) -> None:
        jpeg = (
            b"\xff\xd8"
            b"test-jpeg"
            b"\xff\xd9"
        )

        self.preview._snapshot = jpeg

        with urlopen(
            (
                f"{self.base_url}"
                "/snapshot.jpg"
            ),
            timeout=2.0,
        ) as response:
            body = response.read()

            self.assertEqual(
                response.status,
                200,
            )

            self.assertEqual(
                response.headers.get_content_type(),
                "image/jpeg",
            )

            self.assertEqual(
                response.headers.get(
                    "Cache-Control"
                ),
                "no-store",
            )

            self.assertEqual(
                body,
                jpeg,
            )

    def test_stream_returns_mjpeg_frame(
        self,
    ) -> None:
        with urlopen(
            (
                f"{self.base_url}"
                "/stream.mjpg"
            ),
            timeout=2.0,
        ) as response:
            body = response.read()

            self.assertEqual(
                response.status,
                200,
            )

            self.assertEqual(
                response.headers.get(
                    "Cache-Control"
                ),
                "no-store",
            )

            self.assertEqual(
                response.headers.get(
                    "Content-Type"
                ),
                (
                    "multipart/x-mixed-replace; "
                    "boundary=frame"
                ),
            )

            self.assertIn(
                b"--frame\r\n",
                body,
            )

            self.assertIn(
                b"Content-Type: image/jpeg",
                body,
            )

            self.assertIn(
                b"test-jpeg",
                body,
            )

    def test_unknown_path_returns_404(
        self,
    ) -> None:
        with self.assertRaises(
            HTTPError
        ) as context:
            urlopen(
                (
                    f"{self.base_url}"
                    "/does-not-exist"
                ),
                timeout=2.0,
            )

        self.assertEqual(
            context.exception.code,
            404,
        )


if __name__ == "__main__":
    unittest.main()