import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np


PREVIEW_DIRECTORY = (
    Path(__file__).resolve().parents[1]
)

if str(PREVIEW_DIRECTORY) not in sys.path:
    sys.path.insert(
        0,
        str(PREVIEW_DIRECTORY),
    )


from preview_server import CameraPreview


class CameraPreviewTests(unittest.TestCase):

    def create_preview(self) -> CameraPreview:
        return CameraPreview(
            camera_index=0,
            width=1280,
            height=720,
            fps=30.0,
            jpeg_quality=80,
        )

    def test_initial_status_is_stopped(
        self,
    ) -> None:
        preview = self.create_preview()

        status = preview.status()

        self.assertEqual(
            status["status"],
            "stopped",
        )

        self.assertEqual(
            status["camera_index"],
            0,
        )

        self.assertEqual(
            status["resolution"],
            "1280x720",
        )

        self.assertEqual(
            status["target_fps"],
            30.0,
        )

        self.assertEqual(
            status["preview_fps"],
            0.0,
        )

        self.assertEqual(
            status["server_uptime_seconds"],
            0.0,
        )

        self.assertIsNone(
            status["error"]
        )

    def test_snapshot_is_none_before_first_frame(
        self,
    ) -> None:
        preview = self.create_preview()

        self.assertIsNone(
            preview.latest_snapshot()
        )

    def test_capture_loop_publishes_encoded_frame(
        self,
    ) -> None:
        preview = self.create_preview()

        frame = np.zeros(
            (720, 1280, 3),
            dtype=np.uint8,
        )

        encoded = np.array(
            [1, 2, 3, 4],
            dtype=np.uint8,
        )

        source = (
            frame
            for _ in range(1)
        )

        with patch(
            "preview_server.iter_picamera2_frames",
            return_value=source,
        ) as frame_source:
            with patch(
                "preview_server.cv2.cvtColor",
                return_value=frame,
            ) as color_convert:
                with patch(
                    "preview_server.cv2.imencode",
                    return_value=(
                        True,
                        encoded,
                    ),
                ) as encode:
                    preview._capture_loop()

        frame_source.assert_called_once_with(
            0,
            width=1280,
            height=720,
            fps=30.0,
        )

        color_convert.assert_called_once()

        encode.assert_called_once()

        self.assertEqual(
            preview.latest_snapshot(),
            encoded.tobytes(),
        )

        self.assertEqual(
            preview._frame_id,
            1,
        )

        self.assertEqual(
            preview.status()["status"],
            "stopped",
        )

    def test_capture_loop_reports_jpeg_failure(
        self,
    ) -> None:
        preview = self.create_preview()

        frame = np.zeros(
            (720, 1280, 3),
            dtype=np.uint8,
        )

        source = (
            frame
            for _ in range(1)
        )

        with patch(
            "preview_server.iter_picamera2_frames",
            return_value=source,
        ):
            with patch(
                "preview_server.cv2.cvtColor",
                return_value=frame,
            ):
                with patch(
                    "preview_server.cv2.imencode",
                    return_value=(
                        False,
                        None,
                    ),
                ):
                    preview._capture_loop()

        status = preview.status()

        self.assertEqual(
            status["status"],
            "error",
        )

        self.assertEqual(
            status["error"],
            "JPEG encoding failed.",
        )

        self.assertIsNone(
            preview.latest_snapshot()
        )

    def test_wait_for_frame_returns_latest_frame(
        self,
    ) -> None:
        preview = self.create_preview()

        with preview._condition:
            preview._status = "running"
            preview._latest_jpeg = (
                b"test-jpeg"
            )
            preview._frame_id = 1

        (
            frame_id,
            jpeg,
            stream_finished,
        ) = preview.wait_for_frame(
            previous_frame_id=0,
            timeout=0.01,
        )

        self.assertEqual(
            frame_id,
            1,
        )

        self.assertEqual(
            jpeg,
            b"test-jpeg",
        )

        self.assertFalse(
            stream_finished
        )

    def test_wait_for_frame_reports_error_as_finished(
        self,
    ) -> None:
        preview = self.create_preview()

        with preview._condition:
            preview._status = "error"
            preview._error = "capture failed"

        (
            frame_id,
            jpeg,
            stream_finished,
        ) = preview.wait_for_frame(
            previous_frame_id=0,
            timeout=0.01,
        )

        self.assertEqual(
            frame_id,
            0,
        )

        self.assertIsNone(jpeg)
        self.assertTrue(stream_finished)

    def test_wait_for_frame_reports_stop_as_finished(
        self,
    ) -> None:
        preview = self.create_preview()

        preview._stop_event.set()

        (
            frame_id,
            jpeg,
            stream_finished,
        ) = preview.wait_for_frame(
            previous_frame_id=0,
            timeout=0.01,
        )

        self.assertEqual(
            frame_id,
            0,
        )

        self.assertIsNone(jpeg)
        self.assertTrue(stream_finished)

    def test_start_marks_preview_as_starting(
        self,
    ) -> None:
        preview = self.create_preview()

        fake_thread = MagicMock()
        fake_thread.is_alive.return_value = False

        with patch(
            "preview_server.threading.Thread",
            return_value=fake_thread,
        ):
            preview.start()

        self.assertEqual(
            preview.status()["status"],
            "starting",
        )

        fake_thread.start.assert_called_once_with()

    def test_status_rounds_preview_fps(
        self,
    ) -> None:
        preview = self.create_preview()

        with preview._condition:
            preview._preview_fps = (
                29.87654
            )

        self.assertEqual(
            preview.status()[
                "preview_fps"
            ],
            29.88,
        )

    def test_status_reports_server_uptime(
        self,
    ) -> None:
        preview = self.create_preview()

        preview._started_at = 100.0

        with patch(
            "preview_server.perf_counter",
            return_value=112.34,
        ):
            status = preview.status()

        self.assertEqual(
            status["server_uptime_seconds"],
            12.3,
        )

    def test_start_is_idempotent_when_running(
        self,
    ) -> None:
        preview = self.create_preview()

        running_thread = MagicMock()

        running_thread.is_alive.return_value = (
            True
        )

        preview._thread = (
            running_thread
        )

        with patch(
            "preview_server.threading.Thread"
        ) as thread_factory:
            preview.start()

        thread_factory.assert_not_called()

    def test_stop_joins_capture_thread(
        self,
    ) -> None:
        preview = self.create_preview()

        thread = MagicMock()

        preview._thread = thread

        preview.stop()

        self.assertTrue(
            preview._stop_event.is_set()
        )

        thread.join.assert_called_once_with(
            timeout=5.0,
        )


if __name__ == "__main__":
    unittest.main()