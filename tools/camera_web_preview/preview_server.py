from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import (
    BaseHTTPRequestHandler,
    ThreadingHTTPServer,
)
from pathlib import Path
from time import perf_counter

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT),
    )


from benchmarks.realtime.picamera2_camera import (  # noqa: E402
    iter_picamera2_frames,
)


class CameraPreview:
    def __init__(
        self,
        *,
        camera_index: int,
        width: int,
        height: int,
        fps: float,
        jpeg_quality: int,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.target_fps = fps
        self.jpeg_quality = jpeg_quality

        self._condition = threading.Condition()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._latest_jpeg: bytes | None = None
        self._frame_id = 0

        self._preview_fps = 0.0
        self._status = "stopped"
        self._error: str | None = None
        self._started_at: float | None = None

    def start(self) -> None:
        if (
            self._thread is not None
            and self._thread.is_alive()
        ):
            return

        self._stop_event.clear()
        self._started_at = perf_counter()

        with self._condition:
            self._status = "starting"
            self._error = None

        self._thread = threading.Thread(
            target=self._capture_loop,
            name="camera-preview-capture",
            daemon=True,
        )

        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

        with self._condition:
            self._condition.notify_all()

        if self._thread is not None:
            self._thread.join(
                timeout=5.0,
            )

    def wait_for_frame(
        self,
        previous_frame_id: int,
        timeout: float = 5.0,
    ) -> tuple[
        int,
        bytes | None,
        bool,
    ]:
        with self._condition:
            self._condition.wait_for(
                lambda: (
                    self._frame_id
                    != previous_frame_id
                    or self._stop_event.is_set()
                    or self._status
                    in {"stopped", "error"}
                ),
                timeout=timeout,
            )

            stream_finished = (
                self._stop_event.is_set()
                or self._status
                in {"stopped", "error"}
            )

            return (
                self._frame_id,
                self._latest_jpeg,
                stream_finished,
            )

    def latest_snapshot(self) -> bytes | None:
        with self._condition:
            return self._latest_jpeg

    def status(self) -> dict[str, object]:
        with self._condition:
            uptime_seconds = 0.0

            if self._started_at is not None:
                uptime_seconds = max(
                    0.0,
                    perf_counter() - self._started_at,
                )

            return {
                "status": self._status,
                "camera_index": self.camera_index,
                "resolution": (
                    f"{self.width}x{self.height}"
                ),
                "target_fps": self.target_fps,
                "preview_fps": round(
                    self._preview_fps,
                    2,
                ),
                "server_uptime_seconds": round(
                    uptime_seconds,
                    1,
                ),
                "error": self._error,
            }

    def _capture_loop(self) -> None:
        source = iter_picamera2_frames(
            self.camera_index,
            width=self.width,
            height=self.height,
            fps=self.target_fps,
        )

        window_start = perf_counter()
        window_frames = 0

        try:
            for frame in source:
                if self._stop_event.is_set():
                    break

                # Picamera2 RGB888 frames are already in the channel order
                # expected by OpenCV JPEG encoding. Do not swap channels here.
                success, encoded = cv2.imencode(
                    ".jpg",
                    frame,
                    [
                        cv2.IMWRITE_JPEG_QUALITY,
                        self.jpeg_quality,
                    ],
                )

                if not success:
                    raise RuntimeError(
                        "JPEG encoding failed."
                    )

                now = perf_counter()
                window_frames += 1

                elapsed = (
                    now - window_start
                )

                with self._condition:
                    if elapsed >= 1.0:
                        self._preview_fps = (
                            window_frames
                            / elapsed
                        )

                        window_frames = 0
                        window_start = now

                    self._latest_jpeg = (
                        encoded.tobytes()
                    )

                    self._frame_id += 1
                    self._status = "running"

                    self._condition.notify_all()

        except Exception as error:
            with self._condition:
                self._status = "error"
                self._error = str(error)
                self._condition.notify_all()

        finally:
            source.close()

            with self._condition:
                if self._status != "error":
                    self._status = "stopped"

                self._condition.notify_all()


class PreviewRequestHandler(
    BaseHTTPRequestHandler
):
    preview: CameraPreview

    def do_GET(self) -> None:
        if self.path == "/":
            self._serve_index()
            return

        if self.path == "/stream.mjpg":
            self._serve_stream()
            return

        if self.path == "/snapshot.jpg":
            self._serve_snapshot()
            return

        if self.path == "/status":
            self._serve_status()
            return

        self.send_error(
            404,
            "Not found",
        )

    def log_message(
        self,
        format: str,
        *args: object,
    ) -> None:
        return

    def _serve_index(self) -> None:
        html = """
<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta
        name="viewport"
        content="width=device-width, initial-scale=1"
    >
    <title>VisionLab Camera Preview</title>

    <style>
        body {
            font-family: sans-serif;
            background: #111;
            color: #eee;
            margin: 0;
            padding: 20px;
            text-align: center;
        }

        img {
            width: 100%;
            max-width: 1280px;
            height: auto;
            border-radius: 8px;
        }

        .status {
            margin: 16px 0;
        }

        a {
            color: #8ecbff;
        }
    </style>
</head>

<body>
    <h1>VisionLab Camera Preview</h1>

    <div class="status" id="status">
        Connecting...
    </div>

    <img
        src="/stream.mjpg"
        alt="Live camera preview"
    >

    <p>
        <a
            href="/snapshot.jpg"
            target="_blank"
        >
            Open current snapshot
        </a>
    </p>

    <script>
        async function updateStatus() {
            try {
                const response = await fetch(
                    "/status",
                    { cache: "no-store" }
                );

                const data = await response.json();

                document.getElementById(
                    "status"
                ).textContent =
                    "Camera: " +
                    data.status +
                    " | Preview FPS: " +
                    data.preview_fps +
                    " | Resolution: " +
                    data.resolution +
                    " | Uptime: " +
                    Math.floor(
                        data.server_uptime_seconds
                    ) +
                    " s";
            } catch (_) {
                document.getElementById(
                    "status"
                ).textContent =
                    "Status unavailable";
            }
        }

        updateStatus();

        setInterval(
            updateStatus,
            1000
        );
    </script>
</body>
</html>
"""

        body = html.encode(
            "utf-8"
        )

        self.send_response(200)
        self.send_header(
            "Content-Type",
            "text/html; charset=utf-8",
        )
        self.send_header(
            "Content-Length",
            str(len(body)),
        )
        self.send_header(
            "Cache-Control",
            "no-store",
        )
        self.end_headers()

        self.wfile.write(body)

    def _serve_status(self) -> None:
        body = json.dumps(
            self.preview.status()
        ).encode("utf-8")

        self.send_response(200)
        self.send_header(
            "Content-Type",
            "application/json",
        )
        self.send_header(
            "Content-Length",
            str(len(body)),
        )
        self.send_header(
            "Cache-Control",
            "no-store",
        )
        self.end_headers()

        self.wfile.write(body)

    def _serve_snapshot(self) -> None:
        jpeg = (
            self.preview.latest_snapshot()
        )

        if jpeg is None:
            self.send_error(
                503,
                "Camera frame not available yet.",
            )
            return

        self.send_response(200)
        self.send_header(
            "Content-Type",
            "image/jpeg",
        )
        self.send_header(
            "Content-Length",
            str(len(jpeg)),
        )
        self.send_header(
            "Cache-Control",
            "no-store",
        )
        self.end_headers()

        self.wfile.write(jpeg)

    def _serve_stream(self) -> None:
        self.send_response(200)
        self.send_header(
            "Content-Type",
            "multipart/x-mixed-replace; "
            "boundary=frame",
        )
        self.send_header(
            "Cache-Control",
            "no-store",
        )
        self.end_headers()

        previous_frame_id = -1

        try:
            while True:
                (
                    frame_id,
                    jpeg,
                    stream_finished,
                ) = self.preview.wait_for_frame(
                    previous_frame_id
                )

                if (
                    jpeg is None
                    or frame_id
                    == previous_frame_id
                ):
                    if stream_finished:
                        return

                    continue

                previous_frame_id = frame_id

                self.wfile.write(
                    b"--frame\r\n"
                )

                self.wfile.write(
                    b"Content-Type: "
                    b"image/jpeg\r\n"
                )

                self.wfile.write(
                    (
                        "Content-Length: "
                        f"{len(jpeg)}\r\n\r\n"
                    ).encode("ascii")
                )

                self.wfile.write(jpeg)

                self.wfile.write(
                    b"\r\n"
                )

                if stream_finished:
                    return

        except (
            BrokenPipeError,
            ConnectionResetError,
        ):
            return


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Serve a lightweight Raspberry Pi "
            "camera preview over HTTP."
        )
    )

    parser.add_argument(
        "--host",
        default="0.0.0.0",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8080,
    )

    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--width",
        type=int,
        default=1280,
    )

    parser.add_argument(
        "--height",
        type=int,
        default=720,
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
    )

    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=80,
    )

    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()

    preview = CameraPreview(
        camera_index=arguments.camera_index,
        width=arguments.width,
        height=arguments.height,
        fps=arguments.fps,
        jpeg_quality=arguments.jpeg_quality,
    )

    PreviewRequestHandler.preview = (
        preview
    )

    server = ThreadingHTTPServer(
        (
            arguments.host,
            arguments.port,
        ),
        PreviewRequestHandler,
    )

    preview.start()

    print(
        "VisionLab camera preview started."
    )

    print(
        f"Port: {arguments.port}"
    )

    print(
        "Open from another device:"
    )

    print(
        f"http://<raspberry-pi-ip>:"
        f"{arguments.port}"
    )

    print(
        "Press Ctrl+C to stop."
    )

    try:
        server.serve_forever()

    except KeyboardInterrupt:
        print()
        print("Stopping preview...")

    finally:
        server.shutdown()
        server.server_close()
        preview.stop()


if __name__ == "__main__":
    main()
