# VisionLab Camera Web Preview

A lightweight browser-based camera preview utility for Raspberry Pi 5 and the IMX296 Global Shutter Camera.

This tool is intended for development, camera setup, framing, focus adjustment, and visual validation.

It is not part of the official VisionLab benchmark timing path.

## Features

- Raspberry Pi / Picamera2 camera capture
- MJPEG browser preview
- local-network access
- preview FPS reporting
- server uptime reporting
- camera status reporting
- snapshot endpoint
- clean camera shutdown

## Requirements

The Raspberry Pi environment must provide:

- Python 3
- Picamera2
- OpenCV
- NumPy

The VisionLab repository must also contain the existing Picamera2 backend under:

```text
benchmarks/realtime/picamera2_camera.py
```

## Running

From the VisionLab repository root:

```bash
python3 tools/camera_web_preview/preview_server.py \
  --host 0.0.0.0 \
  --port 8080 \
  --width 1280 \
  --height 720 \
  --fps 30
```

Then determine the Raspberry Pi IP address:

```bash
hostname -I
```

Open the preview from another device on the same local network:

```text
http://<raspberry-pi-ip>:8080
```

Example:

```text
http://192.168.1.113:8080
```

## Endpoints

### Web interface

```text
/
```

### MJPEG stream

```text
/stream.mjpg
```

### Current snapshot

```text
/snapshot.jpg
```

### Camera status

```text
/status
```

The status endpoint reports:

- camera state
- camera index
- configured resolution
- target FPS
- measured preview FPS
- server uptime
- capture error, if present

## Experimental Constraint

This utility must be disabled during official VisionLab performance measurements.

The web preview introduces additional work including:

- JPEG encoding
- HTTP serving
- network I/O
- frame copying
- additional CPU usage

These operations can affect latency and throughput measurements.

Official VisionLab benchmark results must therefore be collected without the preview server running.

## Stopping

Press:

```text
Ctrl+C
```

The preview server stops and the underlying camera source is closed cleanly.

## Tests

From the repository root:

```bash
python -m unittest discover \
  -s tools/camera_web_preview/tests \
  -p "test_*.py" \
  -v
```

On Windows PowerShell:

```powershell
python -m unittest discover -s tools/camera_web_preview/tests -p "test_*.py" -v
```
