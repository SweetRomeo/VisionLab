# Raspberry Pi 5 AI HAT+ Hardware Validation

## 1. Objective

Validate the Raspberry Pi AI HAT+ 26 TOPS (Hailo-8) accelerator on Raspberry Pi 5 and confirm that the Sony IMX296 Global Shutter Camera remains functional with the accelerator installed.

Related: Issue #84, PR #85.

## 2. Hardware and Software Environment

| Component | Value |
|---|---|
| Host | Raspberry Pi 5 Model B Rev 1.1 |
| AI accelerator | Raspberry Pi AI HAT+ 26 TOPS (Hailo-8) |
| Camera | Sony IMX296 Global Shutter Camera |
| Operating system | Debian GNU/Linux 13 (Trixie) |
| Kernel | 6.18.50+rpt-rpi-2712 |
| Architecture | aarch64 |
| Python | 3.13.5 |
| HailoRT | 4.23.0 |
| Hailo PCIe driver | 4.23.0 |
| Hailo TAPPAS Core | 5.1.0 |
| hailo-all | 5.1.1 |
| hailo-models | 1.0.0-2 |
| rpicam-apps | 1.15.0-1 |
| libcamera | 0.8.0+rpt20261104-1 |

## 3. Accelerator Detection

The following command was used:

`python3 benchmarks/experiments/ai_hat_preflight.py --check-accelerator`

Results:

- Status: detected
- Board name: Hailo-8
- Architecture: HAILO8
- Firmware version: 4.23.0
- HailoRT CLI: /usr/bin/hailortcli
- PCIe device: 0001:01:00.0

The device was successfully detected through the HailoRT firmware identification interface.

## 4. Sample AI Inference

A precompiled YOLOv8 object detection model was tested using the IMX296 camera and Hailo inference post-processing.

Command:

`rpicam-hello -n -t 10000 -v 2 --viewfinder-width 1280 --viewfinder-height 720 --lores-width 640 --lores-height 640 --post-process-file /usr/share/rpi-camera-assets/hailo_yolov8_inference.json`

Observed results:

- Viewfinder frames displayed: 276
- Frames dropped: 0
- Object detection messages were generated.
- The application completed without a reported runtime error.

The detected object categories were not validated against ground truth. This experiment confirms functional sample inference, not detection accuracy.

The reported frame count must not be interpreted as a precise accelerator inference throughput measurement.

## 5. IMX296 Camera Validation

Command:

`python3 -m benchmarks.experiments.controlled_illumination_camera_preflight --camera-backend picamera2 --camera-index 0 --width 1280 --height 720 --fps 30 --sample-frames 120`

Results:

- Camera preflight: passed
- Camera backend: picamera2
- Camera model: imx296
- Effective configured
