# Single-Target Lane Detection — VisionLab Experimental Package

This package provides a geometric baseline for detecting the two boundaries of a single target lane and comparing lane-detection behavior across image-enhancement methods.

## Contents

- `lane_detection.py` — Geometric detector that selects the two boundaries of a single target lane.
- `lane_detection_compare.py` — Compares Original and CLAHE using the same reference point and detector configuration.
- `lane_roi_road_02.json` — Previously calibrated ROI configuration for the second, portrait-oriented road image.
- `test_lane_detection.py` — Standalone regression test suite containing 23 tests.

## Setup

Place the files under:

```text
VisionLab/pure-python/
```

The Python environment must provide:

- `numpy`
- `cv2` / OpenCV

## Running the Tests

From the `pure-python` directory:

```bash
python -m unittest test_lane_detection.py -v
```

## Running the Comparison

For the second road image located under `benchmarks/data`:

```bash
python lane_detection_compare.py \
  --image "../benchmarks/data/lane_test_road_02.jpg" \
  --detector-config lane_roi_road_02.json
```

To explicitly select the **RIGHT** lane in the first image:

```bash
python lane_detection_compare.py \
  --image "../benchmarks/data/lane_test.jpg" \
  --anchor-x 0.75
```

## Reference Point and Calibration

`--anchor-x` defines a horizontal reference position that is expected to lie inside the target lane at the bottom row of the ROI.

For example:

- `0.5` represents the horizontal center of the image.
- `0.75` selects a reference point further to the right.

For real-camera experiments, the reference position, ROI, `minimum_lane_width_ratio`, and `maximum_lane_width_ratio` values should be determined using a separate calibration image set and then kept fixed during evaluation.

Lane-width thresholds are expressed as image-relative ratios, not as physical widths in meters.

In the first test image, the image center lies approximately on the middle lane marking. Therefore, using the default reference produces an `anchor_on_boundary` result.

The detector does not automatically decide whether the left or right lane should be selected.

## Detection Behavior

The detector follows these principles:

- The nearest supported boundary lines on both sides of the reference point are selected.
- Near-vertical center lines are accepted.
- Dashed lane markings require at least one visible supported line segment.
- Hough-line candidates are validated against lane-marking pixels and then refitted.
- If the nearest boundary pair is invalid, the detector does not search progressively farther outward for another pair.
- If a boundary is missing, the reference lies on a boundary, or the geometry is invalid, no green lane area is drawn.
- The green overlay represents only the visible portion of the selected target lane inside the ROI.

## Result Recording

Each execution is stored in a separate directory under:

```text
lane_test_results/
```

`results.json` uses:

```text
schema_version = 2
```

Relevant fields include:

- `target_lane_found` — Indicates whether a valid target-lane boundary pair was accepted.
- `left_boundary` — Detected left boundary of the selected target lane.
- `right_boundary` — Detected right boundary of the selected target lane.
- `status` — Describes the detection result or failure condition.

The previous `both_lanes_found` field has been removed because the detector evaluates a single target lane rather than counting two separate lanes.

## Limitations

This implementation is a geometric baseline intended for relatively straight and visible white or yellow lane markings.

It is not:

- a semantic road-segmentation system,
- a complete autonomous-driving perception system,
- or a learned lane-detection model.

Incorrect selections may still occur when inner lane boundaries disappear or when bright objects resemble lane markings.

Calibrated lane-width constraints can reduce these cases but do not guarantee correct detection.

Sharp curves and live-camera latency have not yet been validated with this package.

A `True` detection result does not represent detection accuracy by itself. Accuracy should instead be evaluated by measuring positional agreement against the same annotated target lane.

All enhancement methods being compared must use identical lane-detector settings.

## Dark Tape on a Bright Floor

The default `marking_polarity` is `bright`, preserving the white/yellow-road
baseline. The physical black-tape pilot is opt-in. Dark mode uses a median
background estimate, a maximum HLS lightness, and a minimum local contrast to
build the marking mask. Contrast validation requires a marking darker than
both flanks. Complete mask runs are used for thick-tape centre fitting;
`dark_min_width_ratio` can reject thinner floor joints. The background kernel
must be wider than the tape, and flank samples must lie outside the tape.

From the repository root, with the camera preview server still running:

```bash
curl --fail http://127.0.0.1:8080/snapshot.jpg --output /tmp/visionlab_lane_current.jpg
python3 benchmarks/lane/real_image_lane_pilot.py \
  --input /tmp/visionlab_lane_current.jpg \
  --detector-config benchmarks/lane/config/black_tape_pilot.json \
  --output-dir /tmp/visionlab-black-tape-results
```

`black_tape_pilot.json` is an initial calibration for the 1280x720 indoor setup
with two thick dark strips. It expands the ROI upward and outward. Its pixel
kernel size, minimum marking width, and flank distance require recalibration
after changing resolution, mounting, tape, or floor. It is not a road preset.
Calibrate on separate images, freeze one configuration for all enhancement
methods, and evaluate on new images and light levels. A calibration-frame
smoke test is not an independent accuracy measurement.

The four-method pilot accepts `--detector-config` using the same validated JSON
format as the comparison tool. It records the expanded detector parameters,
processing parameters, boundary coordinates, and each method's status in
`results.json`, alongside the existing source, enhancement, edge, ROI, and
overlay PNGs. Omitting the config preserves the original bright-marking
detector defaults. Use a separate `--output-dir` for each run to retain results.

## Validation

The dark-tape changes passed 29 targeted tests with OpenCV 5.0.0:

- 23 standalone detector and comparison regressions,
- 5 existing detector/enhancement integration tests,
- 1 four-method physical-pilot CLI test.

Run them from the repository root:

```bash
python3 -m unittest discover -s pure-python -p test_lane_detection.py -v
python3 -m unittest discover -s pure-python/tests -p 'test_lane*' -v
python3 -m unittest discover -s benchmarks/lane/tests -p test_real_image_lane_pilot.py -v
```

Covered cases include:

- target-lane selection in multi-lane scenes,
- vertical lane markings,
- dashed lane markings,
- ambiguous reference positions,
- prevention of fallback to outer boundaries,
- missing-boundary handling,
- lane-marking-like noise,
- ROI behavior,
- three image resolutions,
- command-line result generation.
- opt-in dark polarity, thick-tape centre fitting, and rejection of thin floor joints,
- dark missing-boundary, blank-floor and sparse-noise failures,
- recording one fixed dark-tape calibration for all four enhancement methods.

These targeted results do not imply that the full repository test suite was rerun.

