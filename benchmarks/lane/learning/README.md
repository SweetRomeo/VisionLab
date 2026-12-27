
# Learning-Based Lane Detection Baseline

For the indoor black-tape YOLO pilot see [Field segmentation dataset](tape_dataset.md).
See the [offline YOLO11 workflow](tape_pilot/README.md) for capture checks,
training-only drafts, fine-tuning and field comparison.

## Overview

This module implements an experimental Tiny U-Net baseline for
lane-marking segmentation using the CULane dataset.

The objective is to study learning-based lane detection, including
future comparisons under low-light conditions.

This is an offline research baseline, not a production-ready
vehicle lane detection system.

## Dataset

Dataset: CULane

Local dataset directory:
`benchmarks/data/lane_dataset/`

Available official split lists:

| Split | Images |
|---|---:|
| Training | 88,880 |
| Validation | 9,675 |
| Night test | 7,029 |

Training and validation samples are selected independently.
An initial audit found no shared video directories across
the train, validation, and night-test lists.

The independent night holdout excludes videos observed in earlier geometric benchmark runs.

### Ground-truth masks

Binary segmentation masks are generated from CULane `.lines.txt`
polyline annotations.

- Original line thickness: 8 pixels
- Network input resolution: 224 x 640 (height x width)
- Image interpolation: INTER_AREA
- Mask interpolation: INTER_NEAREST
- Pixel values: 0 (background), 1 (lane)

These generated masks are proxy segmentation targets, not the
official CULane segmentation labels.

## Model

Architecture: Tiny U-Net

- Input: RGB image, 3 channels
- Output: single-channel segmentation logits
- Parameters: approximately 488,001
- Encoder-decoder with skip connections
- Batch normalization and ReLU activations

Training is performed on an NVIDIA RTX 5050 Laptop GPU.
For Hailo-8 inference, see the repeated benchmark below.

## Training configuration

- Optimizer: Adam
- Learning rate: 0.001
- Loss: weighted BCEWithLogitsLoss + soft Dice loss
- Positive class weight: 15.0
- Batch size: 4
- Training subset seed: 42
- Validation subset seed: 43
- Checkpoint selection: validation Dice at threshold 0.5

Example:

```bash
python -m benchmarks.lane.learning.train_tiny_unet \
  --train-samples 4096 \
  --val-samples 256 \
  --epochs 10 \
  --batch-size 4
```

## Experimental results

### Paired low-light fine-tuning experiment

Run `python -m benchmarks.lane.learning.low_light_finetune` from the repository
root with the CULane training/validation splits and the original 4,096-image
checkpoint. The runner starts two models from the same parent weights, each
with a fresh Adam optimizer. Both see the same 1,024 training images in the
same shuffled order for one epoch (seed 44, batch size 4, learning rate 0.0001).
The control uses the original inputs. The other arm multiplies the normalized
RGB values of half the training images by a seeded gain from 0.35 to 0.75.
The masks are identical. These gains simulate darker digital images. Actual
low-light capture also depends on exposure, sensor noise, reflections and blur.

Each run creates its own local `low_light_finetune_*` directory with both
checkpoints and `results.json`. The report compares the parent and both new
models at threshold 0.8 on the same 256 validation images, first at original
brightness and then with a fixed gain of 0.5. It records the ordered path hashes
and parent checkpoint hash. To compare all three models on an unlabelled clip,
pass the printed run directory and the video path to
`python -m benchmarks.lane.learning.replay_finetune_comparison RUN_DIR VIDEO`.
The paired replay records statuses and zero-based pair indices for every model
using the original ROI, without playback pacing. Pair counts measure availability.

The single-seed run on the RTX 5050 Laptop GPU produced the following pooled
pixel Dice scores. Every arm used the same threshold and target masks.

| Model | Original validation | Same images, RGB × 0.5 |
|---|---:|---:|
| Frozen parent | 0.4315 | 0.4161 |
| Additional training, original images | 0.4400 | 0.4291 |
| Additional training, half darkened | 0.4391 | 0.4357 |

The darkening-specific difference from the training control was +0.0066 Dice
on the dimmed inputs and −0.0009 on the originals. The seed, image list and
digital dimming condition limit the scope of this comparison.

With the original ROI and Original inputs, the models returned pairs on 94,
95 and 96 of 233 evaluable validation images respectively. On the 64 frames
where all three returned a pair, mean position errors were 7.36, 7.00 and
7.01 px. On all 1,283 decoded frames of the unlabelled `small_nightRoad.mp4`
pilot, the parent returned one pair and each fine-tuned model returned zero.
This experiment supports keeping the parent checkpoint as the pilot default.

| Train samples | Val samples | Epochs | Best Dice at 0.5 |
|---:|---:|---:|---:|
| 128 | 64 | 5 | 0.1830 |
| 1,024 | 256 | 10 | 0.3435 |
| 4,096 | 256 | 10 | 0.4040 |

The 128-sample experiment used a smaller validation subset,
so its scores are not directly comparable.

### Validation threshold evaluation

The following results use the same 256-image validation subset.

| Training samples | Threshold | Precision | Recall | Dice | IoU |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 0.8 | 0.4187 | 0.3497 | 0.3811 | 0.2354 |
| 4,096 | 0.8 | 0.4516 | 0.4131 | 0.4315 | 0.2751 |

Threshold 0.8 produced the highest Dice among the evaluated
thresholds for the 4,096-sample checkpoint.

These are validation results, not final holdout-test results.

### Effect of image enhancement at inference

The epoch-10 checkpoint trained on 4,096 images was evaluated on the same
256 validation images for every method. Images were resized to 224 × 640
(height × width) before enhancement. The shared VisionLab adapter applied
gamma 0.6, global histogram equalization, or CLAHE (clip limit 4.0,
8 × 8 grid) to the lightness channel. All four modes used identical proxy
masks. The metrics pool pixel counts over the full subset.

| Input | Threshold | Precision | Recall | Dice | IoU |
|---|---:|---:|---:|---:|---:|
| Original | 0.8 | 0.4516 | 0.4131 | 0.4315 | 0.2751 |
| Gamma | 0.8 | 0.4447 | 0.4030 | 0.4228 | 0.2681 |
| Histogram equalization | 0.8 | 0.4644 | 0.3642 | 0.4082 | 0.2565 |
| CLAHE | 0.8 | 0.5061 | 0.2786 | 0.3593 | 0.2190 |

Original, Gamma and Histogram equalization each reached their highest
validation Dice at 0.8 among seven thresholds from 0.3 to 0.9 (step 0.1).
For CLAHE, lowering the threshold from 0.8 to 0.5 increased recall from
0.2786 to 0.3609 and Dice from 0.3593 to 0.3743. Precision fell from
0.5061 to 0.3887. Original had the highest Dice in this experiment.
Threshold selection and scoring used the same validation subset. The
reserved night-test split remains available for an independent evaluation.

To reproduce the fixed-threshold table from the repository root, run

```bash
python -m benchmarks.lane.learning.evaluate_enhancements
```

To repeat the threshold comparison, run

```bash
python -m benchmarks.lane.learning.evaluate_enhancements --thresholds 0.3 0.4 0.5 0.6 0.7 0.8 0.9
```

The evaluator uses the local `benchmarks/results/lane/learning/best_tiny_unet_4096_10e.pt`
checkpoint and samples `benchmarks/data/lane_dataset/list/val_gt.txt` with seed 43.
It prints two SHA-256 digests for comparison with this run.

| Run input | SHA-256 |
|---|---|
| Checkpoint | `cb3d7ef5628bc228fa92e489e930968ff83eeb2067ec8a4761f7372b764b8641` |
| Ordered validation image paths | `2fad3af97a60c232d61d203aa63c7f9e644799288c7091e87961924496e4d1c1` |

### Ego-lane boundary comparison with V1 and V2

From the repository root, with the dataset and checkpoint described above, run

```bash
python -m benchmarks.lane.learning.compare_lane_detectors
```

The runner writes `benchmarks/results/lane/learning/detector_comparison.json`.
Use `--dataset-root`, `--checkpoint` or `--output` to change local paths.
The default run uses the same ordered 256 validation images, checkpoint and
0.8 probability threshold as the enhancement experiment. Each detector receives
the same 640 × 224 enhanced BGR image for each method. V1 uses the default
bright-marking settings. V2 uses those same settings and the implementation
from commit `6bf1088` of the geometric detector branch.

The comparison target is the nearest left and right boundaries enclosing the
centre anchor at the bottom of the road region. The evaluator maps annotated
points into the resized image using pixel-centre coordinates. It fits straight
lines over rows 145–223 and selects the target pair using the CULane adapter.
For Tiny U-Net, the evaluator thresholds the mask and clips it to the geometric
detector's trapezoid. It fits one centreline per 8-connected component spanning
at least 20% of the region's height. Components with multiple horizontal runs
in any row are discarded to avoid fitting a centreline between two branches.
This conversion can lose fragmented or joined markings. It also makes the
figures specific to this input resolution and straight-line representation.

Of the 256 images, 233 had a reference pair under these rules. In the other 23,
16 lacked supported boundaries, 4 had a boundary on the anchor and 3 failed
the width criterion. Pair counts below use the 233 evaluable images as the
denominator. A returned pair measures availability. Its position and angle
errors measure agreement with the annotations.

| Input | V1 pairs | V2 pairs | Tiny U-Net pairs | Frames scored for all three |
|---|---:|---:|---:|---:|
| Original | 14 | 14 | 94 | 11 |
| Gamma | 16 | 18 | 86 | 10 |
| Histogram equalization | 13 | 15 | 87 | 10 |
| CLAHE | 24 | 33 | 80 | 14 |

Each cell below gives mean horizontal error in resized-image pixels and mean
line-angle error in degrees, in that order. Within each row the three detectors
are scored on exactly the same frames. The intersection can differ across rows.

| Input | Shared frames | V1 (px / °) | V2 (px / °) | Tiny U-Net (px / °) |
|---|---:|---:|---:|---:|
| Original | 11 | 8.73 / 4.58 | 8.73 / 4.58 | 7.18 / 3.08 |
| Gamma | 10 | 7.45 / 3.28 | 7.45 / 3.28 | 4.50 / 2.43 |
| Histogram equalization | 10 | 10.45 / 4.32 | 10.45 / 4.32 | 4.95 / 2.70 |
| CLAHE | 14 | 22.20 / 10.34 | 21.64 / 10.18 | 4.61 / 2.32 |

Horizontal error averages the absolute left/right offsets at both ROI endpoint
rows. Angle error averages the acute angular difference of the two boundaries.
The report includes per-frame endpoints, statuses, errors and each detector's
mean over its own returned pairs. Missing errors are stored as JSON `null`.
The small shared samples limit the interpretation of these means.

The report also records descriptive median offline times across all 256 images
after one warm-up call per detector. Timing covers one frame at a time, after
resizing and enhancement. V1/V2 include their built-in rendering. Tiny U-Net
includes tensor transfer, inference, mask readback and boundary extraction.
The report records the CPU, model device and library versions for this run.

### Frozen CULane Night comparison

From the 7,029 official night frames (61 videos), the local audit excluded
40 videos present in earlier geometric benchmark CSVs. The resulting manifest
contains 2,154 frames from 21 videos in official list order. The audit found
zero video overlap with training and validation. Keep the local manifest as
UTF-8 dataset-relative image paths, one per line, with LF endings.

```bash
python -m benchmarks.lane.learning.compare_lane_detectors --night-holdout benchmarks/results/lane/learning/night_holdout_paths.txt
```

The runner verifies the manifest SHA-256
(`dac7955c48e4446bb8f6d1d1181e8efb1cbb4cb1a8f83209e9c49510031831ac`)
before loading the model. It processes all frames in order using the same
four inputs, detectors, threshold and boundary conversion as validation.
The default report is `benchmarks/results/lane/learning/detector_comparison_night_holdout.json`.
For comparison with validation, use the checkpoint identified above and
check its recorded digest in the completed report.

The archived run evaluated all 2,154 frames with the frozen default ROI and
20% minimum vertical span. Of 1,820 frames with an evaluable reference pair,
Tiny U-Net returned 703 on Original, 698 on Gamma, 433 on Histogram Equalization
and 500 on CLAHE. On Original, V1 and V2 returned 24 and 27 pairs respectively.
All three returned pairs on 18 shared frames, with mean position errors of
13.81 px for V1 and V2 and 3.46 px for Tiny U-Net. Tiny U-Net's median
offline detector time on Original was 6.59 ms on the RTX 5050 Laptop GPU.

## Evaluation

### Review changes in V2 pair availability

After running the ego-lane comparison, generate its offline visual review with

```bash
python -m benchmarks.lane.learning.review_lane_disagreements
```

Open `benchmarks/results/lane/learning/detector_comparison_v2_review.html` locally.
It embeds the Original and CLAHE images and draws the fitted CULane reference,
V2 and optional Tiny U-Net boundaries from the saved comparison. Use the
checkboxes to inspect each layer. Images and the generated report stay local.

Among 233 evaluable validation frames, V2 returned a pair only with CLAHE
on 23 (median position error 29.25 px) and only with Original on four
(median 6.88 px). In the 23 CLAHE-only cases, Tiny U-Net returned pairs on
15 Original and 12 CLAHE inputs. These groups are selected by V2's behaviour.
Their counts describe those cases and the validation list includes daylight scenes.

For example, on `driver_23_30frame/05170914_0730.MP4/04790.jpg` both fitted
V2 boundaries lie to the left of their respective reference boundaries under
CLAHE (149.75 px mean position error). On Original, Tiny U-Net returned a
pair with 10.25 px error. This illustrates why a newly returned pair needs
geometric evaluation.

Evaluate classification thresholds:

```bash
python -m benchmarks.lane.learning.evaluate_thresholds
```

Visualize predictions:

```bash
python -m benchmarks.lane.learning.visualize_predictions
```

### PC pilot with a recorded video

From the repository root, run the following command with the local trained
checkpoint in its default location. Choose a constant-frame-rate road video
in the file picker, or pass the video path as the first argument.

```bash
python -m benchmarks.lane.learning.replay_tiny_unet
```

The player uses Original BGR input resized to 640 × 224, the existing Tiny U-Net
and its 0.8 threshold and ego-lane boundary conversion. After one zero-frame
warm-up, it replays at the file's nominal FPS and skips overdue source frames.
The overlay shows only the current pair or the reason it is missing. Press
Q or Esc to end early and write the results.

The report is saved to `benchmarks/results/lane/learning/video_pilot_<video-stem>.json`.
Processed FPS includes pacing. The p50 and p95 latencies measure time from the
frame's scheduled playback time through decoding, resizing, inference, drawing
and the OpenCV preview update. Screen scan-out and camera capture are outside
this measurement. The longest observed interval without a pair counts contiguous
processed source frames with no pair, divided by source FPS. A skipped frame
breaks the interval. The report records the device, checkpoint digest and
preview setting. For headless playback pass a video path and `--no-preview`.

### Inspect missing boundaries in the video pilot

Run `python -m benchmarks.lane.learning.replay_tiny_unet --mask-view` and
select the same video. This offline scan decodes every frame and samples up
to three `missing_boundary` cases with a fixed random seed. If none occur,
it shows the first frame and its actual status. The PNG shows the original,
the full binary mask at 0.8, and fitted candidates (orange) on the source
image. Cyan outlines the detector ROI; green indicates the selected pair
when available. The headers give the zero-based frame index, source time,
candidate count and selection status.

Each scan creates a fresh run folder under `benchmarks/results/lane/learning/`
(or the system temp directory if folder creation fails). The terminal prints
the full JSON path after saving the counts, before PNG encoding. Both outputs
use the stem `mask_review_<video-stem>`. Windows opens the PNG on completion.
Use `--no-preview` to skip opening it.
The cyan outline on both the mask and candidate panels marks the same ROI.
The sibling `mask_review_<video-stem>.json` counts every decoded
`missing_boundary` frame once, grouped by the side lacking a fitted bottom
endpoint. For that half of the image it records absent foreground, foreground
only outside the ROI, or foreground inside the ROI. Inside pixels are classified
using the actual connected-component filters (short, branched, both kinds, or
at least one component that passed). A component may cross the centre and
produce an endpoint on the other side. These counts describe predicted mask
pixels and do not identify ground-truth lanes. Timing in the separate pilot
JSON describes the original paced replay.

### Compare the upper ROI width on a recorded clip

Run `python -m benchmarks.lane.learning.replay_tiny_unet --compare-roi` and
choose the same video. This diagnostic decodes every frame in order and runs
Original + Tiny U-Net once per frame. It fits pairs twice on that mask.
On the default 640 × 224 input, the upper corners move from x=224/416 to
160/480. Both use y=145 and keep the same lower edge and selection rules.
The JSON records paired availability, all gained/lost frame indices (zero-based),
both configurations and the checkpoint digest. The PNG shows up to three
fixed-seed examples per change direction, or the first frame if availability
never changes. Cyan outlines the ROI and green marks a returned pair.
Inspect which road markings the new lines follow before considering any
change to the default configuration. These counts describe availability.

### Trace provisional point labels through the night pilot

From the repository root, run

```bash
python -m benchmarks.lane.learning.diagnose_pilot_points path/to/small_nightRoad.mp4
python -m benchmarks.lane.learning.diagnose_pilot_points path/to/small_nightRoad.mp4 --wider-roi
```

The manifest in `benchmarks/lane/config/night_pilot_points.json` identifies
the clip by SHA-256. It samples the midpoint of 24 equal frame-count intervals
across the 1,283 decoded frames. The assistant visually estimated one point per
confidently identifiable ego-lane boundary on the resized Original images,
using brighter crops to inspect faint markings. The coordinates are provisional.
For thesis use, have a human review them against the source video. A null
point records uncertainty and is excluded from that side's denominator.

The CLI checks for mask pixels within five horizontal pixels on the labelled
row before clipping, after ROI clipping, and after connected-component filtering.
It records the selected line's point error when a pair exists. Local mask
support alone cannot establish that the model found the entire correct line.
Each run writes a JSON summary and 24 comparison PNGs to its own local folder.
Yellow rings indicate the reference points, cyan marks the ROI and the tinted
pixels show the thresholded mask. The baseline and wider runs use the same
640 × 224 input, checkpoint and 0.8 threshold.

| First stage without support, or last stage reached | Left (21 points) | Right (23 points) |
|---|---:|---:|
| No nearby mask pixel | 8 | 4 |
| Nearby mask pixels lost to baseline ROI | 11 | 3 |
| Nearby pixels rejected by component filters | 0 | 3 |
| At least one component retained near point | 2 | 13 |

The existing wider-top ROI admitted pixels near four additional left points
(frames 935, 988, 1095 and 1149). The minimum vertical-span filter rejected
their components. At frame 935 the wider ROI also admitted pixels near the
right point, where the branch filter rejected the component. Neither setting
returned a full pair on these 24 frames. These point-level results describe
one road clip; they do not measure the physical lighting rig.

### Minimum span of short lane markings

Run `python -m benchmarks.lane.learning.compare_component_span` for the paired
validation experiment. The runner computes one frozen Tiny U-Net mask per
Original input and fits both settings to it. The 0.8 threshold, 640 × 224 input
and wider-top ROI (0.25–0.75 at the upper edge) are shared. The minimum vertical
span changes from 20% to 10% of the 78-pixel ROI span (at least 16 versus 8
pixels of vertical endpoint separation). The JSON report records both sets of
endpoints per image and the checkpoint and sample fingerprints.

| Validation metric | 20% | 10% |
|---|---:|---:|
| Returned pairs / evaluable frames | 114 / 233 | 143 / 233 |
| Pair availability | 48.93% | 61.37% |
| Mean position error on the same 114 frames | 17.44 px | 17.10 px |
| Mean angle error on the same 114 frames | 4.96° | 5.09° |
| Mean position error over each setting's returned pairs | 17.44 px | 24.16 px |

Of 256 validation images, 233 had a reference pair. Lowering the minimum
gained 29 pairs, lost zero and left 90 evaluable frames without a pair.
The 29 additional pairs had a mean error of 51.88 px and 13.90° (median
position error 40.00 px, range 3.75–132.00 px).

To reproduce the pilot check, repeat the wider-ROI point diagnostic above with
`--min-span-ratio 0.10`. Of the four left points previously rejected for short
components, frames 988 and 1095 then retained local support. The 10% setting
returned one pair on the 24 pilot frames (frame 1256, provisional left/right
point errors 11.35/3.21 px); the 20% setting returned zero. This single-clip
result and the larger geometric errors among the validation gains support
keeping 20% as the default. The 10% experiment used validation and pilot data
only.

### Compare V2 black-tape profiles offline

Run from the repository root with NumPy and OpenCV. This replay works without
a camera, Pi, PyTorch or model checkpoint. Supply one or more video paths or
directories containing completed, duration-limited `field_*` recordings.

```bash
python -m benchmarks.lane.compare_v2_rois benchmarks/results/lane/konum/gece/far_kapali/seviye_10 --all-frames --workers 4
```

By default the command samples 30 midpoint frames per clip with one worker.
Use `--samples N` for a quick review or `--all-frames` to cover every recorded
frame. Workers process separate clips. Each decoded image is resized once to
640 × 224 and passed to V2 with both profiles, without enhancement.

The experimental `benchmarks/lane/config/black_tape_wide_left.json` changes
only `roi_top_left_x_ratio` from 0.28 to 0.16 relative to `black_tape_pilot.json`.
This moves the upper-left limit from 179.2 to 102.4 pixels. The same setting
affects both the search polygon and the acceptance of extrapolated and refined
line positions. Existing defaults are unchanged. To try the profile separately,
pass its path with `--detector-config` to the field pilot or the CPU benchmark.

Each run creates a fresh folder under `benchmarks/results/lane/roi`.
`summary.json` records the effective settings, skipped runs and counts of
frames with a pair from both profiles, neither, only the trial (`gained`),
or only the baseline (`lost`). Each clip has a `frames.csv` with one-based
frame numbers, statuses, rejection reasons and boundary endpoints. Inspect
`middle.jpg` and, when present, `gained.jpg` and `lost.jpg` for the first
change in each direction. Yellow outlines mark the search regions.

These counts measure pair availability. Verify the endpoints against manual
labels on independent clips before drawing conclusions about accuracy.
Live processing can skip frames and uses images before video compression,
so keep live and decoded replay counts separate.

### Compare 12 CPU pipelines on recorded Pi clips

Run from the repository root with NumPy, OpenCV, psutil and a CPU-compatible
PyTorch installation. Copy the trained Tiny U-Net checkpoint to the Pi and
provide its path. The default profile is `benchmarks/lane/config/black_tape_pilot.json`.

```bash
python3 -m benchmarks.lane.pi_lane_benchmark \
  benchmarks/results/lane/field/gunduz \
  --checkpoint benchmarks/results/lane/learning/best_tiny_unet_4096_10e.pt \
  --samples 30 --threads 1
```

Pass one or more field run directories or video paths. Directory searches
include every complete, duration-limited `field_*` run and list early stops in
`skipped_runs`. Pass a video file explicitly to include a shorter recording.
Use `--detector-config` for a different shared geometry. Keep the thread count
fixed across runs. The default is one thread each for OpenCV and PyTorch.

The benchmark resizes to 640 × 224 and runs V1, V2 and Tiny U-Net on Original,
Gamma, histogram equalization and CLAHE. Each combination warms up once per
clip. All 12 pipelines receive identical source frames, with the first pipeline
rotating between samples. Sampling uses the midpoints of 30 equal time bins
by default, capped at the frame count. Use `--all-frames` for full replay.
For labelled evaluation, replace `--samples 30` with `--labels points.json`
and pass a single matching video. The manifest uses the format of
`benchmarks/lane/config/night_pilot_points.json`, including the video SHA-256,
decoded frame count, zero-based indices and left/right points in input pixels.

Each invocation creates a directory under `benchmarks/results/lane/comparison`.
`summary.json` records settings, hashes and per-clip results after each completed
clip. Each clip folder contains `frames.csv` with one-based frame numbers and a
`comparison.jpg` grid from the middle sample.

- Processing FPS uses summed enhancement and detector time. Timing includes
  detector postprocessing and built-in rendering, and excludes decode, resize,
  warm-up, resource sampling and report generation. Live camera latency also
  includes acquisition pipeline work and queueing.
- Process CPU is CPU time divided by elapsed processing time and may exceed
  100% across threads. Sampled RSS covers the shared process with all models
  loaded. Thermal zone 0 is sampled after each prediction when available.
- Pair rate counts frames with both selected boundaries. Centre spread is
  the population standard deviation of the bottom midpoint on successful
  frames. Interpret this as jitter only for a fixed scene. Position MAE uses
  horizontal distance at each labelled row covered by a detected pair.
  Check the scored point count. Missing measurements are null.

### Repeat the three CPU detectors on matched field frames (#107)

For a paired [Jetson CUDA and Pi Hailo-8 replay](../jetson_replay.md),
freeze the input pixels once before measuring either board.

Use the same CPU protocol on the Pi, PC or Jetson. Run from the project root
with the field benchmark dependencies and the Tiny U-Net checkpoint. No camera,
network connection or accelerator is required.

```bash
python3 -u -m benchmarks.lane.repeated_cpu_benchmark path/to/recording.avi \
  --samples 30 --repeats 5 --warmup 3 --threads 4
```

The default checkpoint is `benchmarks/results/lane/learning/best_tiny_unet_4096_10e.pt`.
Use `--checkpoint` to override it. Pass multiple files or a directory of
completed field runs to evaluate each recording separately. Directory inputs
skip failed and early-stop runs. An explicit video bypasses that filter.

For a long SSH run, set `RUN` to the folder containing the desired field recording
and launch the benchmark in the background. Ctrl+C on `tail` stops viewing the log.

```bash
log="lane_cpu_$(date +%Y%m%d_%H%M%S).log"
nohup python3 -u -m benchmarks.lane.repeated_cpu_benchmark "${RUN:?Set RUN first}" \
  > "$log" 2>&1 < /dev/null &
echo "PID $!   Log $log"
tail -f "$log"
```

The runner loads up to 30 distinct midpoint frames per clip into memory at
640 × 224. It warms each method once per clip with three untimed predictions,
then rotates the starting method across repetitions. V2, Tiny U-Net and
adaptive hybrid share the black-tape profile and receive the same BGR frames
in the same order. Both learned methods run their own inference. Timing
includes detector preprocessing, prediction, postprocessing, any built-in
rendering and adaptive retries. Loading, decode, resize, warm-up and file I/O
are excluded. This measures offline throughput on CPU. For live capture and
queue latency use the field pilot.

Each run creates a new folder under `benchmarks/results/lane/repeated_cpu`
unless `--output-dir` is specified.

- `summary.json` records settings, environment, planned videos, sample numbers,
  video and resized-pixel hashes, model hash, per-repeat results and the mean
  and sample standard deviation of each metric across repetitions. With one
  repeat the standard deviation is null. Check hashes before comparing devices.
- `repetitions.csv` contains one row per clip, repetition and method. FPS uses
  total measured time including misses. CPU percentage is process CPU time
  divided by measured wall time × 100 and can exceed 100%. Temperature is
  thermal zone 0 after each method when available. Latency P50 and P95 are
  computed within each repeat before aggregation.
- `clip_*/repeat_*.csv` records one-based frame numbers, timing, status, fitted
  endpoints and the last adaptive stage, including rejected attempts.
  Pair rate measures availability. Repeating the same frames estimates timing
  variation and does not add independent accuracy samples.

The runner publishes summary and CSV updates after all selected methods finish a
repetition. If interrupted, use the completed repetitions listed in the partial
summary. Starting another run creates a separate directory.

### Compare CPU and Hailo-8 on the same frames (#111)

Use the same command with `--hef` on a Pi with the HailoRT Python bindings,
the CPU dependencies above and matching Tiny U-Net weights. Start in the
repository root. The video can also be a folder of completed field captures.

```bash
hef=benchmarks/results/lane/learning/tiny_unet.hef
clip=benchmarks/results/lane/field/gece/far_acik/seviye_05
python3 -u -m benchmarks.lane.repeated_cpu_benchmark "$clip" --hef "$hef" \
  --samples 3 --repeats 1 --warmup 1 --threads 4 --recover-left-fit
```

Check that the summary is complete and lists five methods. Inspect the HEF
hash, HailoRT version, device identity and stream metadata. For the pilot HEF
the native mask threshold should be 193. The three CPU methods run unchanged.
`tiny_unet_hailo` and `adaptive_hybrid_hailo` run segmentation on the accelerator
and share the CPU postprocessing code. With five repetitions each method runs
first once. Omitting `--hef` keeps the CPU-only mode and requires no HailoRT.
The HailoRT round-robin scheduler activates the network. Each prediction waits
for completion before reading the mask. A failed or missing completion stops
the benchmark so stale output cannot count as a prediction.

```bash
python3 -u -m benchmarks.lane.repeated_cpu_benchmark \
  benchmarks/results/lane/field/gece/{far_kapali,far_acik}/{seviye_03,seviye_05} \
  --hef "$hef" --samples 30 --repeats 5 --warmup 3 --threads 4 --recover-left-fit
```

The HEF must implement a single `tiny_unet` network group, with raw UINT8
NHWC RGB input (224 × 640 × 3), internal /255 normalization and a UINT8
single-channel logit output. The threshold comes from the output scale and
zero point. Checkpoint and HEF hashes identify the inputs. It is up to the
experimenter to supply the HEF exported from those weights.

The runner keeps one configured model open and waits for each batch of one.
Timing includes BGR to RGB conversion, transfers, inference, thresholding,
lane selection and any adaptive retries. It excludes model setup, sample
loading, label scoring and telemetry. The process RSS peak is sampled after
each prediction and covers all loaded models. Temperature is sampled from
the host at the end of each method. Failures propagate without switching
backends. Synthetic CLI throughput and hardware-only latency have a different
timing scope.

Optionally append `--labels path/to/labels.json` to the 30-sample run. Use
the manual row manifest described below, one file per run. Supply a matching
video SHA-256 and at least one sampled frame per clip. Labels never change
frame selection. The runner excludes frames containing only -1 coordinates
from error calculations and lists them separately. Missing pairs have no
position error. Per-frame errors average absolute horizontal differences at
the labelled rows. Centre errors use the midpoint of the two boundaries.
`scored_frames` counts valid labelled detections per method. For each CPU
method with a Hailo counterpart, `matched_frames` and
`matched_center_mae_px` cover the intersection of their scored frames within
that repetition. Missing measurements are null. Each aggregate records its
number of contributing repetitions. Repeated measurements of one image
still represent a single labelled example.

### Confirm a displaced left tape fit with V2 (#109)

The optional `--recover-left-fit` flag enables one extra attempt in the
adaptive hybrid. Omit it to reproduce the original policy. The flag is
available in the repeated benchmark, `diagnose_tape` and the field pilot
with `--detector adaptive-hybrid`.

Run both policies on the same recorded clips from the repository root in Bash.

```bash
clips=(benchmarks/results/lane/field/gece/{far_kapali,far_acik}/{seviye_03,seviye_05})
python3 -u -m benchmarks.lane.repeated_cpu_benchmark "${clips[@]}" --repeats 5 --samples 30 --threads 4
python3 -u -m benchmarks.lane.repeated_cpu_benchmark "${clips[@]}" --repeats 5 --samples 30 --threads 4 --recover-left-fit
```

The retry requires an initial pair of learned seeds and a failed left line
fit. At 640 px the black-tape profile expands the left search radius from
32 to 48 px. The right radius, original-image support tests and pair geometry
checks stay fixed. A valid refit must agree with a fresh V2 pair at both ends
of both lines within one minimum tape width (10 px). A missing V2 pair yields
`no_v2_confirmation`, and excess separation yields `v2_disagreement`.
Successful pairs, contrast vetoes and geometry vetoes never trigger the retry.
The extra work is timed and uses the existing mask.

Compare `recover_left_fit`, frame hashes and checkpoint hashes in the two
summaries. The `v2_refit` stage counts attempts including failures. Filter
the per-frame CSV by stage and status to count recoveries. Compare position
errors on the same labelled frames, reporting recovered frames separately.

### Check CPU postprocessing changes (#113)

The dark-tape fitter finds complete runs across all ROI rows at once. Each row
still contributes at most one centre. Ties favor the leftmost eligible run.
The initial fit and its optional left-side retry share the original frame's
paint mask. V2 uses that same mask but generates its own Hough candidates and
applies its own support and geometry checks. No mask survives into another
prediction, even if the camera reuses its input buffer.

For a before/after comparison, run the five-repeat command above on both
revisions. Check the resized frame hashes and match CSV rows by video hash,
repetition, method and frame number. Compare status, stage and both boundary
endpoints including partial detections. Report latency by stage as well as
overall. The dark-tape fitter is shared with geometric V2, so time V2 on
both revisions too. A stage duration measured from the CSV includes the
whole prediction for frames ending at that stage.

### Record the Global Shutter Camera with live lane output on a Raspberry Pi

On the Pi desktop, run this from the repository root for a 30-second desk check.
The default OpenCV V2 detector uses the Pi CPU and needs only the Pi OS Python
packages `python3-picamera2`, `python3-opencv` and `python3-numpy`. Select an
IMX296 with `--camera-index` if multiple cameras are connected.

```bash
python3 -m benchmarks.lane.pi_field_pilot --seconds 30 --preview
```

For the indoor black-tape course, select the dark-marking profile from the
repository root:

```bash
python3 -m benchmarks.lane.pi_field_pilot --detector v2 --detector-config benchmarks/lane/config/black_tape_pilot.json --seconds 30
```

V2 records the profile path in `detector_config` and all effective settings in
`lane_detector_parameters` in `summary.json`. Omitting the profile uses the
default bright-marking settings.

Point the camera at a road image to inspect the overlay. A blank wall can give
`no_supported_boundaries` throughout a successful recording. With SSH, omit
`--preview` to print live statuses in the terminal. Q or Esc in the preview,
Ctrl+C in the terminal, or the duration limit ends the recording. Leave the
process running through the final video check. For an in-car research clip,
frame and focus the road while parked, then start the pilot before moving.

The pilot requests 1280 × 720 at 30 FPS from one camera. It writes unannotated
MJPEG video, resizes the latest available frame to 640 × 224 and estimates
lane boundaries. Results belong to individual frames. To use the PC pilot's
Original + Tiny U-Net pipeline on the Pi CPU, install a compatible PyTorch
in the same Python environment and pass `--detector tiny-unet --checkpoint
/path/to/best_tiny_unet_4096_10e.pt`. Hailo identification, when available,
is recorded separately. All detectors execute on the CPU.

For the indoor black-tape course with the same PyTorch installation and
checkpoint, opt into adaptive inference with the fixed dark profile:

```bash
python3 -m benchmarks.lane.pi_field_pilot --detector adaptive-hybrid --seconds 30
```

The adaptive option uses `black_tape_wide_left.json` automatically.
`--detector-config` remains specific to V2. The field summary records both
ROI settings, gamma and `adaptive_final_stage` counts for processed frames
(including rejections and excluding warm-up). Each frame ending at `gamma`
costs one additional Tiny U-Net inference.

Each run prints its new directory under `benchmarks/results/lane/field/`.
Use `--output-dir` to record to another drive. In that directory:

- The AVI contains camera frames at a nominal 30 FPS. `capture.csv` records
  their monotonic arrival times on the Pi and one-based frame numbers. Each
  row also records the camera's `sensor_timestamp_ns`, `exposure_time_us`,
  `analogue_gain` and `digital_gain` from the same Picamera2 request as the
  recorded image. A blank cell means the camera omitted that value.
- `lanes.csv` links each analyzed frame to its status, latency and available
  endpoints in the 640 × 224 image (origin at the top left).
- `summary.json` records the camera mode, backend, measured acquisition and
  processing FPS, p50/p95 latency, and the number of overwritten pending
  inference frames. Latency starts when Python receives the camera array
  and ends after inference and the optional preview update.
- For the lighting desk check, compare `camera_metadata_frame_counts` in
  `summary.json` with `captured_frames` to see which readings are available.
  Change the illumination during the clip and inspect exposure and gain in
  `capture.csv` around the transition. Join to `lanes.csv` using `frame` to
  inspect the camera settings behind a particular lane result.
- Before a field run, check that `status` is `complete`, the AVI plays,
  `decoded_video_frames` equals `captured_frames`, and `processed_frames`
  is positive. Use the desk clip's `video_bytes` and duration to estimate
  free space for a longer run. Lane correctness needs a visual check of the
  road markings. The raw clip can also be opened in the existing PC pilot.

### Black-tape position diagnostics (#105)

Run from the repository root with the local frozen checkpoint and labelled AVI captures.

```bash
python -m benchmarks.lane.learning.diagnose_tape path/to/labels.json path/to/recordings
```

The manual JSON manifest has `source` set to `manual`, `size` set to `[640,224]`,
an increasing `rows` array of y coordinates and a `frames` array. Each entry needs
the video stem (`video`), AVI SHA-256 (`sha`), zero-based `index`, one-based `n`
and alternating left/right x coordinates in `points` for each row. Use fully
visible, labelled frames only. Report excluded uncertain frames separately.
The runner verifies file hashes and frame positions before scoring.

This CPU-only experiment uses `black_tape_wide_left.json` and compares original
and gamma inputs separately. For each input it saves the frozen 0.8 Tiny U-Net
result, a hybrid experiment and geometric V2. Only missing pairs get a second
attempt at 10% minimum vertical component span instead of 20%. Both learned
seeds must fit locally supported dark runs in the **original** image at the
original coverage requirement. The corrected pair must still pass the anchor,
geometry and width gates. Rejected pairs stay missing. The hybrid shares the
geometric detector's tape fitting routines. No V2 prediction or manual label
is used to generate a seed. Benchmark defaults are unchanged.

By default adaptive inference starts with the original-input hybrid. Only if its learned
candidates are still missing does it retry the same mask with the left ROI
ratios halved (top 0.16 → 0.08, bottom 0.08 → 0.04). If candidates remain
missing, it restores the first ROI and runs Tiny U-Net once more with gamma
0.6. Each pass uses the same span and support rules. A geometry or tape
rejection ends the search. No stage replaces an accepted pair.

The `adaptive` section reports model calls for this policy alone, recoveries
and losses relative to the original hybrid, and matched errors with V2.
The diagnostic also runs a separate unconditional gamma control. Per-frame
`original.stage` records the last attempt, including failed attempts.
`original.wide_attempt` and `original.gamma_attempt` are null when skipped.

Each run writes a separate `tape_*/summary.json` under the learning results
directory. Use `matched` for errors on identical successful frames across all
three arms. Check pair counts, individual boundaries, recoveries and losses
alongside center MAE. All differences are horizontal pixels, prediction minus
label. Point traces check foreground within ±5 px. For detected pairs,
`mask_bias` estimates the nearest retained run center minus label within the
profile's search radius of the fitted line. `fit_bias` measures the fitted line
minus that run center on the same subset. This association is approximate.
Rows without nearby retained support do not enter these two means.
Confirm on fresh recordings before drawing conclusions about generalization.

## Current limitations

- False positives around vehicles and roadside structures
- Incomplete or fragmented lane predictions
- Degraded predictions under strong glare
- Proxy mask quality depends on annotation conversion
- Night holdout results cover the original frozen geometry; the span experiment used validation data.
- Hailo-8 latency and accuracy depend on the compiled HEF and target runtime.

## Planned work

1. Improve reproducibility and dataset validation.
2. Review disagreements and missed pairs on validation frames before freezing the boundary conversion.
3. Independently review the provisional night pilot labels before using them as thesis ground truth.
4. Investigate Raspberry Pi 5 and Hailo-8 deployment feasibility.

## Repository policy

CULane images, generated predictions, and model checkpoints
remain local and are excluded from Git.

Related issue: #87
