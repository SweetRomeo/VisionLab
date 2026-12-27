# Offline black tape workflow

Run these modules from the repository root. Keep recordings, reviewed
JSON, checkpoints and reports on the local machine. The report embeds
the selected field frames.

## Environment

Use Python 3.11+ with NumPy and OpenCV for the capture audit and unit tests.
The optional model tools use PyTorch, torchvision and Ultralytics.
The pilot used Python 3.13, PyTorch 2.14.1, torchvision 0.29.1,
Ultralytics 8.4.260 and OpenCV 4.11.0. Use a compatible CPU or CUDA
build of PyTorch and torchvision in a separate environment.
The checkpoint loader and raw mask decoding depend on that Ultralytics
version. With the dependencies installed, no external service is required.

Only use trusted local YOLO11 **segmentation** checkpoints. The restricted
loader supports the Nano and Small architectures used for this pilot.
Class 0 must be `black_line` or `black line`. The model keeps its original
head, but the field training data supervises only class 0. Preserve the
source weights. Performance on other classes or scenes can decline.

## Collect and inspect

Open [collection.html](collection.html) locally in a browser. It generates
Pi commands for 312 slots across separate UTC days A and B (training)
and C (validation). For each pose collect daylight with headlamps off/on,
then night at ambient levels 3, 5 and 10 with both headlamp states.
Use the actual lighting conditions in the log. Check the saved JSON
after each block. No connection to the Pi is made by the page.

Copy the field tree to the PC with the original paths. Use PowerShell
with the project environment activated. Change the paths to match the
local machine. Use a new output name for each run.

```powershell
$root = "benchmarks/results/lane"
$clips = "$root/field/tape_v1"
$labels = @("$HOME/Downloads/VisionLab_etiketler_114.json", "$HOME/Downloads/VisionLab_konum_etiketler_39.json")
python -m benchmarks.lane.learning.tape_pilot.session --root $clips --report "$root/audit_A.json"
```

Each slot contains a field run directory with summary.json, an AVI,
capture.csv and lanes.csv. The audit decodes all frames, checks IMX296
capture at 1280 × 720 with a six-second request at 30 FPS, and flags
missing metadata, repeat takes, identical midpoints and conflicting dates.
Missing slots are reported for partial collections. A nonzero exit indicates
a warning, an error or no readable slot. Override the default evaluation
days with `--reserved YYYYMMDD YYYYMMDD` if using a different evaluation set.
The audit cannot verify actual pose, lighting or tape visibility. Keep one
reviewed take per slot in a working copy. Keep the originals separately.

## Review and train

Follow [dataset preparation](../tape_dataset.md) with the same video
root and evaluation files. Preserve the initial manifest and images.
For optional suggestions on a **fresh** prepared folder, use an existing
trusted checkpoint. Skip this step for fully manual annotation.

```powershell
$folder = "$root/tape_v1_review"
$weights = "$HOME/Downloads/yolo11n-seg_best.pt"
python -m benchmarks.lane.learning.tape_pilot.draft $folder --weights $weights --device cuda
```

Open `review_drafts.html` or the original `review.html`. Drafts require
two usable, non-overlapping contours. Only training frames receive
suggestions. Nothing is auto-approved. Correct both outlines, reject
ambiguous cases and download the reviewed JSON. Label validation
frames independently. Exporting the ZIP is optional for local training.

```powershell
$review = "$HOME/Downloads/VisionLab_bant_etiketleri.json"
python -m benchmarks.lane.learning.tape_pilot.train --folder $folder --annotations $review --root $clips --labels $labels --weights $weights --output "$root/nano_run" --epochs 30 --seed 115 --device cuda
```

Use `--device cpu` to run without CUDA. Repeat with the Small source
checkpoint and a different directory for a matched experiment.
The training command rechecks the prepared split and the two evaluation
exclusion files through the dataset exporter. It samples only training
frames for gradient updates. Inputs are 640 × 360 with 12 pixels of padding
above and below. The first 11 layers are frozen. The loop uses batches
of up to four, bounded affine and photometric augmentation, horizontal
flips, AdamW and cosine decay. The seed controls the sampler and PyTorch
randomness. GPU results may vary slightly.

The best epoch maximizes the mean IoU of a one-to-one assignment to two
validation masks. Missing instances score zero. Extra predictions are
counted separately. Inspect them before interpreting the result.
`training.json` records the epoch history and hashes. `best_state.pt` stores
the state dictionary. Use the reloadable `best.pt` for inference.

## Compare frozen checkpoints

Use the lighting file first and the pose file second. The video root
must include the evaluation recordings, which may be outside the training
tree. The frame reader checks source SHA-256 and frame numbering.
Checkpoints produced here also record the exact evaluation file digests.
Prior or external checkpoints may lack that provenance.

```powershell
python -m benchmarks.lane.learning.tape_pilot.compare --root $root --labels $labels --model nano_original $weights --model nano_pilot "$root/nano_run/best.pt" --output "$root/field_comparison" --device cuda
```

Repeat `--model NAME PATH` for other checkpoints. Optional
`--source-test PATH` counts black instances on the original single-strip
ZIP's 640 × 480 test/images subset to check for extra predictions.
This count alone cannot measure localization.

Read `report.html` locally. `field.csv` provides per-frame values and
`field.json` provides counts, errors and checkpoint hashes.
At confidence 0.25 and NMS IoU 0.70, the two highest-confidence class-0
masks are ordered horizontally. A hit requires both annotated points
in the corresponding masks at all three rows (95, 140, 185 on the
640 × 224 grid). Strict hits also require exactly two black masks.
Uncertain points exclude the entire frame from scoring.
The conditional centre MAE and its frame-level P95 use only frames where
both masks intersect all rows. Always report this denominator. Do not
interpret the six-point test as mask IoU or treat consecutive samples
from the same recording as independent. Keep a new session for final
testing after development.

Run `python -m unittest benchmarks.lane.tests.test_tape_pilot` for
the hardware-independent tests.
