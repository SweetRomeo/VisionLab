# Field segmentation dataset

Use the existing field captures to label two visible strips of black tape.
Each strip is a separate instance of class 0 (`black_line`). The pilot
uses the original full-resolution frames and a single midpoint per static
recording to limit repeated observations. It requires Python, NumPy and
OpenCV. Keep all field data and generated files under ignored results.

## Prepare

Run from the repository root with the project environment active.
Use a fresh output folder. Example for the December capture sessions in PowerShell:

```powershell
$labels = @("$HOME/Downloads/VisionLab_etiketler_114.json", "$HOME/Downloads/VisionLab_konum_etiketler_39.json")
$folder = "benchmarks/results/lane/tape115/new_review"
python -m benchmarks.lane.learning.tape_dataset prepare $folder --labels $labels --train 20261209 --val 20261208
```

The two evaluation JSON files must have disjoint video hashes and contain the trusted original video
stems and SHA-256 values under `frames[].video` and `frames[].sha`.
The tool excludes those files, matching hashes under other names and
other captures from their days. Only selected days with a matching
`field_YYYYMMDD_*.avi` and a complete, duration-limited `summary.json`
are eligible. The default root is `benchmarks/results/lane`. Set
`--root` to the same video tree for preparation and export.

`manifest.json` records exclusions, relative source paths, UTC recording days,
zero-based indices, video and pixel hashes, image dimensions and split.
Lighting conditions are recorded through the original folder names.
Confirm any uncertain conditions against capture notes. Hashes identify
exact copies. Keep re-encoded, clipped and relabeled evaluation footage
outside the input pool. Group all related takes together when adding days.

## Annotate and export

Open the generated `review.html` alongside its `images` folder.
Select the left or right tape in image coordinates, click vertices in
perimeter order and drag to correct. Include the visible tape footprint
and any connected tape patch. Exclude floor joints, shadows, reflections
and the blue/white measurement markers. Do not infer invisible boundaries.
Reject ambiguous, truncated or occluded examples in this two-strip pilot.

Approve each usable frame or reject it. Save with **JSON indir** before
closing. To resume, replace the annotations argument with the saved file
and regenerate the page. Export uses the JSON directly.

```powershell
$review = "$HOME/Downloads/VisionLab_bant_etiketleri.json"
python -m benchmarks.lane.learning.tape_dataset review $folder --annotations $review
python -m benchmarks.lane.learning.tape_dataset export $folder --annotations $review --labels $labels --output "$folder/black_line.zip"
```

Keep the original `manifest.json` in the folder. Export rechecks source
selection, pixel hashes, split membership against the original manifest, polygon
geometry and nonempty splits. Pending reviews block export. An existing
archive is never overwritten. Each PNG under `images/{train,val}` has a
corresponding TXT under `labels/{train,val}`, with two rows of normalized
polygon vertices. The ZIP includes `data.yaml`. Preserve the reviewed
JSON locally to reproduce the labels.

## How to use this pilot

The first split separates recording days, but the camera, tape geometry
and floor are nearly identical across both days. Lighting and headlamp
state can also correlate with the split. Use this small batch to check
the annotation and training pipeline. It cannot establish generalization
or isolate the effect of lighting. Collect new, independently repositioned
sessions across yaw, lateral shifts and lighting on both sides of the split
before drawing conclusions. Never use evaluation recordings for tuning.

Run the focused tests with
`python -m unittest benchmarks.lane.tests.test_tape_dataset`.
