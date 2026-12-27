# Repeated lane replay on Jetson and Pi

Run from the same VisionLab revision on each board with NumPy, OpenCV, psutil
and PyTorch installed. Use a CUDA-enabled PyTorch build for the Jetson.
The Pi Hailo branch needs the Hailo Python runtime and a Tiny U-Net HEF
compiled from the same checkpoint. Keep private recordings and weights local.

## Check the Jetson

```bash
python3 -m benchmarks.lane.jetson_preflight
```

This checks the device model, imports and a CUDA convolution without opening
a camera. It queries the power mode if available and makes no settings changes.
Use `--allow-host` only for a desktop CUDA test. Confirm the board, power mode,
cooling and software versions before taking measurements. A successful check
does not test camera support or load the trained network.

## Prepare once

Decode and resize once on one machine. Video decoders and OpenCV builds can
produce different pixel values from the same AVI. Use explicit paths in
the desired order. Check that each recording is complete first.

```bash
python3 -m benchmarks.lane.frozen_replay off03.avi off05.avi on03.avi on05.avi \
  --samples 30 --output inputs
```

Transfer the same inputs directory, checkpoint and manual row labels to both
machines. Check the file hashes in manifest.json after copying. Each NPZ stores
uint8 BGR input, one-based frame numbers, source frame count, video SHA-256 and
the resized pixel digest. Labels are matched by video digest and frame number.
Use a fresh output directory when rebuilding the inputs.

## Run on the two boards

In Bash, define the same arguments on both machines. Substitute local paths.

```bash
args=(inputs/clip_*.npz --samples 30 --warmup 3 --repeats 5 --threads 4
      --checkpoint tiny_unet.pt --labels labels.json --recover-left-fit
      --skip-cpu-learned)

# Jetson
python3 -u -m benchmarks.lane.repeated_cpu_benchmark "${args[@]}" --cuda --output-dir jetson_runs

# Raspberry Pi
python3 -u -m benchmarks.lane.repeated_cpu_benchmark "${args[@]}" --hef tiny_unet.hef --output-dir pi_runs
```

Both commands keep V2 on CPU. Remove `--skip-cpu-learned` on **both** machines
to add CPU Tiny U-Net and adaptive hybrid. CUDA uses float32 for the network.
Hailo uses the compiled quantized model. Record this precision difference.
The benchmark times one frame at a time including normalization, transfers,
mask extraction, CPU fitting and any gamma retry. It synchronizes CUDA before
each method and at the end of each prediction. Frame loading, resizing,
camera capture and display are excluded. FPS describes replay throughput.
The process CPU metric excludes GPU utilization. Treat thermal zone 0 as
a board-specific sensor, checking its recorded type before interpretation.

## Compare

```bash
python3 -m benchmarks.lane.compare_replays pi/summary.json jetson/summary.json --output comparison.csv
```

The tool rejects incomplete or mismatched workloads including changed pixels,
label files, sampling, method families, geometry and repetition settings.
The first report is A and the second is B. The CSV contains per-clip means
and sample standard deviations across repetitions, including the mean of
per-repeat P95 values. Pair rate counts returned pairs. Use the individual
prediction CSVs and shared visible labelled detections for position errors.
Repeating a frame does not increase the number of independent labels.

For a later live-camera check, see the [Jetson camera pilot](../experiments/README.md#nvidia-jetson-preflight).
