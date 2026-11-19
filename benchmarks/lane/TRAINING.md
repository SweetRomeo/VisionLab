# Learned lane-detector pilot

This is the preparation stage for a learned comparison to VisionLab's existing
geometric lane detector. No training job, trained checkpoint or AI HAT validation
is included in this change. Keep the geometric baseline and its tests intact.

## First action: inventory the actual machine and data

Run from the VisionLab root in the Python environment you intend to inspect:

```powershell
python -m benchmarks.lane.training_preflight --probe-torch
```

The command requires only the Python standard library. It does not install
PyTorch, download weights or data, change the dataset, or start GPU training.
The optional PyTorch check runs in a subprocess with a 30-second timeout. It
reports missing/incompatible PyTorch without changing the environment.
`nvidia-smi` detection and PyTorch CUDA availability are separate results.

When the CULane root is known, substitute its actual location below:

```powershell
python -m benchmarks.lane.training_preflight --probe-torch --data-root "D:\datasets\CULane"
```

The root should contain `list/train_gt.txt`, `list/val.txt` (or `val_gt.txt`) and
`list/test.txt`, plus the images, raw `.lines.txt` annotations and the training
segmentation masks referenced by the lists. The mask paths are taken from the
training list rather than guessed. A folder of 30 test images alone is not a
training dataset.

The audit reads every list entry, records list SHA-256 values, reports duplicate
image paths and cross-split overlap, and checks the first 20 valid rows of each
split for image/annotation/mask existence. To check file presence for all rows:

```powershell
python -m benchmarks.lane.training_preflight --data-root "D:\datasets\CULane" --check-all-files
```

Interpretation:

- `training_status: not_started` always means no training was launched.
- `passed_checked_items` describes only the reported list/file-presence checks.
  It does not mean the model can train or that the data are sufficient.
- `all_rows_file_checked: false` means presence checks were limited to a sample.
- Image decoding, label geometry, cache contents and duplicate image content
  remain unchecked. Empty annotation files can represent valid no-lane frames.
- Shared sequence directories are reported even when image filenames differ.
  Investigate these before designing a custom split; distinct filenames do not
  establish independence of adjacent video frames. Keep an official benchmark
  protocol identifiable rather than silently substituting a different split.
- An explicitly requested dataset audit exits nonzero for list/file problems.
  Inventory-only collection can exit zero without a GPU or PyTorch. Read the
  report; exit zero is not permission to launch a training job.

If saving JSON, use a location under the existing ignored `benchmarks/results/`
directory. Keep datasets, checkpoints and external model repositories outside
the VisionLab checkout. Do not commit CULane image copies to the repository.

## Initial candidate and decisions still needed

Candidate: UFLD v2, initially considering the ResNet-18 CULane configuration.
The authors provide pretrained weights and training code. This is a candidate,
not an assertion of deployment compatibility or a final thesis scope decision.
Inspected upstream revision:
`c903880678454dfd9b55a63022368db05c00bc6d`.

Before choosing package versions or starting a long run, record:

1. GPU model and VRAM, driver, OS and Python version; then select and verify an
   isolated Linux/CUDA training environment. The inspected upstream loader uses
   NVIDIA DALI and a custom CUDA interpolation extension. Its native Windows
   training path has not been validated here. Do not copy its historical package
   installation commands into the existing VisionLab environment blindly.
2. Actual dataset coverage and annotation availability. Establish a validation
   split for checkpoint selection and keep the final test split out of tuning.
   The inspected CULane training loop calls test-split evaluation each epoch:
   adapt and verify validation/checkpoint selection before a scientific run.
3. Whether the experiment is pretrained evaluation, further adaptation of the
   complete lane detector, or backbone initialization. The inspected upstream
   `--finetune` path filters the checkpoint to backbone keys: it does not restore
   the complete trained lane head. Verify the intended loading behavior.
4. Whether Hailo deployment is mandatory for this experiment. Hailo's lane
   example lists `ufld_v2_tu` (TuSimple), including Hailo-8 support. This does not
   establish compatibility of arbitrary CULane checkpoints, configurations or
   custom retraining. Verify export, quantization, compilation, output decoding
   and device inference for the exact selected variant before a long run if
   HAT deployment is a required outcome.

The upstream cache preparation also uses the removed `np.float` alias; its
compatibility with the selected NumPy environment needs to be addressed and
tested. This preparation change does not patch or vendor upstream code.

## Order of work after inventory

1. Freeze the thesis comparison and dataset/split protocol.
2. Verify a pretrained model's outputs on a small, labelled sample.
3. Prepare the chosen training environment and exact checkpoint loader.
4. Run a bounded forward/backward/checkpoint smoke test and measure memory and
   time. Only then estimate the duration and launch a longer training pilot.
5. Freeze weights and geometric-detector settings for the held-out enhancement
   comparison. Use the same source images and compatible target-lane definitions.
6. Evaluate on the hangar recordings separately. Black tape on a bright floor
   and painted road markings are different domains; label the actual target lane
   and keep calibration/adaptation sessions separate from held-out sessions.

The AI HAT is an inference target, not the training GPU. Its physical validation
remains tracked separately in issue #84. No paid compute is provisioned here.

## Targeted checks

```powershell
python -m unittest discover -s benchmarks/lane/tests -p test_training_preflight.py -v
```

These tests cover inventory failure reporting and dataset-list checks using
temporary synthetic file trees. They do not test real CUDA, model training,
image contents or the full VisionLab suite.

## Primary references

- [UFLD v2 authors' repository](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2)
- [Inspected installation guide](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2/blob/c903880678454dfd9b55a63022368db05c00bc6d/INSTALL.md)
- [Inspected training loop](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2/blob/c903880678454dfd9b55a63022368db05c00bc6d/train.py)
- [Inspected annotation-cache script](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2/blob/c903880678454dfd9b55a63022368db05c00bc6d/scripts/cache_culane_ponits.py)
- [CULane dataset and annotation description](https://xingangpan.github.io/projects/CULane.html)
- [Hailo lane-detection example](https://github.com/hailo-ai/hailo-apps/blob/main/hailo_apps/python/standalone_apps/lane_detection/README.md)
