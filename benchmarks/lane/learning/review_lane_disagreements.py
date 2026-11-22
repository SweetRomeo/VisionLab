"""Build an offline review of V2 pair availability changes on CULane validation frames."""

import argparse
import base64
from html import escape
import json
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

import cv2

from tools.image_enhancement_api.enhancement_adapter import ProcessingParameters, enhance_frame


DEFAULT_REPORT = Path("benchmarks/results/lane/learning/detector_comparison.json")
DATASET_ROOT = Path("benchmarks/data/lane_dataset")
MODES = ("original", "clahe")
TITLES = {"original": "Original", "clahe": "CLAHE"}

STYLE = """
body { font: 16px/1.45 system-ui, sans-serif; color: #192328; background: #faf9f6;
       margin: 2rem auto; padding: 0 1rem; max-width: 1380px; }
h1, h2, h3, p { margin: .5rem 0; }
h2 { padding-top: 1.5rem; }
h3 { font: 600 1rem monospace; overflow-wrap: anywhere; }
article { padding: 1rem 0; border-top: 1px solid #aeb8b7; }
.panels { display: grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap: 1rem; }
figure { margin: 0; min-width: 0; }
svg { width: 100%; height: auto; display: block; background: #23282c; }
figcaption { margin-top: .4rem; }
label { margin-right: 1rem; }
.reference { stroke: #55ff94; stroke-width: 4; }
.v2 { stroke: #ffad38; stroke-width: 2.5; stroke-dasharray: 9 4; }
.tiny_unet { stroke: #47dfff; stroke-width: 2.5; stroke-dasharray: 2 4; }
#reference:not(:checked) ~ main .reference,
#v2:not(:checked) ~ main .v2,
#tiny_unet:not(:checked) ~ main .tiny_unet { display: none; }
@media (max-width: 760px) { .panels { grid-template-columns: 1fr; } }
"""


def select_cases(frames):
    groups = {mode: [] for mode in MODES}
    for frame in frames:
        if not frame["reference"]["found"]:
            continue
        original = frame["original"]["v2"]["found"]
        clahe = frame["clahe"]["v2"]["found"]
        if original != clahe:
            groups["original" if original else "clahe"].append(frame)
    for mode, cases in groups.items():
        cases.sort(key=lambda f: (-f[mode]["v2"]["position_error_px"], f["path"]))
    return groups


def boundary_lines(pair, layer):
    lines = []
    for side in ("left", "right"):
        line = pair[side]
        if line is not None:
            attrs = " ".join(f'{k}="{int(line[k])}"' for k in ("x1", "y1", "x2", "y2"))
            lines.append(f'<line {attrs}><title>{layer} {side}</title></line>')
    return f'<g class="{layer}">' + "".join(lines) + "</g>"


def describe(result):
    if not result["found"]:
        return escape(result["status"].replace("_", " "))
    return f'{result["position_error_px"]:.2f} px / {result["angle_error_deg"]:.2f}°'


def panel(frame, mode, pixels):
    ok, encoded = cv2.imencode(".png", pixels)
    if not ok:
        raise RuntimeError(f'Could not encode {frame["path"]}')
    data = base64.b64encode(encoded).decode("ascii")
    h, w = pixels.shape[:2]
    layers = [
        boundary_lines(frame["reference"], "reference"),
        boundary_lines(frame[mode]["v2"], "v2"),
        boundary_lines(frame[mode]["tiny_unet"], "tiny_unet"),
    ]
    return (
        f'<figure><strong>{TITLES[mode]}</strong><svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {w} {h}" role="img" aria-label="{TITLES[mode]} lane boundaries">'
        f'<image href="data:image/png;base64,{data}" width="{w}" height="{h}"/>'
        + "".join(layers) + "</svg><figcaption>"
        + f'V2 · {describe(frame[mode]["v2"])}<br>'
        + f'Tiny U-Net · {describe(frame[mode]["tiny_unet"])}</figcaption></figure>'
    )


def build_review(report, root):
    config = report["config"]
    if config["split"] != "list/val_gt.txt":
        raise ValueError("This review uses the CULane validation split.")
    groups = select_cases(report["frames"])
    parameters = ProcessingParameters(**config["enhancement"])
    width, height = config["width"], config["height"]
    eligible = sum(frame["reference"]["found"] for frame in report["frames"])
    parts = [
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>V2 boundary disagreements</title>',
        f'<style>{STYLE}</style><body><h1>V2 boundary disagreements</h1>',
        f'<p>{eligible} evaluable frames from {len(report["frames"])} validation images. '
        f'V2 found a pair only with CLAHE on {len(groups["clahe"])} and only with '
        f'Original on {len(groups["original"])}.</p>',
        '<p>Position and angle errors use the fitted reference pair. '
        'Each group is ordered by decreasing V2 position error.</p>',
    ]
    for layer, label, checked in (
        ("reference", "Reference · green solid", True),
        ("v2", "V2 · orange dashed", True),
        ("tiny_unet", "Tiny U-Net · cyan dotted", False),
    ):
        parts.append(f'<input type="checkbox" id="{layer}"{" checked" if checked else ""}>'
                     f'<label for="{layer}">{label}</label>')
    parts.append('<main><nav><a href="#clahe-only">CLAHE only</a> · '
                 '<a href="#original-only">Original only</a></nav>')
    for mode in ("clahe", "original"):
        cases = groups[mode]
        parts.append(f'<section id="{mode}-only"><h2>{TITLES[mode]} only ({len(cases)})</h2>')
        if cases:
            error = median(f[mode]["v2"]["position_error_px"] for f in cases)
            learned_counts = [sum(f[m]["tiny_unet"]["found"] for f in cases) for m in MODES]
            parts.append(f'<p>Median V2 position error {error:.2f} px. Tiny U-Net returned '
                         f'pairs on {learned_counts[0]} Original and {learned_counts[1]} '
                         'CLAHE inputs in this group.</p>')
        for frame in cases:
            path = root / frame["path"]
            if not path.resolve().is_relative_to(root.resolve()):
                raise ValueError("Image path is outside the dataset root.")
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(f"Cannot read validation image: {path}")
            resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            parts.append(f'<article><h3>{escape(frame["path"])}</h3><div class="panels">')
            for input_mode in MODES:
                pixels = enhance_frame(resized, input_mode, parameters)
                parts.append(panel(frame, input_mode, pixels))
            parts.append('</div></article>')
        parts.append('</section>')
    parts.append('</main></body></html>')
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.report.with_name(args.report.stem + "_v2_review.html")
    if output.suffix.lower() != ".html":
        parser.error("Choose an .html output file.")
    report = json.loads(args.report.read_text(encoding="utf-8"))
    page = build_review(report, args.dataset_root)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False)
    temp_path = Path(temp.name)
    try:
        with temp:
            temp.write(page)
        temp_path.replace(output)
    finally:
        temp_path.unlink(missing_ok=True)
    print(output.resolve())


if __name__ == "__main__":
    main()
