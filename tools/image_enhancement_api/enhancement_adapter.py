
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PURE_PYTHON = PROJECT_ROOT / "pure-python"

if str(PURE_PYTHON) not in sys.path:
    sys.path.insert(0, str(PURE_PYTHON))

from image_process import (  # noqa: E402
    ImageProcess,
    ProcessingAlgorithm,
    ProcessingParameters,
)


ALGORITHMS = {
    "original": ProcessingAlgorithm.ORIGINAL,
    "gamma": ProcessingAlgorithm.GAMMA,
    "histogram": ProcessingAlgorithm.HISTOGRAM,
    "clahe": ProcessingAlgorithm.CLAHE,
}


def enhance_frame(
    frame_bgr: np.ndarray,
    algorithm: str,
    parameters: ProcessingParameters | None = None,
) -> np.ndarray:
    """
    Apply an existing VisionLab enhancement algorithm.

    Input:  BGR uint8 image
    Output: BGR uint8 image
    """
    key = algorithm.lower().strip()

    if key not in ALGORITHMS:
        raise ValueError(
            f"Unsupported algorithm: {algorithm}"
        )

    if parameters is None:
        parameters = ProcessingParameters()

    processor = ImageProcess()

    return processor.process(
        frame_bgr,
        ALGORITHMS[key],
        parameters,
    )
