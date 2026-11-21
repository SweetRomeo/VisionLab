
import cv2
import numpy as np

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

from tools.image_enhancement_api.enhancement_adapter import (
    enhance_frame,
)


app = FastAPI(title="VisionLab Image Enhancement API")

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000

ALGORITHMS = {
    "ORIGINAL": "original",
    "GAMMA": "gamma",
    "HIST_EQ": "histogram",
    "CLAHE": "clahe",
}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/enhance")
async def enhance(
    image: UploadFile = File(...),
    algorithm: str = Form(...),
):
    algorithm_key = algorithm.strip().upper()

    if algorithm_key not in ALGORITHMS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported algorithm: {algorithm}",
        )

    if image.content_type not in ("image/png", "image/jpeg"):
        raise HTTPException(
            status_code=415,
            detail="Only PNG and JPEG are supported.",
        )

    try:
        raw = await image.read(MAX_UPLOAD_BYTES + 1)
    finally:
        await image.close()

    if not raw:
        raise HTTPException(
            status_code=400,
            detail="Image cannot be empty.",
        )

    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds 5 MB.",
        )

    try:
        input_array = np.frombuffer(raw, dtype=np.uint8)

        frame_bgr = cv2.imdecode(
            input_array,
            cv2.IMREAD_COLOR,
        )
    except cv2.error:
        frame_bgr = None

    if frame_bgr is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid image data.",
        )

    height, width = frame_bgr.shape[:2]

    if height * width > MAX_IMAGE_PIXELS:
        raise HTTPException(
            status_code=413,
            detail="Image dimensions are too large.",
        )

    enhanced_bgr = enhance_frame(
        frame_bgr,
        ALGORITHMS[algorithm_key],
    )

    success, encoded = cv2.imencode(
        ".png",
        enhanced_bgr,
    )

    if not success:
        raise HTTPException(
            status_code=500,
            detail="PNG encoding failed.",
        )

    return Response(
        content=encoded.tobytes(),
        media_type="image/png",
    )
