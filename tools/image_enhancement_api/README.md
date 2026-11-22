# Image Enhancement API

A lightweight FastAPI service that exposes VisionLab's existing image enhancement algorithms through HTTP endpoints.

The service is used by the separate VisionLab-Web application to provide image enhancement previews.

## Supported Algorithms

| Algorithm | Description |
|---|---|
| `ORIGINAL` | Returns the original image without enhancement |
| `GAMMA` | Applies gamma correction |
| `HIST_EQ` | Applies histogram equalization |
| `CLAHE` | Applies Contrast Limited Adaptive Histogram Equalization |

All algorithms reuse the existing implementation in `pure-python/image_process.py`.

## Requirements

- Python 3.10+
- FastAPI
- Uvicorn
- python-multipart
- NumPy
- OpenCV Python

Install the required runtime packages:

```bash
python -m pip install fastapi uvicorn python-multipart numpy opencv-python
```

## Running the API

From the VisionLab repository root, run:

```bash
python -m uvicorn tools.image_enhancement_api.app:app --host 127.0.0.1 --port 8001
```

The API will be available at:

`http://127.0.0.1:8001`

Interactive API documentation:

`http://127.0.0.1:8001/docs`

## Endpoints

### GET /health

Checks whether the service is running.

Example response:

```json
{
  "status": "ok"
}
```

### POST /enhance

Processes an uploaded image using the selected algorithm.

**Request:** `multipart/form-data`

| Field | Type | Description |
|---|---|---|
| `image` | File | PNG or JPEG image |
| `algorithm` | String | `ORIGINAL`, `GAMMA`, `HIST_EQ`, or `CLAHE` |

**Response:** Enhanced image in PNG format (`image/png`).

Example request:

```bash
curl -X POST http://127.0.0.1:8001/enhance \
  -F "image=@input.jpg" \
  -F "algorithm=CLAHE" \
  --output enhanced.png
```

On Windows PowerShell, use `curl.exe` instead of `curl`.

## Input Validation

The API validates uploaded images and returns appropriate HTTP error responses.

- Supported formats: PNG and JPEG
- Maximum upload size: 5 MiB
- Maximum decoded image size: 16 million pixels
- Empty and corrupted images are rejected
- Unsupported algorithms are rejected

## Testing

Run the automated API tests from the VisionLab repository root:

```bash
python -m unittest discover -s tools/image_enhancement_api/tests -p "test_*.py" -v
```

The tests use FastAPI's TestClient and require its compatible HTTP client dependency.

The current test suite contains seven tests covering successful processing, supported algorithms, health checks, and invalid inputs.

## VisionLab-Web Integration

The VisionLab-Web Spring Boot backend forwards image enhancement requests to this service.

The default integration uses:

- Python FastAPI: `http://127.0.0.1:8001`
- Spring Boot: `http://localhost:8080`
- React frontend: communicates with Spring Boot through its API proxy

Related pull requests:

- [VisionLab PR #89 — Image Enhancement API](https://github.com/SweetRomeo/VisionLab/pull/89)
- [VisionLab-Web PR #12 — Image Enhancement Preview](https://github.com/SweetRomeo/VisionLab-Web/pull/12)

This service is independent of the Tiny U-Net lane detection implementation in VisionLab PR #88.