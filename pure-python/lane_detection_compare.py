"""Aynı referans ve ayarlarla tek hedef şerit için Original / CLAHE testi.

Bu dosyayı lane_detection.py ile aynı klasöre koyun:
    python lane_detection_compare.py
    python lane_detection_compare.py --image "C:\\resimler\\yol.jpg"
    python lane_detection_compare.py --detector-config lane_roi_road_02.json
    python lane_detection_compare.py --image yol.jpg --anchor-x 0.75

CLAHE: LAB renk uzayının L kanalı, clipLimit=4.0, tileGridSize=(8, 8).
Bu, açıkça tanımlanmış bir test yöntemidir; projedeki başka bir CLAHE
uygulamasıyla aynı olduğu varsayılmaz. İki sınırın bulunması doğruluk
ölçümü değildir; çizgilerin aynı hedef şeride oturduğunu görsel kontrol edin.
--detector-config bir JSON nesnesiyle LaneDetectionParameters değerlerini
değiştirir. Ayarlar Original ve CLAHE için aynıdır. Görüntüye göre kalibre
edilen ROI ile yapılan test, sabit ayarlı testten ayrı değerlendirilmelidir.
--anchor-x, ROI alt satırında seçilecek şeridin içindeki yatay referanstır
(0..1). Kamera için kalibre edilmelidir; yolun ortasındaki çizginin üstünde
olması belirsiz sonuç üretir. Varsayılan 0.5, görüntünün yatay merkezidir.
"""

import argparse
from dataclasses import asdict, fields, replace
from datetime import datetime
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from lane_detection import LaneDetector, LaneDetectionParameters


def choose_image() -> Path:
    """Windows'ta dosya seçici; Tk yoksa terminalden dosya yolu."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
    except (ImportError, RuntimeError) as exc:
        print(f"Dosya seçici açılamadı: {exc}")
        selected = input("Yol görüntüsünün tam dosya yolu: ").strip().strip('"')
    except Exception as exc:
        # Örneğin grafik ekranı olmayan bilgisayarda TclError.
        print(f"Dosya seçici açılamadı: {exc}")
        selected = input("Yol görüntüsünün tam dosya yolu: ").strip().strip('"')
    else:
        try:
            root.withdraw()
            selected = filedialog.askopenfilename(
                title="Şerit testi için orijinal yol görüntüsünü seç",
                filetypes=[
                    ("Görüntüler", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                    ("Tüm dosyalar", "*.*"),
                ],
            )
        finally:
            root.destroy()
    if not selected:
        raise ValueError("Görüntü seçilmedi; test yapılmadı.")
    return Path(selected).expanduser().resolve()


def read_image(path: Path) -> np.ndarray:
    # imdecode + fromfile, Windows'ta Türkçe dosya adlarını da destekler.
    encoded = np.fromfile(path, dtype=np.uint8)
    if encoded.size == 0:
        raise ValueError(f"Görüntü dosyası boş: {path}")
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Görüntü okunamadı: {path}")
    return frame


def save_png(path: Path, frame: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".png", frame)
    if not ok:
        raise OSError(f"PNG oluşturulamadı: {path}")
    encoded.tofile(path)


def apply_clahe(frame: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    enhanced_lab = cv2.merge((clahe.apply(lightness), a, b))
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)


def comparison(left: np.ndarray, right: np.ndarray,
               left_label: str, right_label: str) -> np.ndarray:
    panels = []
    for frame, label in ((left, left_label), (right, right_label)):
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        header = np.zeros((44, frame.shape[1], 3), dtype=np.uint8)
        cv2.putText(header, label, (10, 29), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(np.vstack((header, frame)))
    return np.hstack(panels)


def describe_result(result) -> dict:
    return {
        "target_lane_found": bool(result.success),
        "status": result.status,
        "left_boundary": asdict(result.left_lane) if result.left_lane else None,
        "right_boundary": asdict(result.right_lane) if result.right_lane else None,
    }


def load_detector_parameters(path: Path | None) -> LaneDetectionParameters:
    if path is None:
        return LaneDetectionParameters()
    overrides = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(overrides, dict):
        raise ValueError("Dedektör ayar dosyası bir JSON nesnesi olmalı.")
    allowed = {field.name for field in fields(LaneDetectionParameters)}
    unknown = overrides.keys() - allowed
    if unknown:
        raise ValueError("Bilinmeyen dedektör ayarı: " + ", ".join(sorted(unknown)))
    return LaneDetectionParameters(**overrides)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Orijinal yol görüntüsü")
    parser.add_argument("--no-window", action="store_true",
                        help="Sonuçları kaydet, karşılaştırma penceresini açma")
    parser.add_argument("--detector-config", type=Path,
                        help="İki yönteme de uygulanacak dedektör ayarları (JSON)")
    parser.add_argument("--anchor-x", type=float,
                        help="Hedef şeridin içindeki yatay referans (0..1)")
    args = parser.parse_args()

    config_path = args.detector_config.expanduser().resolve() if args.detector_config else None
    parameters = load_detector_parameters(config_path)
    if args.anchor_x is not None:
        parameters = replace(parameters, ego_anchor_x_ratio=args.anchor_x)
    detector = LaneDetector(parameters)
    image_path = args.image.expanduser().resolve() if args.image else choose_image()
    original = read_image(image_path)
    enhanced = apply_clahe(original)
    original_result = detector.detect(original)
    enhanced_result = detector.detect(enhanced)

    # Her çalıştırma kendi klasörüne kaydedilir; önceki testler korunur.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = Path(__file__).resolve().parent / "lane_test_results" / timestamp
    output_dir.mkdir(parents=True, exist_ok=False)
    side_by_side = comparison(
        original_result.output_frame, enhanced_result.output_frame,
        "Original", "CLAHE (LAB L, clip=4, grid=8x8)",
    )
    images = {
        "original_detection.png": original_result.output_frame,
        "clahe_detection.png": enhanced_result.output_frame,
        "clahe_input.png": enhanced,
        "comparison.png": side_by_side,
        "edges.png": comparison(
            original_result.edge_frame, enhanced_result.edge_frame,
            "Original edges", "CLAHE edges",
        ),
        "roi_edges.png": comparison(
            original_result.roi_edge_frame, enhanced_result.roi_edge_frame,
            "Original ROI edges", "CLAHE ROI edges",
        ),
    }
    for filename, frame in images.items():
        save_png(output_dir / filename, frame)

    report = {
        "schema_version": 2,
        "detection_target": "single_lane_containing_anchor_at_roi_bottom",
        "source_image": str(image_path),
        "detector_config": str(config_path) if config_path else None,
        "frame_size": {"width": original.shape[1], "height": original.shape[0]},
        "clahe": {"channel": "LAB L", "clip_limit": 4.0, "tile_grid_size": [8, 8]},
        "lane_detector_parameters": asdict(detector.parameters),
        "original": describe_result(original_result),
        "clahe_result": describe_result(enhanced_result),
        "note": "Sol ve sağ sınır aynı tek şeride ait olmalı. Tespit, doğruluk ölçümü değildir. Kamera/şerit kalibrasyonu iki yöntemde aynıdır.",
    }
    (output_dir / "results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    for label, result in (("Original", original_result), ("CLAHE", enhanced_result)):
        print(f"{label}: sol={result.left_lane is not None}, "
              f"sağ={result.right_lane is not None}, hedef şerit={result.success}, "
              f"durum={result.status}")
    print(f"Sonuç klasörü: {output_dir}")
    print("comparison.png: Yeşil alan ve iki sınır aynı hedef şeride oturuyor mu?")

    if not args.no_window:
        scale = min(1.0, 1500 / side_by_side.shape[1], 850 / side_by_side.shape[0])
        preview = cv2.resize(side_by_side, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_AREA)
        try:
            cv2.imshow("Lane detection: Original / CLAHE - press any key to close", preview)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error:
            print("Pencere açılamadı; kaydedilen comparison.png dosyasını açabilirsiniz.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, cv2.error) as exc:
        print(f"Test tamamlanamadı: {exc}", file=sys.stderr)
        sys.exit(1)
