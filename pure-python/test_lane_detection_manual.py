import cv2
import numpy as np

from lane_detection import LaneDetector


def create_test_road() -> np.ndarray:
    frame = np.zeros(
        (720, 1280, 3),
        dtype=np.uint8,
    )

    # Sol şerit
    cv2.line(
        frame,
        (250, 719),
        (540, 430),
        (255, 255, 255),
        12,
    )

    # Sağ şerit
    cv2.line(
        frame,
        (1030, 719),
        (740, 430),
        (255, 255, 255),
        12,
    )

    return frame


def main() -> None:
    detector = LaneDetector()

    frame = create_test_road()

    result = detector.detect(frame)

    print(f"Success: {result.success}")
    print(f"Left lane: {result.left_lane}")
    print(f"Right lane: {result.right_lane}")

    cv2.imwrite(
        "lane_test_input.png",
        frame,
    )

    cv2.imwrite(
        "lane_test_edges.png",
        result.edge_frame,
    )

    cv2.imwrite(
        "lane_test_roi.png",
        result.roi_edge_frame,
    )

    cv2.imwrite(
        "lane_test_output.png",
        result.output_frame,
    )


if __name__ == "__main__":
    main()