from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class CulaneBoundary:
    slope_x_per_y: float
    intercept_x: float
    point_count: int

    def x_at_y(
        self,
        y: float,
    ) -> float:
        return (
            self.slope_x_per_y * y
            + self.intercept_x
        )


@dataclass(frozen=True)
class CulaneTargetLane:
    left_boundary: CulaneBoundary | None
    right_boundary: CulaneBoundary | None
    status: str
    roi_top_y: int
    roi_bottom_y: int
    anchor_x: float

    @property
    def success(self) -> bool:
        return (
            self.left_boundary is not None
            and self.right_boundary is not None
        )


def parse_culane_annotation(
    annotation_path: Path,
) -> list[list[tuple[float, float]]]:
    if not annotation_path.is_file():
        raise FileNotFoundError(
            f"CULane annotation not found: "
            f"{annotation_path}"
        )

    polylines: list[
        list[tuple[float, float]]
    ] = []

    content = annotation_path.read_text(
        encoding="utf-8"
    )

    for line_number, raw_line in enumerate(
        content.splitlines(),
        start=1,
    ):
        stripped = raw_line.strip()

        if not stripped:
            continue

        tokens = stripped.split()

        if len(tokens) % 2 != 0:
            raise ValueError(
                "CULane annotation line contains "
                "an odd number of coordinates: "
                f"line {line_number}"
            )

        try:
            values = [
                float(token)
                for token in tokens
            ]
        except ValueError as error:
            raise ValueError(
                "CULane annotation contains "
                "a non-numeric coordinate: "
                f"line {line_number}"
            ) from error

        points: list[
            tuple[float, float]
        ] = []

        for index in range(
            0,
            len(values),
            2,
        ):
            x = values[index]
            y = values[index + 1]

            if not (
                np.isfinite(x)
                and np.isfinite(y)
            ):
                raise ValueError(
                    "CULane annotation contains "
                    "a non-finite coordinate: "
                    f"line {line_number}"
                )

            points.append(
                (x, y)
            )

        if len(points) >= 2:
            polylines.append(
                points
            )

    return polylines


def fit_boundary(
    points: list[tuple[float, float]],
    *,
    roi_top_y: int,
    roi_bottom_y: int,
) -> CulaneBoundary | None:
    roi_points = [
        (x, y)
        for x, y in points
        if (
            roi_top_y
            <= y
            <= roi_bottom_y
        )
    ]

    if len(roi_points) < 2:
        return None

    y_values = np.asarray(
        [
            point[1]
            for point in roi_points
        ],
        dtype=np.float64,
    )

    x_values = np.asarray(
        [
            point[0]
            for point in roi_points
        ],
        dtype=np.float64,
    )

    if np.unique(y_values).size < 2:
        return None

    design_matrix = np.column_stack(
        (
            y_values,
            np.ones_like(y_values),
        )
    )

    coefficients, _, _, _ = (
        np.linalg.lstsq(
            design_matrix,
            x_values,
            rcond=None,
        )
    )

    return CulaneBoundary(
        slope_x_per_y=float(
            coefficients[0]
        ),
        intercept_x=float(
            coefficients[1]
        ),
        point_count=len(
            roi_points
        ),
    )


def fit_culane_boundaries(
    polylines: list[
        list[tuple[float, float]]
    ],
    *,
    roi_top_y: int,
    roi_bottom_y: int,
) -> list[CulaneBoundary]:
    boundaries: list[
        CulaneBoundary
    ] = []

    for points in polylines:
        boundary = fit_boundary(
            points,
            roi_top_y=roi_top_y,
            roi_bottom_y=roi_bottom_y,
        )

        if boundary is not None:
            boundaries.append(
                boundary
            )

    return boundaries


def select_target_lane(
    boundaries: list[CulaneBoundary],
    *,
    image_width: int,
    roi_top_y: int,
    roi_bottom_y: int,
    ego_anchor_x_ratio: float = 0.5,
    anchor_clearance_ratio: float = 0.02,
    minimum_lane_width_ratio: float = 0.20,
    maximum_lane_width_ratio: float = 0.95,
) -> CulaneTargetLane:
    if image_width <= 0:
        raise ValueError(
            "image_width must be positive."
        )

    if not (
        0.0
        < ego_anchor_x_ratio
        < 1.0
    ):
        raise ValueError(
            "ego_anchor_x_ratio must be "
            "between 0 and 1."
        )

    if not (
        0.0
        <= anchor_clearance_ratio
        < 0.5
    ):
        raise ValueError(
            "anchor_clearance_ratio must be "
            "between 0 and 0.5."
        )

    if not (
        0.0
        < minimum_lane_width_ratio
        < maximum_lane_width_ratio
    ):
        raise ValueError(
            "Lane width ratios are invalid."
        )

    anchor_x = (
        image_width
        * ego_anchor_x_ratio
    )

    clearance = (
        image_width
        * anchor_clearance_ratio
    )

    if not boundaries:
        return CulaneTargetLane(
            left_boundary=None,
            right_boundary=None,
            status="no_supported_boundaries",
            roi_top_y=roi_top_y,
            roi_bottom_y=roi_bottom_y,
            anchor_x=anchor_x,
        )

    positions = [
        (
            boundary,
            boundary.x_at_y(
                roi_bottom_y
            ),
        )
        for boundary in boundaries
    ]

    if any(
        abs(x_position - anchor_x)
        <= clearance
        for _, x_position in positions
    ):
        return CulaneTargetLane(
            left_boundary=None,
            right_boundary=None,
            status="anchor_on_boundary",
            roi_top_y=roi_top_y,
            roi_bottom_y=roi_bottom_y,
            anchor_x=anchor_x,
        )

    left_candidates = [
        (
            boundary,
            x_position,
        )
        for boundary, x_position
        in positions
        if x_position
        < anchor_x - clearance
    ]

    right_candidates = [
        (
            boundary,
            x_position,
        )
        for boundary, x_position
        in positions
        if x_position
        > anchor_x + clearance
    ]

    if (
        not left_candidates
        or not right_candidates
    ):
        return CulaneTargetLane(
            left_boundary=None,
            right_boundary=None,
            status="missing_boundary",
            roi_top_y=roi_top_y,
            roi_bottom_y=roi_bottom_y,
            anchor_x=anchor_x,
        )

    left_boundary = max(
        left_candidates,
        key=lambda candidate: candidate[1],
    )[0]

    right_boundary = min(
        right_candidates,
        key=lambda candidate: candidate[1],
    )[0]

    left_bottom_x = (
        left_boundary.x_at_y(
            roi_bottom_y
        )
    )

    right_bottom_x = (
        right_boundary.x_at_y(
            roi_bottom_y
        )
    )

    left_top_x = (
        left_boundary.x_at_y(
            roi_top_y
        )
    )

    right_top_x = (
        right_boundary.x_at_y(
            roi_top_y
        )
    )

    bottom_width = (
        right_bottom_x
        - left_bottom_x
    )

    top_width = (
        right_top_x
        - left_top_x
    )

    lane_width_ratio = (
        bottom_width
        / image_width
    )

    if not (
        minimum_lane_width_ratio
        <= lane_width_ratio
        <= maximum_lane_width_ratio
    ):
        return CulaneTargetLane(
            left_boundary=None,
            right_boundary=None,
            status="lane_width_out_of_range",
            roi_top_y=roi_top_y,
            roi_bottom_y=roi_bottom_y,
            anchor_x=anchor_x,
        )

    if not (
        0.0
        < top_width
        < bottom_width
    ):
        return CulaneTargetLane(
            left_boundary=None,
            right_boundary=None,
            status="invalid_lane_geometry",
            roi_top_y=roi_top_y,
            roi_bottom_y=roi_bottom_y,
            anchor_x=anchor_x,
        )

    return CulaneTargetLane(
        left_boundary=left_boundary,
        right_boundary=right_boundary,
        status="detected",
        roi_top_y=roi_top_y,
        roi_bottom_y=roi_bottom_y,
        anchor_x=anchor_x,
    )


def load_culane_target_lane(
    annotation_path: Path,
    *,
    image_width: int,
    image_height: int,
    roi_top_y_ratio: float = 0.65,
    roi_bottom_y_ratio: float = 1.0,
    ego_anchor_x_ratio: float = 0.5,
    anchor_clearance_ratio: float = 0.02,
    minimum_lane_width_ratio: float = 0.20,
    maximum_lane_width_ratio: float = 0.95,
) -> CulaneTargetLane:
    if image_height <= 0:
        raise ValueError(
            "image_height must be positive."
        )

    roi_top_y = int(
        image_height
        * roi_top_y_ratio
    )

    roi_bottom_y = min(
        image_height - 1,
        int(
            image_height
            * roi_bottom_y_ratio
        ),
    )

    if roi_bottom_y <= roi_top_y:
        raise ValueError(
            "CULane ROI bottom must be "
            "below ROI top."
        )

    polylines = (
        parse_culane_annotation(
            annotation_path
        )
    )

    boundaries = (
        fit_culane_boundaries(
            polylines,
            roi_top_y=roi_top_y,
            roi_bottom_y=roi_bottom_y,
        )
    )

    return select_target_lane(
        boundaries,
        image_width=image_width,
        roi_top_y=roi_top_y,
        roi_bottom_y=roi_bottom_y,
        ego_anchor_x_ratio=(
            ego_anchor_x_ratio
        ),
        anchor_clearance_ratio=(
            anchor_clearance_ratio
        ),
        minimum_lane_width_ratio=(
            minimum_lane_width_ratio
        ),
        maximum_lane_width_ratio=(
            maximum_lane_width_ratio
        ),
    )