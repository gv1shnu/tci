import cv2
import numpy as np

from packages.shared.schemas import Observation

CAUSE_COLOUR = (40, 60, 240)  # BGR red


def subject_box(
    rows: list[Observation], timestamp: float, hold: float = 1.0
) -> tuple[float, float, float, float] | None:
    """The subject's box at any moment, blended between the two nearest sightings."""
    before = max(
        (o for o in rows if o.timestamp <= timestamp), key=lambda o: o.timestamp, default=None
    )
    after = min(
        (o for o in rows if o.timestamp > timestamp), key=lambda o: o.timestamp, default=None
    )
    if before is None or after is None:
        edge = before or after
        return edge.bbox if edge and abs(edge.timestamp - timestamp) <= hold else None
    span = after.timestamp - before.timestamp
    share = (timestamp - before.timestamp) / span
    x1, y1, x2, y2 = (a + (b - a) * share for a, b in zip(before.bbox, after.bbox, strict=True))
    return x1, y1, x2, y2


def draw_highlight(image: np.ndarray, box: tuple[float, float, float, float], label: str) -> None:
    x1, y1, x2, y2 = (int(v) for v in box)
    scale = max(0.5, image.shape[1] / 1600)
    thick = max(2, round(image.shape[1] / 400))
    cv2.rectangle(image, (x1, y1), (x2, y2), CAUSE_COLOUR, thick)
    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    left = max(0, min(x1, image.shape[1] - w - 8))
    bottom = y1 if y1 > h + 12 else min(image.shape[0], y2 + h + 12)
    cv2.rectangle(image, (left, bottom - h - 12), (left + w + 8, bottom), CAUSE_COLOUR, -1)
    cv2.putText(
        image,
        label,
        (left + 4, bottom - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 255, 255),
        2,
    )
