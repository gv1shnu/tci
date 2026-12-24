import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple, Protocol

import numpy as np

from packages.shared.config import settings
from packages.shared.schemas import Observation
from packages.vision.enhance import brighten_if_dark

ROAD_USERS = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "traffic light",
    "stop sign",
}
VEHICLES = {"bicycle", "car", "motorcycle", "bus", "truck", "autorickshaw"}

# IISc UVH-26 class names mapped to the names used across the pipeline.
INDIAN_CLASSES = {
    "hatchback": "car",
    "sedan": "car",
    "suv": "car",
    "muv": "car",
    "van": "car",
    "bus": "bus",
    "mini-bus": "bus",
    "tempo-traveller": "bus",
    "truck": "truck",
    "lcv": "truck",
    "three-wheeler": "autorickshaw",
    "two-wheeler": "motorcycle",
    "bicycle": "bicycle",
}


class Detection(NamedTuple):
    name: str
    bbox: tuple[float, float, float, float]
    confidence: float


class DetectorTracker(Protocol):
    version: str

    def reset(self) -> None: ...
    def infer(self, frame: np.ndarray, timestamp: float, index: int) -> list[Observation]: ...


class YoloByteTrack:
    def __init__(self) -> None:
        from ultralytics import YOLO

        path = settings().model_path
        if not Path(path).is_file() and not settings().model_download_allowed:
            raise RuntimeError(
                "MODEL_MISSING: Run python scripts/download_models.py before starting the worker."
            )
        self.model = YOLO(path)
        self.version = (
            f"{Path(path).name}:sha256:{hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]}"
        )
        self.reset()

    def reset(self) -> None:
        if getattr(self.model, "predictor", None) is not None:
            self.model.predictor = None

    def infer(self, frame: np.ndarray, timestamp: float, index: int) -> list[Observation]:
        device = settings().device
        result = self.model.track(
            brighten_if_dark(frame),
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False,
            conf=0.15,
            imgsz=960,
            device=None if device == "auto" else device,
        )[0]
        boxes: Any = result.boxes
        if boxes is None or boxes.id is None:
            return []
        observations = []
        for bbox, cls, confidence, track_id in zip(
            boxes.xyxy.cpu().tolist(),
            boxes.cls.cpu().tolist(),
            boxes.conf.cpu().tolist(),
            boxes.id.cpu().tolist(),
            strict=True,
        ):
            name = result.names[int(cls)]
            if name in ROAD_USERS:
                observations.append(
                    Observation(
                        track_id=int(track_id),
                        object_type=name,
                        bbox=tuple(bbox),
                        confidence=confidence,
                        timestamp=timestamp,
                        frame_index=index,
                    )
                )
        return observations


def _overlap(a: Detection, b: Detection) -> tuple[float, float]:
    """Intersection over union, and the share of `a` that `b` covers."""
    width = min(a.bbox[2], b.bbox[2]) - max(a.bbox[0], b.bbox[0])
    height = min(a.bbox[3], b.bbox[3]) - max(a.bbox[1], b.bbox[1])
    if width <= 0 or height <= 0:
        return 0.0, 0.0
    shared = width * height
    area_a = (a.bbox[2] - a.bbox[0]) * (a.bbox[3] - a.bbox[1])
    area_b = (b.bbox[2] - b.bbox[0]) * (b.bbox[3] - b.bbox[1])
    return shared / (area_a + area_b - shared), shared / area_a


def merge_detections(general: list[Detection], indian: list[Detection]) -> list[Detection]:
    """Combine both detectors into one box per road user.

    The Indian model leads on vehicles. The general model fills in vehicles it
    missed and is the only source of people and animals. A person mostly inside a
    two-wheeler box is its rider, not a pedestrian, and is dropped.
    """
    merged: list[Detection] = []
    vehicles = [d for d in general if d.name in VEHICLES]
    for source in (indian, vehicles):
        for d in sorted(source, key=lambda d: d.confidence, reverse=True):
            if all(_overlap(d, kept)[0] < 0.5 for kept in merged):
                merged.append(d)
    two_wheelers = [d for d in merged if d.name in {"motorcycle", "bicycle"}]
    for d in general:
        if d.name in VEHICLES:
            continue
        if d.name == "person" and any(_overlap(d, w)[1] >= 0.5 for w in two_wheelers):
            continue
        merged.append(d)
    return merged


class PairedByteTrack:
    """General YOLO and the IISc Indian-traffic YOLO, merged before one ByteTrack pass."""

    def __init__(self) -> None:
        from ultralytics import YOLO

        self.general = YoloByteTrack()
        path = Path(settings().indian_model_path)
        self.indian = YOLO(str(path))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        self.version = f"{self.general.version}+{path.name}:sha256:{digest}"
        self.reset()

    def reset(self) -> None:
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import YAML, IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml

        self.tracker = BYTETracker(
            IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml")))
        )

    @staticmethod
    def _detect(model: Any, frame: np.ndarray, names: dict[str, str]) -> list[Detection]:
        device = settings().device
        result = model.predict(
            frame,
            verbose=False,
            conf=0.15,
            imgsz=960,
            device=None if device == "auto" else device,
        )[0]
        return [
            Detection(names[name], tuple(bbox), confidence)
            for bbox, cls, confidence in zip(
                result.boxes.xyxy.cpu().tolist(),
                result.boxes.cls.cpu().tolist(),
                result.boxes.conf.cpu().tolist(),
                strict=True,
            )
            if (name := result.names[int(cls)].lower()) in names
        ]

    def infer(self, frame: np.ndarray, timestamp: float, index: int) -> list[Observation]:
        from ultralytics.engine.results import Boxes

        frame = brighten_if_dark(frame)
        merged = merge_detections(
            self._detect(self.general.model, frame, {name: name for name in ROAD_USERS}),
            self._detect(self.indian, frame, INDIAN_CLASSES),
        )
        labels = sorted(ROAD_USERS | VEHICLES)
        rows = np.array(
            [[*d.bbox, d.confidence, labels.index(d.name)] for d in merged], dtype=np.float32
        ).reshape(-1, 6)
        tracks = self.tracker.update(Boxes(rows, frame.shape[:2]), frame)
        return [
            Observation(
                track_id=int(track[4]),
                object_type=labels[int(track[6])],
                bbox=(float(track[0]), float(track[1]), float(track[2]), float(track[3])),
                confidence=float(track[5]),
                timestamp=timestamp,
                frame_index=index,
            )
            for track in tracks
        ]


@lru_cache(maxsize=1)
def detector() -> DetectorTracker:
    if Path(settings().indian_model_path).is_file():
        return PairedByteTrack()
    return YoloByteTrack()
