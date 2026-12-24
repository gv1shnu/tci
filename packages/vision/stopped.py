"""Find objects that come to rest in the scene, without needing to recognise them.

Object detectors miss crashed, dark or distant vehicles, and those are often the cause
of a jam. This module compares short-term median images of the road instead. Moving
traffic disappears from a median image, so anything that appears and stays is an
object that has stopped.
"""

from dataclasses import dataclass

import cv2
import numpy as np

WORK_WIDTH = 480
CHUNK_SECONDS = 5.0


@dataclass
class StoppedObject:
    bbox: tuple[float, float, float, float]  # full-resolution pixels
    start: float
    end: float


class StoppedObjectFinder:
    def __init__(self, settle_seconds: float = 30.0, contrast: float = 7.0) -> None:
        self.settle = max(2, round(settle_seconds / CHUNK_SECONDS))
        self.contrast = contrast
        self.scale = 1.0
        self.pending: list[np.ndarray] = []
        self.chunk_start = 0.0
        self.last = 0.0
        self.images: list[np.ndarray] = []
        self.times: list[tuple[float, float]] = []

    def add(self, frame: np.ndarray, timestamp: float) -> None:
        if self.pending and timestamp - self.chunk_start >= CHUNK_SECONDS:
            self._close()
        if not self.pending:
            self.chunk_start = timestamp
        self.scale = max(1.0, frame.shape[1] / WORK_WIDTH)
        size = (round(frame.shape[1] / self.scale), round(frame.shape[0] / self.scale))
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        self.pending.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        self.last = timestamp

    def _close(self) -> None:
        median = np.median(np.stack(self.pending), axis=0).astype(np.float32)
        # Removing the local average cancels slow lighting changes such as dusk; a wide one leaves no halo.
        self.images.append(median - cv2.GaussianBlur(median, (0, 0), 60))
        self.times.append((self.chunk_start, self.last))
        self.pending = []

    def find(self) -> list[StoppedObject]:
        if len(self.pending) > 2:
            self._close()
        found: list[StoppedObject] = []
        n = len(self.images)
        for k in range(2, n - self.settle + 1):
            after = np.stack(self.images[k : k + self.settle])
            before = np.stack(self.images[max(0, k - 4) : k])
            settled, empty = np.median(after, axis=0), np.median(before, axis=0)
            steady = np.max(np.abs(after - settled), axis=0) < self.contrast
            # The pixel must have just changed: it already differed in this chunk but not
            # in the one before it.
            fresh = np.abs(self.images[k - 1] - settled) > self.contrast * 0.6
            changed = np.abs(settled - empty) > self.contrast
            mask = (steady & changed & fresh).astype(np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
            for i in range(1, count):
                x, y, w, h, area = stats[i]
                if area < 24 or w < 5 or h < 4 or w * h > 0.15 * mask.size or area < 0.25 * w * h:
                    continue
                blob = labels == i
                if not self._is_object(blob, settled, empty):
                    continue
                # Keep the object itself, not the faint halo around a very bright or dark one.
                difference = np.abs(settled - empty)
                core = blob & (difference > 0.4 * np.percentile(difference[blob], 95))
                ys, xs = np.nonzero(core)
                x, y = xs.min(), ys.min()
                w, h = xs.max() - x + 1, ys.max() - y + 1
                blob = core
                start = self._arrives(blob, np.median(after[self.settle // 2 :], axis=0), empty, k)
                end = self._leaves(blob, settled, k + self.settle)
                s = self.scale
                found.append(
                    StoppedObject(
                        (float(x * s), float(y * s), float((x + w) * s), float((y + h) * s)),
                        start,
                        end,
                    )
                )
        return self._distinct(found)

    @staticmethod
    def _is_object(blob: np.ndarray, settled: np.ndarray, empty: np.ndarray) -> bool:
        """An arriving object adds edges around itself; one that left removes them."""
        shape = blob.astype(np.uint8)
        ring = cv2.dilate(shape, np.ones((5, 5), np.uint8)) - cv2.erode(
            shape, np.ones((3, 3), np.uint8)
        )
        inside = ring.astype(bool)

        def edges(image: np.ndarray) -> float:
            gx = cv2.Sobel(image, cv2.CV_32F, 1, 0)
            gy = cv2.Sobel(image, cv2.CV_32F, 0, 1)
            return float(np.mean(cv2.magnitude(gx, gy)[inside]))

        return edges(settled) > 1.3 * edges(empty)

    def _arrives(self, blob: np.ndarray, settled: np.ndarray, empty: np.ndarray, k: int) -> float:
        """When the spot first looks more like the resting object than like the empty road.

        A faint object at night passes the change test some seconds before it is there.
        """
        for j in range(k, k + self.settle):
            now = self.images[j][blob]
            if np.mean(np.abs(now - settled[blob])) < np.mean(np.abs(now - empty[blob])):
                return self.times[j][0]
        return self.times[k][0]

    def _leaves(self, blob: np.ndarray, settled: np.ndarray, k: int) -> float:
        gone = 0
        for j in range(k, len(self.images)):
            difference = float(np.mean(np.abs(self.images[j] - settled)[blob]))
            gone = gone + 1 if difference > self.contrast else 0
            if gone >= 2:
                return self.times[j - 1][0]
        return self.times[-1][1]

    @staticmethod
    def _distinct(found: list[StoppedObject]) -> list[StoppedObject]:
        """Merge pieces of the same object that settled in neighbouring chunks."""
        kept: list[StoppedObject] = []
        for item in sorted(
            found, key=lambda f: (f.start, -(f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        ):
            for other in kept:
                a, b = item.bbox, other.bbox
                gap_x = max(a[0], b[0]) - min(a[2], b[2])
                gap_y = max(a[1], b[1]) - min(a[3], b[3])
                near = 0.15 * max(b[2] - b[0], b[3] - b[1])
                if gap_x <= near and gap_y <= near and item.start - other.start <= 15:
                    other.bbox = (
                        min(a[0], b[0]),
                        min(a[1], b[1]),
                        max(a[2], b[2]),
                        max(a[3], b[3]),
                    )
                    other.end = max(other.end, item.end)
                    break
            else:
                kept.append(item)
        return kept
