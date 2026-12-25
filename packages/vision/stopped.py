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
Box = tuple[float, float, float, float]


@dataclass
class StoppedObject:
    bbox: Box  # full-resolution pixels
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
        contrast = self._visible_contrast()
        for k in range(2, n - self.settle + 1):
            after = np.stack(self.images[k : k + self.settle])
            before = np.stack(self.images[max(0, k - 4) : k])
            settled, empty = np.median(after, axis=0), np.median(before, axis=0)
            steady = np.max(np.abs(after - settled), axis=0) < contrast
            # The pixel must have just changed: it already differed in this chunk but not
            # in the one before it.
            fresh = np.abs(self.images[k - 1] - settled) > contrast * 0.6
            changed = np.abs(settled - empty) > contrast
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
                end = self._leaves(blob, settled, empty, k + self.settle, contrast)
                s = self.scale
                found.append(
                    StoppedObject(
                        (float(x * s), float(y * s), float((x + w) * s), float((y + h) * s)),
                        start,
                        end,
                    )
                )
        return self._distinct(found)

    def standing(self, sightings: list[tuple[Box, float, float]]) -> list[StoppedObject]:
        """Which of these still boxes, each with its first and last sighting, were always there.

        A detector may notice a billboard or a parked vehicle only now and then. When the spot
        already looked the same as the video opened, nothing arrived there.
        """
        found = []
        opening = np.median(np.stack(self.images[:4]), axis=0) if self.images else None
        contrast = self._visible_contrast()
        for box, first, last in sightings:
            x1, y1, x2, y2 = (round(v / self.scale) for v in box)
            spot = np.s_[max(0, y1) : y2, max(0, x1) : x2]
            seen = [
                image[spot]
                for image, (start, end) in zip(self.images, self.times, strict=True)
                if start <= last and end >= first
            ]
            if opening is None or not seen or seen[0].size < 24:
                continue
            before, now = opening[spot], np.median(np.stack(seen), axis=0)
            if min(before.std(), now.std()) < 1e-6 or np.mean(np.abs(now - before)) > contrast:
                continue
            if np.corrcoef(before.ravel(), now.ravel())[0, 1] >= 0.8:
                found.append(StoppedObject(box, self.times[0][0], last))
        return found

    def _visible_contrast(self) -> float:
        """The smallest brightness change worth trusting, given how steady the picture is.

        An unlit vehicle at night differs from the road by only a few grey levels, but a
        dark scene is also steadier than a sunlit one.
        """
        if len(self.images) < 2:
            return self.contrast
        noise = np.median(
            [np.median(np.abs(b - a)) for a, b in zip(self.images, self.images[1:], strict=False)]
        )
        return float(np.clip(5.5 * noise, 0.45 * self.contrast, self.contrast))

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

    def _leaves(
        self, blob: np.ndarray, settled: np.ndarray, empty: np.ndarray, k: int, contrast: float
    ) -> float:
        # Something faint must change by a fair part of its own contrast to count as gone.
        limit = max(contrast, 0.7 * float(np.mean(np.abs(settled - empty)[blob])))
        gone = 0
        for j in range(k, len(self.images)):
            difference = float(np.mean(np.abs(self.images[j] - settled)[blob]))
            gone = gone + 1 if difference > limit else 0
            if gone >= 2:
                return self.times[j - 1][0]
        return self.times[-1][1]

    @staticmethod
    def _distinct(found: list[StoppedObject]) -> list[StoppedObject]:
        """Merge pieces of the same object that settled in neighbouring chunks.

        Vehicles in a queue stop one after another and nearly touch, so being close is not
        enough: a piece must overlap the object or continue it straight up or down.
        """
        kept: list[StoppedObject] = []
        for item in sorted(
            found, key=lambda f: (f.start, -(f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        ):
            for other in kept:
                a, b = item.bbox, other.bbox
                width = min(a[2], b[2]) - max(a[0], b[0])
                height = min(a[3], b[3]) - max(a[1], b[1])
                if width <= 0 or item.start - other.start > 15:
                    continue
                small_w = min(a[2] - a[0], b[2] - b[0])
                small_h = min(a[3] - a[1], b[3] - b[1])
                overlapping = height > 0 and width * height >= 0.3 * small_w * small_h
                near = 0.15 * max(b[2] - b[0], b[3] - b[1])
                stacked = height >= -near and width >= 0.7 * small_w
                together = item.start - other.start <= CHUNK_SECONDS
                # A far larger patch is a change of light around the object, not part of it.
                larger = (a[2] - a[0]) * (a[3] - a[1]) > 2 * (b[2] - b[0]) * (b[3] - b[1])
                if not larger and (overlapping or (stacked and together)):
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
