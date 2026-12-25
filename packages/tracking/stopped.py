"""Give every stopped road user one continuous track.

Trackers lose a stopped vehicle whenever something passes in front of it and then
number it again as a new vehicle. That resets its stopped timer and makes its box
blink. Here such pieces are joined, gaps are filled with the last known box, and
objects that no detector recognised are added as `unidentified`.
"""

from collections import defaultdict

import numpy as np

from packages.shared.schemas import Observation
from packages.vision.detector import VEHICLES
from packages.vision.stopped import StoppedObject

Box = tuple[float, float, float, float]
UNIDENTIFIED = "unidentified"
OVERLAP_SECONDS = 2.0
LEAVING_SECONDS = 25.0  # the finder may notice this late that an object has left


def _shared(a: Box, b: Box) -> tuple[float, float]:
    """Intersection over union, and intersection over the smaller box."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0, 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    shared = width * height
    return shared / (area_a + area_b - shared), shared / max(1e-6, min(area_a, area_b))


def _median_box(rows: list[Observation]) -> Box:
    x1, y1, x2, y2 = np.median([o.bbox for o in rows], axis=0)
    return float(x1), float(y1), float(x2), float(y2)


def still(rows: list[Observation]) -> bool:
    """Whether the box mostly stayed in one place, ignoring a few stray boxes."""
    box = _median_box(rows)
    return sum(_shared(box, o.bbox)[0] >= 0.6 for o in rows) >= 0.8 * len(rows)


def _resting_box(*choices: list[Observation]) -> Box | None:
    """The box of the first group of rows that stayed in place, if any did.

    A longer group comes first so that a last box that slipped onto a passing car
    is outvoted.
    """
    return next((_median_box(rows) for rows in choices if still(rows)), None)


def _same_place(rest: Box, head: list[Observation], box: Box) -> float:
    """How well a new track's first boxes fit where another vehicle was resting.

    A vehicle that reappears from behind another is first seen as a sliver of itself, so
    a box inside the resting place counts when the track soon grows to fill it.
    """
    share, inside = _shared(rest, box)
    settled = _resting_box(head)
    if share < 0.6 and inside >= 0.85 and settled:
        return _shared(rest, settled)[0]
    return share


def _objects_at(stopped: list[StoppedObject], box: Box, timestamp: float) -> list[StoppedObject]:
    return [
        s
        for s in stopped
        if s.start - 5 <= timestamp <= s.end + 5 and _shared(s.bbox, box)[0] >= 0.35
    ]


def _steady(rows: list[Observation], stopped: list[StoppedObject]) -> list[Observation]:
    """Undo moments when a passing vehicle pulled the box off an object that never moved.

    A stray box counts only while the finder shows that the object is still in its place.
    """
    for item in stopped:
        there = [
            i
            for i, o in enumerate(rows)
            if item.start - 5 <= o.timestamp <= item.end and _shared(item.bbox, o.bbox)[0] >= 0.35
        ]
        if len(there) < 10:
            continue
        place = _median_box([rows[i] for i in there])
        settled = [i for i in there if _shared(place, rows[i].bbox)[0] >= 0.6]
        if len(settled) < 10:
            continue
        first, last = settled[0], settled[-1]
        result = rows[:first]
        for o in rows[first:]:
            strayed = _shared(place, o.bbox)[0] < 0.6
            if strayed and o.timestamp <= rows[last].timestamp:
                o = o.model_copy(update={"bbox": place, "inferred": True})
            elif strayed and o.timestamp < item.end - LEAVING_SECONDS:
                continue
            result.append(o)
        rows = result
    return rows


def join_stopped_tracks(
    observations: list[Observation], stopped: list[StoppedObject], max_gap: float = 10.0
) -> list[Observation]:
    """Renumber the pieces of a stopped road user's track and fill the gaps between them.

    A gap up to `max_gap` is bridged when the box reappears in the same place. A longer
    one needs a matching stopped object, which proves that the same thing stayed there.
    """
    tracks: dict[int, list[Observation]] = defaultdict(list)
    for o in sorted(observations, key=lambda o: o.timestamp):
        tracks[o.track_id].append(o)
    joined: list[list[Observation]] = []
    junctions: set[tuple[int, float]] = set()
    resting: list[Box | None] = []  # where each joined track ended, if it ended at rest
    pieces = [_steady(rows, stopped) for rows in tracks.values()]
    for rows in sorted(pieces, key=lambda r: r[0].timestamp):
        first, head_box = rows[0], _resting_box(rows[:5])
        best: tuple[float, int] | None = None
        for i, earlier in enumerate(joined if head_box else []):
            box = resting[i]
            gap = first.timestamp - earlier[-1].timestamp
            # Two numbers for one vehicle can overlap briefly while the tracker switches over.
            if gap <= -OVERLAP_SECONDS or box is None or head_box is None:
                continue
            same_place = _same_place(box, rows[:50], head_box)
            seen_throughout = any(
                s.end >= first.timestamp for s in _objects_at(stopped, box, earlier[-1].timestamp)
            )
            if seen_throughout:
                # A vehicle passing in front stretches the last boxes. If the picture shows that
                # the same object never left, where it stood before that counts as well.
                usual = _resting_box(earlier[-150:])
                if usual:
                    same_place = max(same_place, _same_place(usual, rows[:50], head_box))
            if same_place < 0.6 or (best and same_place <= best[0]):
                continue
            limit = max_gap if first.object_type == earlier[-1].object_type else max_gap / 2
            if gap <= limit or seen_throughout:
                best = (same_place, i)
        if best:
            earlier = joined[best[1]]
            rows = [o for o in rows if o.timestamp > earlier[-1].timestamp]
            if not rows:
                continue
            junctions.add((rows[0].track_id, rows[0].timestamp))
            earlier.extend(rows)
            resting[best[1]] = _resting_box(joined[best[1]][-25:], rows[-5:])
        else:
            joined.append(list(rows))
            resting.append(_resting_box(rows[-25:], rows[-5:]))
    stamps = np.unique([o.timestamp for o in observations])
    step = float(np.median(np.diff(stamps))) if len(stamps) > 1 else 0.5
    result: list[Observation] = []
    for rows in joined:
        track_id = rows[0].track_id
        # One object keeps one name: the one its detector gave it most often.
        names = [o.object_type for o in rows]
        name = max(sorted(set(names)), key=names.count)
        previous = _arrival(rows, joined, stopped, stamps)
        if previous:
            result.append(previous.model_copy(update={"object_type": name}))
        for o in rows:
            if previous and o.timestamp - previous.timestamp > 1.5 * step:
                share = _shared(previous.bbox, o.bbox)[0]
                if share >= 0.6 or (o.track_id, o.timestamp) in junctions:
                    result.extend(_held(previous, o, track_id, name, stamps))
            result.append(o.model_copy(update={"track_id": track_id, "object_type": name}))
            previous = o
    return sorted(result, key=lambda o: (o.timestamp, o.track_id))


def _arrival(
    rows: list[Observation],
    joined: list[list[Observation]],
    stopped: list[StoppedObject],
    stamps: np.ndarray,
) -> Observation | None:
    """When a vehicle was already stopped at first detection, the moment it really arrived."""
    head = rows[:5]
    if len(head) < 5 or not still(head):
        return None
    first = head[0]
    there = _objects_at(stopped, _median_box(head), first.timestamp)
    starts = [s.start for s in there if s.start < first.timestamp - 0.5]
    if not starts:
        # Detected as soon as it stopped, but not while it drove up, which is common at night.
        # A second box on a vehicle that already has a track is no arrival.
        earlier = stamps[stamps < first.timestamp - 1e-6]
        again = any(
            _shared(o.bbox, first.bbox)[1] >= 0.5
            for other in joined
            if other is not rows
            for o in other
            if 0 < o.timestamp - first.timestamp <= 1
        )
        if there and len(earlier) and not again:
            return first.model_copy(update={"timestamp": float(earlier[-1]), "inferred": True})
        return None
    arrived = float(stamps[np.argmin(np.abs(stamps - min(starts)))])
    box = _median_box(head)
    # Someone else's stop: another tracked vehicle stood here in between.
    for other in joined:
        if other is rows or other[0].timestamp >= first.timestamp or other[-1].timestamp < arrived:
            continue
        rows_there = [o for o in other if arrived <= o.timestamp < first.timestamp]
        if sum(_shared(o.bbox, box)[0] >= 0.35 for o in rows_there) >= 5:
            return None
    return first.model_copy(update={"timestamp": arrived, "inferred": True})


def _held(
    a: Observation, b: Observation, track_id: int, name: str, stamps: np.ndarray
) -> list[Observation]:
    """Boxes between two sightings of the same stopped object, at the sampled moments."""
    rows = []
    between = stamps[(stamps > a.timestamp + 1e-6) & (stamps < b.timestamp - 1e-6)]
    for stamp in between.tolist():
        share = (stamp - a.timestamp) / (b.timestamp - a.timestamp)
        x1, y1, x2, y2 = (p + (q - p) * share for p, q in zip(a.bbox, b.bbox, strict=True))
        rows.append(
            a.model_copy(
                update={
                    "track_id": track_id,
                    "object_type": name,
                    "bbox": (x1, y1, x2, y2),
                    "timestamp": stamp,
                    "frame_index": round(a.frame_index + (b.frame_index - a.frame_index) * share),
                    "inferred": True,
                }
            )
        )
    return rows


def travelled(boxes: np.ndarray) -> bool:
    """Whether a track covered at least half its own width."""
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    return float(np.hypot(*np.ptp(centers, axis=0))) >= 0.5 * float(
        np.median(np.ptp(boxes[:, ::2], axis=1))
    )


def still_sightings(observations: list[Observation]) -> list[tuple[Box, float, float]]:
    """The place, first and last sighting of still objects that no traffic drives through.

    A detector also glimpses vehicles in empty stretches of road, and such a spot looks the
    same as ever too. What sets a billboard or parked vehicle apart is that others go round it.
    """
    tracks: dict[int, list[Observation]] = defaultdict(list)
    for o in observations:
        tracks[o.track_id].append(o)
    boxes = {i: np.array([o.bbox for o in rows]) for i, rows in tracks.items()}
    moving = [
        boxes[i]
        for i, rows in tracks.items()
        if rows[0].object_type in VEHICLES and len(rows) >= 5 and travelled(boxes[i])
    ]
    result = []
    for rows in tracks.values():
        if rows[-1].timestamp - rows[0].timestamp < 5 or not still(rows):
            continue
        x1, y1, x2, y2 = box = _median_box(rows)
        through = 0
        for other in moving:
            cx, cy = (other[:, 0] + other[:, 2]) / 2, (other[:, 1] + other[:, 3]) / 2
            through += bool(np.any((x1 < cx) & (cx < x2) & (y1 < cy) & (cy < y2)))
        if through < 3:
            result.append((box, rows[0].timestamp, rows[-1].timestamp))
    return result


def unidentified_objects(
    observations: list[Observation], stopped: list[StoppedObject]
) -> list[Observation]:
    """Tracks for objects that stopped on the road but that no detector recognised."""
    vehicles = [o for o in observations if o.object_type in VEHICLES and not o.inferred]
    if not vehicles:
        return []
    boxes = np.array([o.bbox for o in vehicles])
    ids = np.array([o.track_id for o in vehicles])
    times = np.array([o.timestamp for o in vehicles])
    moving = np.isin(ids, [i for i in set(ids.tolist()) if travelled(boxes[ids == i])])
    everyone = np.array([o.bbox for o in observations])
    all_times = np.array([o.timestamp for o in observations])
    stamps = np.unique(all_times)
    next_id = max(o.track_id for o in observations) + 1
    result: list[Observation] = []
    for item in stopped:
        x1, y1, x2, y2 = item.bbox
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        # The road is wherever several vehicles have driven through this very spot.
        through = (
            (boxes[:, 0] <= cx) & (cx <= boxes[:, 2]) & (boxes[:, 1] <= cy) & (cy <= boxes[:, 3])
        )
        through &= times < item.start
        if len(set(ids[through].tolist())) < 3:
            continue
        typical = float(np.median(boxes[through, 2] - boxes[through, 0]))
        if not 0.4 * typical <= x2 - x1 <= 2.5 * typical:
            continue
        # If a detector saw a road user here for a fair share of the time, it has a track.
        overlaps = (
            (np.minimum(everyone[:, 2], x2) - np.maximum(everyone[:, 0], x1)).clip(0)
            * (np.minimum(everyone[:, 3], y2) - np.maximum(everyone[:, 1], y1)).clip(0)
            / ((x2 - x1) * (y2 - y1))
        )
        during = (all_times >= item.start) & (all_times <= item.end)
        expected = int(np.sum((stamps >= item.start) & (stamps <= item.end)))
        if np.unique(all_times[during & (overlaps > 0.3)]).size > 0.3 * expected:
            continue
        # Nothing solid can be here if others keep driving over the same patch of road. It is
        # then a change of light, such as the glow of a slow queue's headlights.
        beside = np.minimum(boxes[:, 2], x2) - np.maximum(boxes[:, 0], x1)
        over = moving & (beside >= 0.3 * (x2 - x1)) & (boxes[:, 3] >= cy) & (boxes[:, 3] <= y2 + 2)
        # Only the first half counts: once an object has left, others may use its spot again.
        over &= (times > item.start + 5) & (times < (item.start + item.end) / 2)
        if len(set(ids[over].tolist())) >= 3:
            continue
        for stamp in stamps[(stamps >= item.start) & (stamps <= item.end)].tolist():
            result.append(
                Observation(
                    track_id=next_id,
                    object_type=UNIDENTIFIED,
                    bbox=item.bbox,
                    confidence=0.5,
                    timestamp=stamp,
                    frame_index=0,
                    inferred=True,
                )
            )
        next_id += 1
    return result
