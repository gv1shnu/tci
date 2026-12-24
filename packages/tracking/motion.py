from collections import defaultdict

import cv2
import numpy as np

from packages.shared.schemas import Observation, Region


def center(o: Observation) -> np.ndarray:
    x1, y1, x2, y2 = o.bbox
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2])


def calculate_motion(
    observations: list[Observation],
    regions: list[Region],
    width: int,
    height: int,
    cfg: dict,
    membership: dict[int, str] | None = None,
) -> list[Observation]:
    history: dict[int, list[Observation]] = defaultdict(list)
    # Where and when each stopped vehicle came to rest. Small or dark boxes jitter by a
    # few pixels, so a vehicle stays stopped until it clearly leaves that spot.
    rest: dict[int, tuple[float, np.ndarray]] = {}
    for o in sorted(observations, key=lambda x: (x.timestamp, x.track_id)):
        pt = center(o)
        # Directions worked out from movement already place every track.
        assigned = membership.get(o.track_id, "outside") if membership else None
        region = next(
            (
                r
                for r in regions
                if r.id == assigned
                or assigned is None
                and cv2.pointPolygonTest(
                    np.array([[p.x * width, p.y * height] for p in r.polygon], np.float32),
                    tuple(pt),
                    False,
                )
                >= 0
            ),
            None,
        )
        o.region = region.id if region else ("outside" if regions else "whole_road")
        past = history[o.track_id]
        # A one-second baseline limits box jitter without assuming calibrated road speeds.
        window = [p for p in past if 0 < o.timestamp - p.timestamp <= 1.2]
        if window:
            prev = window[0]
            dt = o.timestamp - prev.timestamp
            scale = max(10.0, (o.bbox[3] - o.bbox[1] + o.bbox[2] - o.bbox[0]) / 2)
            velocity = float(np.linalg.norm(pt - center(prev)) / dt)
            o.speed = velocity / scale
            if region and region.meters_per_pixel:
                o.kmh = velocity * region.meters_per_pixel * 3.6
            at_rest = rest.get(o.track_id)
            if at_rest and np.linalg.norm(pt - at_rest[1]) > cfg["rest_radius"] * scale:
                at_rest = None
            if at_rest is None and o.speed <= cfg["stationary_speed"]:
                at_rest = (prev.timestamp, center(prev))
            if at_rest:
                rest[o.track_id] = at_rest
                o.stationary_duration = o.timestamp - at_rest[0]
                o.movement = "stationary"
            else:
                rest.pop(o.track_id, None)
                o.movement = (
                    "nearly_stationary" if o.speed < cfg["slow_speed"] else "moving_normally"
                )
                if (
                    len(past) > 1
                    and past[-1].speed > o.speed * 1.6
                    and o.speed >= cfg["slow_speed"]
                ):
                    o.movement = "slowing"
        else:
            # No movement evidence exists for a first detection or a long occlusion.
            o.speed = cfg["slow_speed"] * 2
            o.movement = "unmeasured"
            if past and o.timestamp - past[-1].timestamp > cfg.get("dropout_tolerance_seconds", 0):
                rest.pop(o.track_id, None)
        past.append(o)
    return observations


def summarize_tracks(observations: list[Observation]) -> list[dict]:
    grouped: dict[int, list[Observation]] = defaultdict(list)
    for o in observations:
        grouped[o.track_id].append(o)
    return [
        {
            "track_id": tid,
            "object_type": rows[0].object_type,
            "first_timestamp": rows[0].timestamp,
            "last_timestamp": rows[-1].timestamp,
            "region": rows[-1].region,
            "tracking_confidence": float(np.mean([o.confidence for o in rows])),
            "stationary_duration": max(o.stationary_duration for o in rows),
            "movement_summary": {
                "median_relative_speed": float(np.median([o.speed for o in rows])),
                "unit": "box_lengths/second",
            },
            "observations": [o.model_dump() for o in rows],
        }
        for tid, rows in grouped.items()
    ]
