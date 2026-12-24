"""Work out which way traffic moves, so that drawing road regions is optional."""

from collections import defaultdict

import cv2
import numpy as np

from packages.shared.schemas import Observation, Point, Region
from packages.tracking.motion import calculate_motion, center
from packages.tracking.stopped import join_stopped_tracks, unidentified_objects
from packages.vision.detector import VEHICLES
from packages.vision.stopped import StoppedObject

MIN_VEHICLES = 5
SAME_WAY = np.cos(np.radians(50))


def infer_regions(
    observations: list[Observation], width: int, height: int
) -> tuple[list[Region], dict[int, str]]:
    """Group vehicles by travel direction.

    Returns one region per direction, and the region of every track. Tracks are placed
    by their own heading, or if they never moved, by the traffic that used their spot.
    """
    tracks: dict[int, list[Observation]] = defaultdict(list)
    for o in observations:
        tracks[o.track_id].append(o)
    headings: dict[int, np.ndarray] = {}
    for track_id, rows in tracks.items():
        if rows[0].object_type not in VEHICLES or len(rows) < 5:
            continue
        travel = center(rows[-1]) - center(rows[0])
        size = float(np.median([o.bbox[2] - o.bbox[0] + o.bbox[3] - o.bbox[1] for o in rows])) / 2
        distance = float(np.linalg.norm(travel))
        if distance > 1.5 * max(10.0, size):
            headings[track_id] = travel / distance
    remaining = dict(headings)
    streams: list[tuple[np.ndarray, list[int]]] = []
    while remaining and len(streams) < 4:
        ids = list(remaining)
        vectors = np.stack([remaining[i] for i in ids])
        agree = vectors @ vectors.T > SAME_WAY
        members = agree[int(np.argmax(agree.sum(axis=1)))]
        if members.sum() < MIN_VEHICLES:
            break
        mean = vectors[members].mean(axis=0)
        chosen = [i for i, m in zip(ids, members, strict=True) if m]
        streams.append((mean / np.linalg.norm(mean), chosen))
        for i in chosen:
            del remaining[i]
    regions: list[Region] = []
    membership: dict[int, str] = {}
    points: list[np.ndarray] = []
    owners: list[int] = []
    for direction, chosen in streams:
        spots = np.array([center(o) for i in chosen for o in tracks[i]], np.float32)
        # The strip of road the vehicles cover, from their middle down to their wheels.
        wheels = [(x, o.bbox[3]) for i in chosen for o in tracks[i] for x in (o.bbox[0], o.bbox[2])]
        hull = cv2.convexHull(np.concatenate([spots, np.array(wheels, np.float32)]))
        hull = cv2.approxPolyDP(hull, 0.01 * cv2.arcLength(hull, True), True).reshape(-1, 2)
        scaled = np.clip(hull / [width, height], 0, 1)
        try:
            region = Region(
                id=f"direction-{len(regions) + 1}",
                name=f"Traffic direction {len(regions) + 1}",
                polygon=[Point(x=float(x), y=float(y)) for x, y in scaled],
                direction=(float(direction[0]), float(direction[1])),
            )
        except ValueError:
            continue
        for i in chosen:
            membership[i] = region.id
        points.append(spots)
        owners.extend([len(regions)] * len(spots))
        regions.append(region)
    if not regions:
        return [], {}
    road, owner = np.concatenate(points), np.array(owners)
    for track_id, rows in tracks.items():
        if track_id in membership:
            continue
        spot = np.median([center(o) for o in rows], axis=0)
        reach = float(np.median([o.bbox[2] - o.bbox[0] for o in rows]))
        distances = np.linalg.norm(road - spot, axis=1)
        nearest = np.argsort(distances)[:25]
        nearest = nearest[distances[nearest] <= reach]
        membership[track_id] = (
            regions[int(np.bincount(owner[nearest]).argmax())].id
            if len(nearest) >= 5
            else "outside"
        )
    return regions, membership


def describe_movement(
    observations: list[Observation],
    stopped: list[StoppedObject],
    regions: list[Region],
    width: int,
    height: int,
    cfg: dict,
) -> tuple[list[Observation], list[Region]]:
    """Continuous tracks with movement and region, plus the regions that were used."""
    observations = join_stopped_tracks(
        observations, stopped, cfg.get("dropout_tolerance_seconds", 0.0)
    )
    observations = sorted(
        observations + unidentified_objects(observations, stopped),
        key=lambda o: (o.timestamp, o.track_id),
    )
    membership = None
    if not regions:
        regions, membership = infer_regions(observations, width, height)
    return calculate_motion(observations, regions, width, height, cfg, membership), regions


def as_whole_road(observations: list[Observation]) -> list[Observation]:
    """Treat all travel directions as one road.

    Vehicles off the travelled road, such as those parked at a petrol station, are left
    out: they never move, and would make free-flowing traffic look like a jam.
    """
    return [
        o.model_copy(update={"region": "whole_road"}) for o in observations if o.region != "outside"
    ]
