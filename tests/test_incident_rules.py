"""The real-footage thresholds: incidents must last, pauses must not count."""

from pathlib import Path

import numpy as np
import pytest

from packages.cause_attribution.scoring import rank_candidates, select_cause
from packages.evaluation.scenarios import battery
from packages.evaluation.simulation import run
from packages.shared.config import thresholds
from packages.shared.schemas import Observation
from packages.tracking.motion import calculate_motion
from packages.traffic_analysis.congestion import detect_congestion
from packages.vision.detector import Detection, merge_detections

CFG = thresholds(Path("config/analysis.json"))


def queue(position, seconds=360, columns=5, rows=2, size=100):
    """Vehicles in a grid, all displaced downwards by position(t) pixels."""
    return [
        Observation(
            track_id=r * columns + c + 1,
            object_type="car",
            bbox=(
                20 + c * 140,
                20 + r * 140 + position(t),
                20 + c * 140 + size,
                20 + r * 140 + position(t) + size,
            ),
            confidence=0.9,
            timestamp=t,
            frame_index=tick,
        )
        for tick in range(seconds * 2)
        for t in [tick / 2]
        for r in range(rows)
        for c in range(columns)
    ]


def detect(observations):
    moved = calculate_motion(observations, [], 720, 720, CFG)
    return detect_congestion(moved, [], 720, 720, CFG)[0]


def stopped_between(start, end, speed=60):
    """Drive at `speed` px/s except between start and end; wrap to stay in frame."""

    def position(t):
        driven = min(t, start) + max(0, t - end)
        return (driven * speed) % 350

    return position


@pytest.mark.parametrize("pause", [20, 60, 90])
def test_temporary_pause_is_not_an_incident(pause):
    assert not detect(queue(stopped_between(100, 100 + pause))).detected


def test_repeated_red_lights_are_not_an_incident():
    def position(t):
        cycles, into = divmod(t, 90)
        return ((cycles * 30 + max(0, into - 60)) * 60) % 350

    assert not detect(queue(position)).detected


def test_brief_stops_every_few_seconds_are_not_an_incident():
    def position(t):
        cycles, into = divmod(t, 11)
        return ((cycles * 8 + min(into, 8)) * 60) % 350

    assert not detect(queue(position)).detected


def test_long_standstill_is_an_incident():
    event = detect(queue(stopped_between(100, 300)))
    assert event.detected
    assert 98 <= event.start_seconds <= 103
    assert 295 <= event.end_seconds <= 312


def test_dense_crawl_is_an_incident_but_sparse_crawl_is_not():
    def crawl(t):
        return t * 0.3 * 100 % 350

    assert detect(queue(crawl, size=130)).detected
    assert not detect(queue(crawl, columns=4, rows=1, size=40)).detected


def test_merge_prefers_indian_vehicles_and_keeps_pedestrians():
    general = [
        Detection("car", (0, 0, 100, 100), 0.9),
        Detection("truck", (300, 0, 400, 100), 0.6),
        Detection("person", (210, 5, 230, 50), 0.8),
        Detection("person", (500, 0, 520, 60), 0.8),
        Detection("cow", (600, 0, 660, 50), 0.7),
    ]
    indian = [
        Detection("autorickshaw", (2, 0, 100, 100), 0.7),
        Detection("autorickshaw", (4, 0, 100, 98), 0.4),
        Detection("motorcycle", (200, 0, 240, 80), 0.6),
    ]
    names = sorted(d.name for d in merge_detections(general, indian))
    # One box for the autorickshaw, the missed truck added back, the rider dropped.
    assert names == ["autorickshaw", "cow", "motorcycle", "person", "truck"]


def test_merge_works_without_indian_detections():
    general = [Detection("car", (0, 0, 100, 100), 0.9), Detection("person", (200, 0, 220, 60), 0.8)]
    assert merge_detections(general, []) == general
    assert merge_detections([], []) == []


@pytest.mark.parametrize("scenario", battery(), ids=lambda s: s.name)
def test_six_minute_scenarios_name_only_true_causes(scenario):
    scenario.duration = 360
    for agent in scenario.agents:
        agent.v = agent.v_desired  # traffic is already flowing when the clip starts
    rows, truth = run(scenario)
    rows = [o for o in rows if o.bbox[2] > 0 and o.bbox[3] > 0]
    rows = calculate_motion(rows, scenario.regions, 720, 720, CFG)
    event, _ = detect_congestion(rows, scenario.regions, 720, 720, CFG)
    cause = select_cause(rank_candidates(rows, event, scenario.regions, CFG), CFG)
    assert cause.type == (truth.cause_type or "unknown")
    assert cause.suspected_track_id == truth.suspect_track
    if scenario.name == "red_light_queue":
        assert not event.detected


def test_stopped_vehicle_with_jittery_box_keeps_its_timer():
    rng = np.random.default_rng(1)
    rows = queue(lambda t: 0, seconds=60, columns=1, rows=1, size=20)
    for o in rows:
        dx, dy = rng.uniform(-1.5, 1.5, 2)
        x1, y1, x2, y2 = o.bbox
        o.bbox = (x1 + dx, y1 + dy, x2 + dx, y2 + dy)
    moved = calculate_motion(rows, [], 720, 720, CFG)
    assert max(o.stationary_duration for o in moved) > 50


def test_slowly_moving_vehicle_is_not_stopped():
    rows = queue(lambda t: t * 6, seconds=60, columns=1, rows=1, size=60)
    moved = calculate_motion(rows, [], 720, 720, CFG)
    assert max(o.stationary_duration for o in moved) < 5


def test_medium_density_crawl_is_an_incident():
    # About a fifth of the road covered, moving a sixth of a vehicle length per second.
    assert detect(queue(lambda t: t * 17 % 350)).detected
