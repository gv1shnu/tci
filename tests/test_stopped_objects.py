"""Finding, tracking and highlighting the vehicle that stopped."""

from pathlib import Path

import numpy as np
import pytest

from packages.cause_attribution.scoring import rank_candidates, select_cause
from packages.shared.config import thresholds
from packages.shared.schemas import Observation
from packages.tracking.stopped import (
    UNIDENTIFIED,
    join_stopped_tracks,
    still_sightings,
    unidentified_objects,
)
from packages.traffic_analysis.congestion import detect_congestion
from packages.traffic_analysis.flow import as_whole_road, describe_movement, infer_regions
from packages.vision.enhance import brighten_if_dark
from packages.vision.highlight import draw_highlight, subject_box
from packages.vision.stopped import StoppedObject, StoppedObjectFinder

CFG = thresholds(Path("config/analysis.json"))


def seen(track_id, timestamp, x, y=300.0, size=60, name="car"):
    return Observation(
        track_id=track_id,
        object_type=name,
        bbox=(x - size / 2, y - size / 2, x + size / 2, y + size / 2),
        confidence=0.8,
        timestamp=timestamp,
        frame_index=round(timestamp * 5),
    )


def road_video(level, contrast):
    """120 s of an empty road; a car stops at 50 s while another drives past throughout."""
    rng = np.random.default_rng(3)
    ground = rng.normal(level, 2, (270, 480))
    finder = StoppedObjectFinder()
    for tick in range(600):
        t = tick / 5
        image = ground + rng.normal(0, 3, ground.shape)
        x = int(t * 60) % 440
        image[60:90, x : x + 40] += contrast
        if t >= 50:
            image[180:210, 200:245] += contrast
            image[186:200, 210:235] -= contrast * 0.7
        finder.add(np.repeat(image.clip(0, 255).astype(np.uint8)[..., None], 3, 2), t)
    return finder.find()


@pytest.mark.parametrize("level,contrast", [(120, 60), (120, -60), (22, 14)])
def test_finder_reports_only_what_stopped(level, contrast):
    found = road_video(level, contrast)
    assert len(found) == 1
    assert 45 <= found[0].start <= 55 and found[0].end >= 115
    x1, y1, x2, y2 = found[0].bbox
    assert abs((x1 + x2) / 2 - 222) < 8 and abs((y1 + y2) / 2 - 195) < 8


def test_dark_frames_gain_contrast_and_daylight_is_untouched():
    rng = np.random.default_rng(1)
    dusk = rng.integers(35, 55, (240, 320, 3), dtype=np.uint8)
    assert brighten_if_dark(dusk).std() > dusk.std() * 1.3
    day = dusk + 100
    assert brighten_if_dark(day) is day


def test_night_frames_show_vehicles_despite_glare():
    night = np.full((720, 1280, 3), 12, dtype=np.uint8)
    night[300:340, 200:260] = 22  # an unlit vehicle
    night[295:345, 600:680] = 60  # a headlight's glow on the vehicle that carries it
    night[315:325, 635:645] = 255
    clear = brighten_if_dark(night).astype(int)
    assert clear[320, 202, 0] - clear[320, 196, 0] >= 25
    # The light stands out less from its vehicle than it did.
    assert clear[320, 640, 0] / clear[320, 625, 0] < 255 / 60


def test_pieces_of_a_stopped_vehicle_become_one_continuous_track():
    pieces = [
        *[seen(1, t / 5, 300) for t in range(50)],
        *[seen(2, t / 5, 302, name="truck") for t in range(70, 75)],
        *[seen(3, t / 5, 301) for t in range(200, 300)],
    ]
    clock = [seen(99, t / 5, 20 + t * 2, y=100) for t in range(300)]
    here = [StoppedObject((270, 270, 332, 330), 0, 60)]
    joined = [o for o in join_stopped_tracks(pieces + clock, here) if o.track_id != 99]
    assert {(o.track_id, o.object_type) for o in joined} == {(1, "car")}
    assert max(np.diff([o.timestamp for o in joined])) < 0.21
    # Without proof that it stayed there, a 25 s absence is not bridged.
    apart = join_stopped_tracks(pieces + clock, [])
    assert {o.track_id for o in apart} == {1, 3, 99}


def two_way_traffic(seconds=360, stop=None, leaves=None, recognised=True):
    """Two opposite streams. From `stop`, traffic going right queues behind one vehicle."""
    rows = []
    for n in range(120):
        for t in np.arange(n * 3, min(seconds, n * 3 + 14), 0.5):
            rows.append(seen(1000 + n, float(t), 1000 - (t - n * 3) * 70, y=100))
    blocked = 0
    for n in range(120):
        enter = n * 3.0
        slot = None
        if stop is not None and enter + 8.5 > stop and enter < (leaves or seconds):
            slot = 600 - blocked * 75
            blocked += 1
        if slot is not None and slot < 40:
            break
        for t in np.arange(enter, seconds, 0.5):
            x = 20 + (t - enter) * 70
            if slot is not None:
                x = min(x, slot)
                if slot == 600 and leaves is not None and t > leaves:
                    x = 600 + (t - leaves) * 70
            if x > 1000:
                break
            if slot == 600 and not recognised:
                continue
            rows.append(seen(n + 1, float(t), x))
    return rows


def investigate(rows, stopped=()):
    moved, regions = describe_movement(rows, list(stopped), [], 1024, 400, CFG)
    jam, _ = detect_congestion(moved, regions, 1024, 400, CFG)
    return moved, jam, select_cause(rank_candidates(moved, jam, regions, CFG, 1024), CFG)


def test_travel_directions_are_found_without_drawn_lanes():
    regions, membership = infer_regions(two_way_traffic(), 1024, 400)
    assert sorted(round(r.direction[0]) for r in regions) == [-1, 1]
    assert membership[5] != membership[1005]


def test_breakdown_is_named_without_drawn_lanes():
    rows = two_way_traffic(stop=60)
    _, jam, cause = investigate(rows)
    assert jam.detected and cause.type == "stalled_vehicle"
    subject = next(o for o in rows if o.track_id == cause.suspected_track_id)
    last = [o for o in rows if o.track_id == subject.track_id][-1]
    assert (last.bbox[0] + last.bbox[2]) / 2 == 600


def test_unrecognised_object_can_be_the_cause():
    rows = two_way_traffic(stop=60, recognised=False)
    _, jam, cause = investigate(rows, [StoppedObject((565, 270, 632, 330), 60, 360)])
    assert jam.detected and cause.type == "unidentified_obstruction"
    assert cause.object_type == UNIDENTIFIED


def test_vehicle_that_leaves_early_is_not_blamed():
    _, jam, cause = investigate(two_way_traffic(stop=60, leaves=110))
    assert jam.detected and cause.type == "unknown"


def test_free_flow_has_no_jam_and_no_cause():
    _, jam, cause = investigate(two_way_traffic())
    assert not jam.detected and cause.type == "unknown"


def test_highlight_follows_the_subject_between_sightings():
    rows = [seen(1, 10, 100), seen(1, 20, 200)]
    assert subject_box(rows, 15) == (120, 270, 180, 330)
    assert subject_box(rows, 20.5) == (170, 270, 230, 330)
    assert subject_box(rows, 30) is None
    image = np.zeros((400, 640, 3), np.uint8)
    draw_highlight(image, (120, 270, 180, 330), "Suspected cause")
    assert image[270:331, 120].any(axis=1).all()


def test_vehicle_already_stopping_when_the_video_opens_is_not_blamed():
    rows = two_way_traffic(stop=60)
    blocker = investigate(rows)[2].suspected_track_id
    early = [seen(blocker, t / 2, min(600, 560 + 40 * t)) for t in range(720)]
    _, jam, cause = investigate([o for o in rows if o.track_id != blocker] + early)
    assert jam.detected and cause.type == "unknown"


def test_a_late_follower_does_not_inherit_an_earlier_stop():
    """A vehicle that takes a spot someone else had is not credited with their arrival."""
    clock = [seen(99, t / 5, 20 + t, y=100) for t in range(600)]
    earlier = [seen(1, t / 5, 300) for t in range(100, 300)]
    later = [seen(2, t / 5, 318) for t in range(400, 600)]
    spot = [StoppedObject((275, 270, 345, 330), 20, 120)]
    joined = join_stopped_tracks(clock + earlier + later, spot)
    second = [o for o in joined if o.track_id == 2]
    assert not second or second[0].timestamp >= 80


def test_parked_vehicles_beside_free_flowing_traffic_are_not_a_jam():
    parked = [
        seen(5000 + n, float(t), 30 + n * 40, y=370, size=36)
        for n in range(24)
        for t in np.arange(0, 360, 0.5)
    ]
    moved, _ = describe_movement(two_way_traffic() + parked, [], [], 1024, 400, CFG)
    everything = [o.model_copy(update={"region": "whole_road"}) for o in moved]
    assert detect_congestion(everything, [], 1024, 400, CFG)[0].detected
    assert not detect_congestion(as_whole_road(moved), [], 1024, 400, CFG)[0].detected


def test_road_sign_ahead_does_not_excuse_the_blocker():
    sign = [seen(5000, t / 2, 900, name="stop sign") for t in range(720)]
    _, jam, cause = investigate(two_way_traffic(stop=60) + sign)
    assert jam.detected and cause.type == "stalled_vehicle"


def test_vehicle_partly_hidden_when_it_reappears_keeps_its_track():
    def sliver(t):
        row = seen(2, t, 300)
        return row.model_copy(update={"bbox": (270.0, 270.0, 303.0, 330.0)})

    pieces = [
        *[seen(1, t / 5, 300) for t in range(50)],
        *[sliver(t / 5) for t in range(80, 86)],
        *[seen(2, t / 5, 300) for t in range(86, 150)],
        # The tracker starts a third number shortly before it gives up the second.
        *[seen(3, t / 5, 300) for t in range(147, 220)],
    ]
    clock = [seen(99, t / 5, 20 + t * 2, y=100) for t in range(220)]
    joined = [o for o in join_stopped_tracks(pieces + clock, []) if o.track_id != 99]
    assert {o.track_id for o in joined} == {1}
    assert max(np.diff([o.timestamp for o in joined])) < 0.21


def test_of_two_vehicles_stopping_together_the_front_one_is_the_cause():
    rows = two_way_traffic(stop=60)
    blocker = investigate(rows)[2].suspected_track_id
    # The follower's stop is measured at the same moment as the blocker's.
    stop = next(o.timestamp for o in rows if o.track_id == blocker and o.bbox[0] == 570)
    follower = [
        seen(blocker + 1, t / 2, min(525.0, 525 + (t / 2 - stop) * 70))
        for t in range(round(stop * 2) - 14, 720)
    ]
    rows = [o for o in rows if o.track_id != blocker + 1] + follower
    assert investigate(rows)[2].suspected_track_id == blocker


def test_finder_sees_unlit_vehicles_at_night_and_keeps_a_queue_apart():
    rng = np.random.default_rng(5)
    ground = rng.normal(15, 0.5, (270, 480))
    finder = StoppedObjectFinder()
    for tick in range(600):
        t = tick / 5
        image = ground + rng.normal(0, 1.5, ground.shape)
        for stop, x, y in ((50, 200, 100), (56, 176, 132)):
            if t >= stop:
                image[y : y + 28, x : x + 40] += 5
        finder.add(np.repeat(image.clip(0, 255).round().astype(np.uint8)[..., None], 3, 2), t)
    found = sorted(finder.find(), key=lambda f: f.start)
    assert len(found) == 2
    assert np.allclose(found[0].bbox, (200, 100, 240, 128), atol=6)


def test_patch_of_light_that_others_drive_over_is_not_an_object():
    rows = two_way_traffic()
    glow = StoppedObject((565, 270, 632, 330), 60, 360)
    assert not unidentified_objects(rows, [glow])
    parked = two_way_traffic(stop=60, recognised=False)
    assert unidentified_objects(parked, [glow])


def test_one_vehicle_seen_as_two_does_not_compete_with_itself():
    rows = two_way_traffic(stop=60)
    blocker = investigate(rows)[2].suspected_track_id
    double = [
        seen(5000, o.timestamp, (o.bbox[0] + o.bbox[2]) / 2 + 4, size=80, name="truck")
        for o in rows
        if o.track_id == blocker
    ]
    _, _, cause = investigate(rows + double)
    assert cause.type == "stalled_vehicle"
    assert cause.suspected_track_id in {blocker, 5000}


def test_box_pulled_away_by_passing_traffic_returns_to_the_stopped_vehicle():
    def x(t):
        return 300 + (t - 40) * 30 if 40 <= t < 44 else 300

    rows = [seen(1, t / 5, x(t / 5)) for t in range(600)]
    here = [StoppedObject((270, 270, 332, 330), 0, 120)]
    fixed = join_stopped_tracks(rows, here)
    assert len(fixed) == len(rows)
    assert all(abs(o.bbox[0] - 270) < 15 for o in fixed)
    # When the object itself has left, its track may move.
    gone = [StoppedObject((270, 270, 332, 330), 0, 42)]
    left = [seen(1, t / 5, 300 + max(0, t / 5 - 40) * 30) for t in range(300)]
    assert join_stopped_tracks(left, gone)[-1].bbox[0] > 700


def test_queued_vehicle_with_a_roughly_timed_arrival_does_not_rival_the_blocker():
    rows = two_way_traffic(stop=60)
    blocker = investigate(rows)[2].suspected_track_id
    # The finder dates the follower's arrival a little too early; the detector sees it late.
    follower = blocker + 1
    late = [
        o for o in rows if o.track_id != follower or (o.timestamp >= 85 and o.bbox[0] + 30 == 525)
    ]
    queue = [StoppedObject((495, 270, 555, 330), 58, 360)]
    assert investigate(late, queue)[2].suspected_track_id == blocker


def test_finder_tells_what_was_always_there_from_what_arrived():
    rng = np.random.default_rng(4)
    ground = rng.normal(120, 2, (270, 480))
    ground[60:100, 20:80] += rng.choice([-50, 50], (40, 60))  # a billboard
    finder = StoppedObjectFinder()
    for tick in range(600):
        image = ground + rng.normal(0, 3, ground.shape)
        if tick >= 250:
            image[180:210, 200:245] += 60
            image[186:200, 210:235] -= 40
        finder.add(np.repeat(image.clip(0, 255).astype(np.uint8)[..., None], 3, 2), tick / 5)
    billboard, vehicle = (20.0, 60.0, 80.0, 100.0), (200.0, 180.0, 245.0, 210.0)
    found = finder.standing([(billboard, 60.0, 100.0), (vehicle, 60.0, 100.0)])
    assert [(s.bbox, s.start) for s in found] == [(billboard, 0.0)]


def test_billboard_noticed_late_does_not_excuse_the_blocker():
    # Beside the road further on, and called a truck only from just before the breakdown.
    board = [seen(5000, t / 2, 900, y=330, name="truck") for t in range(100, 720)]
    rows = two_way_traffic(stop=60) + board
    assert investigate(rows)[2].type == "unknown"
    _, jam, cause = investigate(rows, [StoppedObject(board[0].bbox, 0.0, 360.0)])
    assert jam.detected and cause.type == "stalled_vehicle"
    assert cause.suspected_track_id != 5000


def test_vehicle_that_blocked_the_road_from_the_start_still_counts():
    # Everything queues behind it, so the first follower must not be blamed instead.
    first = [seen(5000, t / 2, 680) for t in range(720)]
    _, _, cause = investigate(two_way_traffic(stop=60) + first)
    assert cause.type == "unknown"


def test_glimpse_of_a_vehicle_on_open_road_is_not_a_roadside_object():
    traffic = two_way_traffic(seconds=120)
    on_the_road = [seen(5000, t / 2, 500, size=120, name="truck") for t in range(100, 120)]
    beside_it = [seen(5001, t / 2, 500, y=380, name="truck") for t in range(100, 120)]
    found = still_sightings(traffic + on_the_road + beside_it)
    assert [box for box, _, _ in found] == [beside_it[0].bbox]


def test_autorickshaw_stand_beside_the_road_is_not_part_of_the_queue():
    stand = [
        seen(5000 + n, t / 2, 420 + n * 75, y=345, name="autorickshaw")
        for n in range(4)
        for t in range(720)
    ]
    alone, crowded = (investigate(two_way_traffic(stop=60) + extra) for extra in ([], stand))
    assert crowded[1].start_seconds == pytest.approx(alone[1].start_seconds, abs=2)
    assert crowded[2].suspected_track_id == alone[2].suspected_track_id


def test_vehicle_parked_across_the_road_does_not_look_like_a_signal():
    parked = [seen(5000, t / 2, 500, y=130, name="autorickshaw") for t in range(20, 720)]
    # Nothing else is on the other side when the jam begins.
    rows = [o for o in two_way_traffic(stop=60) if o.track_id < 1000 or not 40 < o.timestamp < 90]
    _, jam, cause = investigate(rows + parked)
    assert jam.detected and cause.type == "stalled_vehicle"


def test_track_split_by_a_passing_motorbike_is_joined_when_the_object_never_left():
    before = [seen(1, t / 5, 300) for t in range(200)]
    # Its last boxes stretch towards the motorbike that drives off in front of it.
    stretched = [
        seen(1, t / 5, 300).model_copy(update={"bbox": (262.0, 270.0, 348.0, 350.0)})
        for t in range(200, 230)
    ]
    after = [seen(2, t / 5, 300) for t in range(231, 500)]
    rows = before + stretched + after
    here = StoppedObject((270, 270, 330, 330), 0, 100)
    assert len({o.track_id for o in join_stopped_tracks(rows, [here])}) == 1
    assert len({o.track_id for o in join_stopped_tracks(rows, [])}) == 2


def test_of_two_boxes_on_one_vehicle_the_one_really_seen_is_kept():
    rows = two_way_traffic(stop=60)
    name = investigate(rows)[2].suspected_track_id
    # A loose box round the same vehicle, seen for a moment and then filled in.
    loose = [
        o.model_copy(
            update={
                "track_id": 5000,
                "bbox": (o.bbox[0] - 10, o.bbox[1] - 30, o.bbox[2] + 300, o.bbox[3] + 30),
                "inferred": o.timestamp > 75,
            }
        )
        for o in rows
        if o.track_id == name
    ]
    assert investigate(rows + loose)[2].suspected_track_id == name
