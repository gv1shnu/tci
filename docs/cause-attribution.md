# Congestion and attribution

Thresholds and weights live in `config/analysis.json`; every job snapshots them. The short fixtures and simulations use `config/simulation.json`, which keeps the earlier short-clip values.

Movement is displacement per second normalized by mean bounding-box width/height. A ~1 second trajectory baseline reduces jitter. A vehicle counts as stopped until it moves more than `rest_radius` (a quarter of its box size) from where it came to rest, so a few pixels of box jitter do not restart its timer. Long observation gaps reset stationary duration. Camera regions may include `meters_per_pixel` through the API; km/h is only populated with calibration. The browser currently edits polygons/direction, not calibration.

Uploads must be at least six minutes long, and congestion must persist for `persistence_seconds` (120 s) before it is reported. A pause such as a red light is shorter than that. Two minutes is a judgement, not a measured value; raise it for junctions with longer signals.

Congestion requires at least four vehicles, low median motion, a high slow fraction, road occupancy and temporal persistence. What counts as slow rises with density: on a nearly empty road a vehicle must almost stop (`slow_speed`), and by the time vehicles cover `crawl_occupancy` of the road, crawling (`crawl_speed`) is enough. Dense traffic that never quite stops therefore also counts. Occupancy is the union of vehicle boxes inside a small road raster, so overlaps are not double counted. Queue growth corroborates onset. Brief dips in the qualifying condition (up to `dropout_tolerance_seconds`, 10 s for uploads, typically queued vehicles missed under occlusion or one stop-and-go wave) neither restart the persistence timer nor end an event. At least `persistence_share` (60%) of the samples in that time must still qualify, so scattered short stops do not add up to a jam. Clips that already begin congested need twice the persistence window; they usually lack evidence for causal attribution. The highest-severity interval is reported; multi-event reporting is a future extension.

The candidate score combines temporal precedence, downstream position, approximate blockage, stationary duration, follower response, upstream propagation, adjacent-region movement and tracking quality. A candidate must stay stopped for `stationary_seconds` (30 s for uploads). It also needs observed movement before its stop, and followers that were moving before stopping behind it. Both are judged from each track's full history up to the incident, so a subject that stopped well before the confirmed onset keeps its precedence; a subject stationary from its first sighting never gains it. Earlier downstream stationary subjects reduce its temporal precedence; this prevents queued followers from becoming the selected origin.

## Finding the vehicle that stopped

Detectors often miss a broken-down vehicle, and trackers renumber it each time something passes in front. Three steps deal with that:

1. **Stopped-object finder** (`packages/vision/stopped.py`). Every five seconds of video is reduced to one median image, in which moving traffic disappears. Anything that appears in these images and stays for 30 seconds has stopped, whatever it is and however dark the scene.
2. **One continuous track** (`packages/tracking/stopped.py`). Track pieces at the same spot are joined and short gaps are filled with the last known box, marked `inferred`. Longer gaps are bridged only when the finder shows that the object stayed there. A stopped object on the road that no detector recognised becomes an `unidentified` track, and its confidence is reduced by 15%.
3. **Dark frames** (`packages/vision/enhance.py`). When the median brightness is below 70 of 255, local contrast is raised before detection.

## Travel direction

When no regions are drawn, `packages/traffic_analysis/flow.py` groups vehicles by heading (within 50 degrees, at least five vehicles, up to four groups) and treats each group as a road region. A track belongs to the region of its own heading or, if it never moved, of the traffic that used its spot. If no region shows a jam, all travel directions are checked together as one road, and then no cause can be named. Vehicles parked off the travelled road are left out of that check. A curved road or a busy junction can confuse this step; drawn regions always take priority.

## Scoring

A cause must also last: a subject that was still for less than half of the congestion is capped below 0.5, because the queue outlived it. This rules out most vehicles waiting at a signal.

Scores are weighted heuristic evidence strength, **not calibrated causal probabilities**. The subject must stop before the congestion starts, or at most `onset_tolerance_seconds` (5 s) after it, because traffic already slows while the subject is braking. A stop in the first two seconds of the recording (`opening_seconds`) gives no precedence, because the queue may be older than the video. Missing precedence or follower response caps a candidate below 0.5. Without drawn or inferred road regions, scores are capped at 0.59 and cannot pass the default 0.62 selection threshold. Similar top scores return `unknown`. Good object detection alone never establishes cause.

Tracking quality measures how reliably the subject was followed, not how sure the detector was: it is the share of expected samples in which the track was present between its first and last sighting, multiplied by a box-stability term that falls when the box size jumps between samples (usually a track latching onto another object). Detector confidence is reported separately as `detection_confidence` and does not gate attribution. A leading candidate below the minimum tracking quality (`min_tracking_quality`, default 0.65) is reported as `unknown` for manual review and stays first in the ranked alternatives.

Automatically emitted categories currently cover a suspected stopped vehicle, persistent pedestrian obstruction, supported animals, and an unidentified object that stopped on the road. Custom debris/barricade labels can use the same stationary-object detector, but the default COCO model does not detect these labels. Collision, transverse blockage, illegal stopping, road defects, flood and signal failure are supported in the schema and review form but need dedicated event/model evidence before automatic attribution. A stationary vehicle does not prove a mechanical fault; explanations say so explicitly.

Test fixtures model flowing traffic, an upstream-growing queue, a pedestrian obstruction, a stationary vehicle with no queue, and a pre-existing queue of unknown origin. These fixtures test algorithm logic, not field accuracy. Evaluate representative fixed-camera Indian video with independently reviewed cause labels before relying on scores operationally.
