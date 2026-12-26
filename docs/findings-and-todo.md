# Findings and to-do

Where the project stood on 26 December 2026, when testing paused to wait for better footage.

**In one line:** the app names the broken-down vehicle in most staged clips, by day and by night, but it has not yet named a cause on real, unedited footage.

## Findings

### What works

- Staged breakdowns on a UK road: 25 of 26 right. The remaining miss is a faulty clip.
- Staged breakdowns on an Indian junction: 8 of 9 right, no vehicle wrongly blamed. In the ninth, a night clip, the jam is found but no cause is named.
- Red lights are not reported as jams in the staged clips.
- On the real clips, no vehicle was wrongly blamed. The answer was "no jam" or "cause unknown".

The staged scores are optimistic, because the code was adjusted on those clips. On clips it had not seen, it got 7 of 8 (UK, third batch), and 4 of 6 and then 2 of 3 (Indian junction). Most scores after a change were worked out from saved detections. Six UK night clips were re-run in full with the final night method, and all six were correct.

### What we learned

- **Parked vehicles matter on Indian roads.** An autorickshaw stand was counted as part of the queue, and a billboard was detected as a truck. Things that stand beside the road from the start are now left out.
- **Headlight glare hides vehicles.** Evening out very dark frames raised the share of vehicles found from 29% to 71% on 27 sample frames. By day it is 94%.
- **One method does not fit all light.** On a real dusk clip the night method found slightly fewer vehicles, so dusk keeps the earlier method.
- **Tracks break when something passes in front.** A stopped vehicle is now followed through this by checking that the picture at that spot has not changed.

### What is not proven

- Naming the cause on real footage of a breakdown.
- Real night footage from an Indian road. The night clips were darkened by software.
- Other camera angles. The staged clips use only two roads.

## The bottleneck: data

The project needs fixed-camera video, at least six minutes long, in which a breakdown or crash causes a jam. No open dataset with this was found.

| Dataset | Fit | Status |
|---|---|---|
| [IITH_Accident](https://sites.google.com/site/dineshsinghindian/iith_accident-dataset) (Hyderabad CCTV) | Best: real accidents, day and night, with footage before and after | Download page is gone. Authors contacted on 25 December 2026, waiting for a reply |
| [Dhaka traffic CCTV](https://huggingface.co/datasets/hamimmahmud0/dhaka-traffic-cctv) | Good: similar traffic, many hours by day and night | Needs the owner's approval. Non-commercial research only |
| [EyeonTraffic](https://github.com/NaveenKumar-1311/EoT-EyeonTraffic) (Ahmedabad) | Poor: filmed straight down from a drone | The five video links tried were dead |
| [Roundabout-TAU](https://huggingface.co/datasets/yl4300/Roundabout-TAU) (USA) | Partial: real crashes, but no jam in the three clips tested | Used, MIT licence |
| IISc UVH-26 and BMD-45 (Bengaluru CCTV) | Images only, so no use for finding causes | UVH-26 detector weights are in use |

## To do

1. Get IITH_Accident, check its terms of use, and run the app on it without changing the code first.
2. Merge `cause-highlight-night` into `master` once the app names a cause correctly on a real clip.
3. Film six minutes of ordinary Indian traffic from a fixed spot, by day and by night, to check for false alarms.
4. Improve night detection further. It is still well below daytime.
5. Before making this repository public:
   - replace the preview video made from the UK clip, because the rights to that clip are unknown;
   - add a licence. Ultralytics YOLO is AGPL-3.0, so AGPL-3.0 is the likely choice.
