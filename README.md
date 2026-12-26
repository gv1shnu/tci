# Traffic Cause Investigator

An evidence-first browser workspace for understanding sustained traffic congestion. Upload six to ten minutes of fixed-camera footage, define the road, follow an asynchronous investigation, inspect tracked subjects and evidence, then record a human review.

Built with Indian mixed traffic in mind: configurable road regions and directions, relative movement rather than uncalibrated speed claims, Indian registration formats including BH-series, and a public Bengaluru CCTV detection evaluation. Two public pretrained detectors run together: a general YOLO model and an Indian-traffic model from IISc. This repository does **not** claim field-validated Indian causal or plate-recognition accuracy.

> This system produces probabilistic incident assessments for human review. It must not be used as the sole basis for enforcement, identification, or accusations.

## What goes in, what comes out

**Input:** a 6 to 10 minute video (MP4, MOV, MKV or AVI, up to 250 MB) from a camera that does not move. Day or night. Drawing the road lanes is optional: without them, the app works out traffic direction from how vehicles move.

**Output:** a report saying whether there was a lasting jam, when it started and ended, the suspected cause or `unknown`, and the frames and clip that support it. The suspected cause stays highlighted in red for as long as it is in view. A person reviews and corrects it.

Shorter clips are rejected because a few seconds of stopped traffic may only be a red light. A jam must last about two minutes before it is reported.

**Where things stand:** see [findings and to-do](docs/findings-and-todo.md).

## Checks on real video

Seven real clips, each over six minutes. The four US clips had the road drawn; the others had no lanes drawn.

| Clip | Result |
|---|---|
| Hanoi rush hour, queues barely clearing | Jam found, cause `unknown` |
| Same Hanoi road, busy but queues keep clearing | Jam reported on one approach, cause `unknown`; it may only be a long signal queue |
| Free-flowing UK dual carriageway | No jam, as expected |
| US motorway crawling in heavy traffic | Jam found, cause `unknown` |
| US highway at night, crash with a long queue | Jam found, but the crash was **not** identified |
| US motorway at night, lorry stopped at the edge, traffic passing | No jam, as expected |
| US motorway pile-up in snow, 320×240 video | **Missed**: most vehicles were too small to detect |

Three more real clips come from fixed city cameras in Carmel, Indiana ([Roundabout-TAU](https://huggingface.co/datasets/yl4300/Roundabout-TAU), MIT licence). Traffic kept moving in all three, so the right answer is no jam and no cause.

| Clip | Result |
|---|---|
| Day, two cars crash and stay on a roundabout (2 minutes, minimum length switched off) | No jam, as expected; both stopped cars were spotted |
| Night, car hits a lamp post and stays on the road (8.5 minutes) | No jam, as expected; the wreck was only picked up part of the time |
| Night, two cars collide and drive off (8 minutes) | A false jam at first, from cars parked at a petrol station; fixed, now no jam |

No clip had the wrong vehicle blamed. After the latest changes these clips were re-scored from saved detections rather than fully re-run, and three US clips (the crawl and both night ones) could not use the new night boost or stopped-object finder because their videos had already been deleted. This is a small check, not an accuracy figure. The jam rule was adjusted after the night crash clip was first missed, so that row is not an independent test. The app has **not yet named a cause on real, unedited footage**. In the night crash the wrecked car is dark and about 15 pixels wide, and the detectors never picked it up, so the app answered `unknown` rather than blame a queued car. It has no crash detector. Analysing six minutes took about five minutes on a 4-core CPU.

### Staged clips

No openly usable clip of a real breakdown was found, so these were made by editing: real cars from the UK clip were placed on the same empty road and moved by a simple traffic model. The full app, with its real detectors, then analysed each six-minute video with no lanes drawn.

| Clip | Result |
|---|---|
| Day, car breaks down in its lane at 64.3 s | Right car named, stop timed at 64.2 s |
| The same scene darkened to night, broken-down car unlit | Right car named, stop timed at 64.2 s |
| Day, repeated 95-second red lights | No jam, nobody blamed |
| Night, all traffic crawling with nothing blocking it | Jam found, cause `unknown`, as expected |

These clips were used while building the feature, so they show that it works in this scene, not how often it will work elsewhere.

### Generated breakdown clips

[![Four generated breakdowns, by night, dusk and day, each with the suspected cause highlighted](docs/previews/breakdown_day_night.gif)](docs/previews/breakdown_day_night.mp4)

The pipeline picked each highlighted vehicle itself. Click for the full 20-second video, played at twice real speed. Number plates are blurred.

To test more variety, 26 six-minute clips were generated the same way, with a random broken-down vehicle (car, or van, truck or bus), lane, direction, stopping place, time, traffic level and light (day, dusk or night). Broken-down vehicles have no lights on. Each batch was scored before anything was changed because of it. "Right" means that the named vehicle's box matches the broken-down one.

| Batch | Code | Right | No cause named | Wrong vehicle |
|---|---|---|---|---|
| 1 (10 breakdowns) | before the fixes | 7 | 1 | 2 |
| 2 (8 breakdowns) | after fixing batch 1 | 5 | 0 | 3 |
| 3 (8 breakdowns) | after fixing batch 2 | 7 | 1 | 0 |

The code from before the fixes gets 4 of 8 right on batch 2 and 6 of 8 on batch 3. The current code gets 25 of all 26 right, but it has been adjusted on those clips, so batch 3 is the fairer number. The remaining miss is a faulty clip, in which a slice of another van is stuck to the truck. In four more clips with nothing to blame (two with red lights, two with crawling traffic), no vehicle was blamed.

All of these clips share one road, one camera and one day's vehicles. They test how robust the method is, not how accurate it is on other cameras. No cause has yet been confirmed on real, unedited footage.

#### An Indian junction

Twelve more clips were generated the same way from a one-minute video of a real Indian junction, with cars, motorbikes and autorickshaws.

| Batch | Right | No cause named | Wrong vehicle |
|---|---|---|---|
| 1 (6 breakdowns by day, dusk and night) | 4 | 2 | 0 |
| 2 (3 breakdowns, all at night, after fixing batch 1) | 2 | 1 | 0 |

These clips led to two main changes. Vehicles parked beside the road, such as at an autorickshaw stand, no longer count as part of the queue. Very dark frames are now evened out before detection, so that headlight glare hides less: on 27 sample frames from three night clips, the share of vehicles found rose from 29% to 71%. A daytime clip of the same junction reached 94%.

The current code gets 8 of the 9 right, after being adjusted on them. In the remaining one, only one vehicle was seen stopping behind the broken-down car, so no cause is named. No vehicle was blamed in the two red-light clips or the one with crawling traffic.

Apart from the preview above, the clips are not included in this repository. Three of the US clips come from the AI City Challenge 2021 anomaly dataset.

## Rendered 3D showcase

> These short simulated clips were made before the six-minute minimum. They use the
> short-clip thresholds in `config/simulation.json`, not the ones applied to uploads.

**Live site: [www.vishnugandarapu.in/tci](https://www.vishnugandarapu.in/tci/)** — all five annotated scenarios with the pipeline's conclusion and the ground truth.

![Stalled car: real detections, queue and suspected cause on a rendered street](docs/previews/sim3d_stalled_car.gif)

Labelled scenarios are simulated (IDM car-following with Indian mixed traffic), rendered
as fixed-CCTV video in Blender with CC BY 3D models, and analysed by the **real**
YOLO11n + ByteTrack detector and the unmodified pipeline through its HTTP API. The
simulation's ground truth is used only for scoring. Above, the pipeline names the
scripted broken-down car (red) as the suspected cause, with its queued followers in amber.

| Scenario | Outcome |
|---|---|
| Stalled car | correct subject, score 0.93 |
| Stalled autorickshaw | correct subject, score 0.93 (labelled "truck" by the detector) |
| Free flow | correctly no congestion |
| Pedestrian in lane | missed: a large truck under the camera is not detected and hides the queue |
| Signal queue | `unknown`, but only because two-wheelers in the queue were not detected |

Rendered scenes are cleaner than real cameras, so this shows the system working end to
end, not real-world accuracy. Two-wheeler detection (17% recall here) is the clearest
gap. Details, per-class numbers and reproduction steps: [docs/sim3d.md](docs/sim3d.md).
The static showcase site in `site/` is published by `.github/workflows/pages.yml`.

![Investigation workspace](docs/screenshots/workspace.png)

## Live app walkthrough

Real captures of the running application (native Postgres/Redis/Celery + real YOLO11n /
ByteTrack inference). The demo clip is a **public Bengaluru still repeated and labelled
in-frame** as `NOT MOTION FOOTAGE`, so it exercises genuine detection but correctly
reports *no sustained congestion* (a still has no motion). It detects 19 real subjects
— cars, motorcycles, trucks, people.

| End-to-end workflow | Truthful stage progress |
|---|---|
| ![Upload, configure, process, results](docs/previews/app_workflow.gif) | ![Live processing stages](docs/previews/app_processing.gif) |

Results page — real track overlays, the `unknown` assessment, evidence, and the human-review controls:

![Results walkthrough](docs/previews/app_results.gif)

These captures were made with the general detector only, before the Indian-traffic detector
was added, so autorickshaws in the clip are not labelled as such.

## Reasoning-layer previews

Annotated illustrations of the congestion and cause-attribution logic on labelled
**simulated** scenarios (boxes coloured by motion state — green moving, amber slowing,
red stopped — with the configured incident region and the suspected subject). These
are synthetic kinematic examples of the reasoning, **not** real footage or an accuracy
benchmark. Regenerate with `make previews` (`scripts/render_previews.py`).

| Stalled autorickshaw → `stalled_vehicle` | Pedestrian in lane → `pedestrian_obstruction` |
|---|---|
| ![Stalled autorickshaw](docs/previews/stalled_autorickshaw.gif) | ![Pedestrian obstruction](docs/previews/pedestrian_obstruction.gif) |
| **Signal queue → `unknown` (no subject blamed)** | **Free flow → no congestion** |
| ![Signal queue](docs/previews/red_light_queue.gif) | ![Free flow](docs/previews/free_flow.gif) |

The signal-queue and free-flow previews show the system's conservative behaviour: it
detects the queue but refuses to blame a subject when there is no attributable cause,
and reports no congestion under free flow. See [docs/evaluation.md](docs/evaluation.md)
and the machine-readable [docs/simulation-evaluation.json](docs/simulation-evaluation.json).

## What works

- A six-minute minimum clip, and a jam must last about two minutes before it counts, so a red light is not reported as an incident.
- Validated MP4/MOV/MKV/AVI uploads; streamed storage, real upload progress, recent investigations.
- Reusable camera polygons and traffic directions, with an explicit whole-road fallback.
- PostgreSQL-backed jobs dispatched to Redis/Celery; real SSE progress, cancellation, retries and stage timings.
- Real YOLO11n and IISc UVH-26 YOLO11s detection, merged into one ByteTrack pass; sampled inference and browser-synchronized boxes/IDs.
- Relative movement, occupancy, sustained congestion (standstill or dense crawling traffic), candidate ranking, factor scores and conservative `unknown` outcomes.
- Candidate-only YOLO plate detection and EasyOCR; independent detector/OCR thresholds, multi-frame consensus, raw readings and null rejection.
- Original/annotated best subject frames, representative before/during/after frames and an MP4 evidence clip; optional bystander redaction.
- Click-to-seek evidence timeline, alternatives, review corrections and downloadable versioned JSON reports.
- Deletion, scheduled retention, basic local-workspace security, health/readiness/worker diagnostics, and tests.
- No paid API or LLM key; production analysis never substitutes synthetic detections.

Automatic cause detection currently covers suspected stopped vehicles, persistent people in the roadway and supported animals. Other taxonomy categories can be selected by reviewers and extended through a detector interface; see **Known limitations** below.

## Docker Compose

Requires Docker Engine/Desktop with Compose v2, at least 8 GB available memory, and several GB of disk for PyTorch, image layers and models. First build/download needs internet; ordinary analysis uses local weights.

```sh
cp .env.example .env.docker
export APP_ENV_FILE=.env.docker

docker compose build
docker compose run --rm worker python scripts/download_models.py --ocr
docker compose up -d
```

Open **[http://localhost:8080](http://localhost:8080)**. The frontend is loopback-bound; PostgreSQL, Redis and the API are internal to the Compose network.

```sh
docker compose logs -f worker
docker compose exec api python scripts/generate_fixtures.py
# The smoke clip is 18 s long: set MIN_DURATION_SECONDS=0 in .env.docker for this step only.
docker compose exec api python scripts/smoke_http.py \
  --base http://api:8000 --video storage/fixtures/no_congestion.mp4
docker compose down              # keep media and database volumes
# docker compose down -v         # DESTRUCTIVE: remove all persisted volumes
```

The `migrate` service applies Alembic migrations before API/worker startup. The scheduler runs retention hourly. `MAX_UPLOAD_MB` must remain within Nginx's `client_max_body_size` (251 MB including multipart overhead by default); update both for a larger upload ceiling. `.env.docker` is ignored by Git.

**Validation boundary:** Compose was verified end to end on 2026-10-05 on an Apple Silicon host (Colima, Docker 29.5, Compose 5.5): `config`, `build`, model download, `up -d`, `/health` and `/ready` through port 8080, fixture generation and the HTTP smoke test, which uploaded a clip and completed a real YOLO11n/ByteTrack analysis in the Celery worker. The GitHub Actions `compose` job runs the same sequence on Linux x86-64 and passes. The smoke clip is synthetic, so this verifies the deployment path, not detection quality.

## Native development

Requires Python **3.12**, Node 22+, FFmpeg/FFprobe, PostgreSQL and Redis. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) or use a Python 3.12 virtual environment with `pip install -e '.[dev,vision]'`.

```sh
uv sync --extra dev --extra vision
npm --prefix apps/web ci
uv run python scripts/download_models.py --ocr
```

Create an ignored `.env` for your local services:

```dotenv
DATABASE_URL=postgresql+psycopg://traffic:traffic@127.0.0.1:5432/traffic
REDIS_URL=redis://127.0.0.1:6379/0
STORAGE_ROOT=storage/media
MODEL_PATH=models/yolo11n.pt
PLATE_MODEL_PATH=models/license_plate.pt
DEVICE=cpu
CORS_ORIGINS=["http://localhost:5173","http://127.0.0.1:5173"]
OCR_ENABLED=true
MODEL_DOWNLOAD_ALLOWED=false
```

Create the `traffic` PostgreSQL database/user, then run these in separate terminals:

```sh
uv run alembic upgrade head
uv run uvicorn apps.api.main:app --host 127.0.0.1 --port 8000
uv run celery -A apps.worker.tasks.celery worker --pool=solo --concurrency=1 --loglevel=INFO
uv run celery -A apps.worker.tasks.celery beat --loglevel=INFO --schedule=storage/celerybeat-schedule
npm --prefix apps/web run dev
```

Open **[http://127.0.0.1:5173](http://127.0.0.1:5173)**. Vite proxies API requests to port 8000. The `solo` pool is recommended for native macOS/PyTorch; Linux Compose uses a single prefork worker. SQLite is available for isolated tests but is not the production database.

### This checkout's local services

The development `.env` was configured for PostgreSQL on `127.0.0.1:54329` and Redis on `127.0.0.1:6389`, avoiding standard-port services. Model files and a small attributed Indian dataset sample were downloaded under ignored `models/` and `storage/`. If these services have stopped, restart them with:

```sh
pg_ctl -D storage/postgres -l /tmp/traffic-postgres.log -o '-p 54329 -h 127.0.0.1' start
redis-server --bind 127.0.0.1 --port 6389 --dir "$PWD/storage" --appendonly yes
```

Then run the API, worker and frontend commands above. These native service commands are specific to this prepared checkout, not prerequisites for Compose.

### CPU / GPU

CPU is the default and was exercised. Set `DEVICE=auto` for automatic PyTorch device selection, or `DEVICE=cuda:0` for a CUDA installation. On Linux with NVIDIA Container Toolkit, add `gpus: all` to the worker in a Compose override and build with a CUDA PyTorch index, e.g. `docker compose build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128` (the image installs CPU wheels by default). GPU execution and memory behavior were not tested here; use concurrency 1 until measured. Models load once per worker. There is no fabricated completion-time estimate.

## Configuration

| Setting | Default | Purpose |
|---|---|---|
| `MAX_UPLOAD_MB` | 250 | Per-file upload ceiling |
| `MIN_DURATION_SECONDS` | 360 | Minimum clip duration, so an incident can be told apart from a pause |
| `MAX_DURATION_SECONDS` | 600 | Maximum clip duration |
| `INDIAN_MODEL_PATH` | models/uvh26_yolo11s.pt | IISc Indian-traffic detector; if the file is missing, only the general model runs |
| `INFERENCE_FPS` | 5 | Time-based model sampling |
| `MAX_PIXELS` | 8294400 | Maximum decoded frame area |
| `MAX_SAMPLES` | 6000 | Inference sample budget |
| `RETENTION_DAYS` | 7 | Video/evidence expiry, via Celery beat |
| `DEVICE` | cpu | cpu, cuda:0 or auto |
| `OCR_ENABLED` | true | Candidate plate OCR |
| `MODEL_DOWNLOAD_ALLOWED` | false | Fail clearly if weights are missing |
| `CORS_ORIGINS` | local origins | JSON list of permitted browser origins |
| `ANALYSIS_CONFIG` | config/analysis.json | Thresholds, weights and plate formats |

`config/analysis.json` holds the thresholds for uploaded footage; `config/simulation.json` holds the short-clip thresholds used by the fixtures and simulations. They contain congestion thresholds and causal weights. Each job snapshots this configuration and reports its version. Camera configuration is similarly snapshotted.

## Architecture

```mermaid
flowchart LR
  UI[React + TypeScript] --> API[FastAPI]
  API --> PG[(PostgreSQL)]
  API --> Redis[(Redis)]
  Redis --> Worker[Celery / LangGraph]
  Worker --> Models[YOLO + ByteTrack + EasyOCR]
  Worker --> Store[(Media and checkpoints)]
  Worker --> PG
  API -->|SSE progress and reports| UI
```

```mermaid
flowchart TD
  Upload[Validate and normalize] --> Track[Sample / detect / track]
  Track --> Motion[Calculate relative movement]
  Motion --> Congestion{Sustained congestion?}
  Congestion -->|No| Evidence[Generate representative evidence]
  Congestion -->|Yes| Rank[Generate and score candidates]
  Rank --> Reliable{Reliable vehicle cause?}
  Reliable -->|Yes| OCR[Plate detector / OCR consensus]
  Reliable -->|No| Evidence
  OCR --> Evidence
  Evidence --> Quality[Explain / quality check / persist]
  Quality --> Review[Human review and JSON export]
```

```
apps/api                 REST, SSE, review, retention deletion
apps/worker              Celery orchestration and retention scheduler
apps/web                 React routes, player, region editor, reviews
packages/vision          Video, model adapter, frame quality
packages/tracking        Motion and track summaries
packages/traffic_analysis Congestion metrics and temporal rules
packages/cause_attribution Candidate plugin and explainable scoring
packages/plate_recognition Plate localization and multi-frame OCR
packages/workflows       Conditional LangGraph investigation
packages/evaluation      Box matching and character metrics
packages/shared          Schemas, configuration, SQL models, storage
migrations               Alembic schema
fixtures / tests         Generated fixtures and verification
scripts / docs           Setup, evaluation, smoke tests and design notes
```

## API examples

Use the Vite/Compose origin, or port 8000 directly in native development:

```sh
curl -F 'file=@traffic.mp4' http://localhost:8000/api/v1/videos
curl -H 'Content-Type: application/json' -d '{"redact":true}' \
  http://localhost:8000/api/v1/videos/VIDEO_ID/analyze
curl -N http://localhost:8000/api/v1/jobs/JOB_ID/events
curl http://localhost:8000/api/v1/incidents/INCIDENT_ID/report.json -o report.json
curl -X PATCH -H 'Content-Type: application/json' \
  -d '{"action":"corrected","corrected_cause":"vehicle_blocking_lane","notes":"Reviewed manually"}' \
  http://localhost:8000/api/v1/incidents/INCIDENT_ID/review
```

OpenAPI JSON is generated at `http://localhost:8000/openapi.json`, with a self-contained API reference at `/docs`. The reference needs no third-party scripts. The stable report contract is in `packages/shared/schemas.py`.

Other endpoints include video listing/metadata, camera region GET/PUT, cancel/retry, timeline/evidence, immutable analysis media, review history, deletion, `/health`, `/ready`, `/api/v1/worker-health`, and `/api/v1/metrics`. Errors use `{ "error": { "code", "message", "details" } }`. Reports preserve computed findings; corrections are exported separately rather than silently rewriting model evidence.

## Tests and evaluation

```sh
make lint
make test
make build
uv run python scripts/generate_fixtures.py
uv run python scripts/evaluate.py
uv run python scripts/fetch_indian_sample.py --count 4
uv run python scripts/evaluate.py --indian-sample storage/datasets/uvh26 \
  --output storage/indian-evaluation.json
```

The committed [evaluation report](docs/evaluation-results.json) contains deterministic rule results and actual YOLO inference on four public UVH-26 Indian CCTV stills. The generic model achieved **56.25% detection precision and 50% recall at IoU 0.5** on that tiny, nonrepresentative sample. Unsupported autorickshaws are counted as misses. This is diagnostic evidence for fine-tuning, not a production benchmark. Source attribution and retrieval details are in [data sources](docs/data-sources.md).

Final local verification: **76 backend tests and 8 frontend tests passed**, together with Ruff, mypy, ESLint, TypeScript and the production build. See [verification details](docs/verification.md).

Tests inject explicit synthetic adapters only inside test code. Production has no mock inference or hard-coded incident path. Frontend tests cover validation, upload progress, job state, accepted/unreadable plates and manual corrections. Backend tests cover motion, congestion, scoring, OCR consensus, quality, schema validation, media normalization, upload/report/review/delete, failures, retries and checkpoints. Native smoke testing uses real Celery, PostgreSQL, Redis and model inference.

## Known limitations and next improvements

- Only the most severe congestion interval is reported. Camera motion, signal queues, shadow/occlusion, perspective and Indian mixed traffic can distort results.
- Autorickshaws and two-wheelers come from the IISc detector, which sometimes labels other vehicles as autorickshaws. Two detectors roughly double the CPU time.
- Vehicles parked on the road for the whole clip can look like a standstill. Draw road regions that leave out parking. Public still-image samples cannot validate incident causality.
- Collision, transverse lane blocking, roadwork, debris, potholes, flooding and signal failure require additional detectors/event evidence. Their schema/review categories exist; unsupported evidence returns unknown rather than fabricated detection.
- Motion and causal scores are heuristics, not calibrated probabilities. Drawn camera regions give more reliable direction than the automatic method, especially at junctions. Real enforcement or identification is outside scope.
- Plate localization/OCR is implemented, but real Indian plate exact-match/character accuracy is unmeasured. No inferred characters are filled in.
- Redaction covers detected non-selected boxes and may miss subjects. Source media stays unredacted. Local storage is encryption-ready through an abstraction, not encrypted by this code.
- The app is single-user and localhost-only by default. Add authentication, tenant isolation, TLS, encrypted storage and distributed quotas before hosting it for others.
- Long normalization stages use bounded subprocess timeouts; cancellation is cooperative. Tracking checkpoints are reusable, while later deterministic stages replay. Individual sampled inference is sequential, not batched.
- Full automatic training, a paid/optional LLM narrative provider and RAG are not included. The entire analysis works without them.

Highest-value next work: an Indian camera holdout dataset with temporal cause labels; a domain detector including autorickshaws and obstructions; plate-model validation; multi-incident reporting; calibrated uncertainty; and authenticated deployment hardening.

## Further documentation

[Findings and to-do](docs/findings-and-todo.md) · [Architecture](docs/architecture.md) · [Cause attribution](docs/cause-attribution.md) · [Plate recognition](docs/plate-recognition.md) · [Privacy/security](docs/privacy-and-security.md) · [Evaluation](docs/evaluation.md) · [Demo walkthrough](docs/demo-script.md) · [Data/model provenance](docs/data-sources.md)
