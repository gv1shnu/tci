# Traffic Cause Investigator

A local workspace for reviewing sustained traffic congestion in fixed-camera video. It presents tracked evidence and a suspected cause or `unknown` for human review.

![Investigation workspace](docs/screenshots/workspace.png)

Live showcase — https://www.vishnugandarapu.in/tci/

## Run locally

Install Python 3.12, uv, Node.js and Docker Compose. From the repository root, run

```bash
make install
make models
make up
```

See [the setup guide](docs/architecture.md) and the original deployment configuration in `docker-compose.yml` for service details. Run `make test` for Python and web tests and `make build` for the web build.

## How it works

The API queues video analysis for a worker. Detection, tracking and movement rules identify sustained queues and supporting evidence. A reviewer can confirm or correct the result.

## Known limits

Use six to ten minutes of fixed-camera footage. Without road regions, the app does not name a cause. Results are probabilistic and must not be the sole basis for enforcement or accusations. The local app has no multi-user authentication. Real-world cause accuracy remains unvalidated.

See [verification](docs/verification.md) and [simulation results](docs/sim3d.md) for tested cases and limits.

## Licence

No project licence has been selected. Ultralytics YOLO uses AGPL-3.0 or enterprise terms, which require a licensing decision before an MIT release. The IISc vehicle weights use Apache 2.0, the plate model is marked MIT, and the UVH-26 validation data uses CC BY 4.0. Rendered previews use credited CC BY 4.0 models and CC0 environment assets. See [data and model provenance](docs/data-sources.md) and [3D asset credits](docs/sim3d-assets.md) for authors, sources and attribution requirements.
