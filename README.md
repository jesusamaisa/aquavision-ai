# AquaVision AI

**Finds fish, crabs, shrimps, starfish and jellyfish in underwater video, follows every animal and counts it once.
Judged on recording sessions that the model has never seen.**

![Python](https://img.shields.io/badge/python-3.12-blue) ![YOLO](https://img.shields.io/badge/detector-YOLO11n-5b6b73) ![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-serving-005ced) ![License](https://img.shields.io/badge/license-AGPL--3.0-green)

A camera on the sea bed of a Danish strait, murky water, small animals. The project goes from the raw recordings to a
service that runs without a graphics card, and answers two questions on the way: how good is such a detector really,
and does enhancing the image help it?

![The demo page with the animals found in a video](docs/screenshot.jpg)

## What came out of it

Measured on 17 test videos from six recording sessions that were not used for training or for any choice.

| | |
|---|---:|
| Detection, mAP50 / mAP50-95 of the served model | 0.48 / 0.26 <br/><sub>mAP50 95% interval 0.33 to 0.63</sub> |
| The same model, if frames are split at random as in the original data set | 0.88 <br/><sub>looks great, means nothing</sub> |
| Tracking, HOTA / IDF1 / MOTA | 0.39 / 0.46 / 0.36 |
| Animals counted / really there | 60 / 84 |
| Time per frame on a laptop processor, 384 × 640 pixels | «MS» |
| Model file | 10.6 MB, no PyTorch needed |

Starfish and fish are found reliably, crabs and shrimps hardly at all: they have the colour of the sea bed.

![Average precision per class](reports/figures/per_class.png)

## The published split hides the problem

The camera does not move, so neighbouring frames are nearly the same picture.

- In the original **Brackish** split, frames were drawn at random: all 89 videos have frames in more than one part.
- **BrackishMOT** splits by video, but some videos were recorded seconds apart. Of 32 recording sessions, 12 are in
  both the training and the test part, with the same starfish at the same place.

Here, videos less than 30 minutes apart form one session, and a session is never divided. BrackishMOT replaced the
recording times by numbers; they were recovered by matching the boxes with the original annotations
([`split.py`](src/aquavision/split.py)).

![Two nearly identical frames from both sides of the official split, and the effect on the score](reports/figures/leakage.png)

Same model, same test frames: **0.89 mAP50 if training may use other frames of the test videos, 0.45 if it may not.** The
first number looks better and says nothing about a new dive.

| | Sessions | Videos | Frames | Animals |
|---|---:|---:|---:|---:|
| Training | 22 | 65 | 11,018 | 486 |
| Validation | 4 | 16 | 2,677 | 68 |
| Test | 6 | 17 | 2,923 | 84 |

## Does image enhancement help? Not here

Underwater pictures look green and flat, and enhancement makes them nicer for people. Six methods were tested twice: in
front of the finished detector, and with a detector trained on enhanced images.

![The same frame after every method](reports/figures/enhancement_examples.png)

![Accuracy of every method](reports/figures/enhancement.png)

- **None of them beats the plain image.** The best ones end up inside the range that three random seeds of the same
  model cover.
- **Enhancing only at test time usually hurts**, because the detector has never seen such colours. With FUnIE-GAN it
  finds next to nothing.
- **Validation alone would have been misleading.** Retinex had the best validation score of all methods
  (mAP50 0.46 against 0.39 without enhancement) and one of the worst test scores. Four validation sessions are too
  few to pick a winner from small differences.

## Bigger models did not help either

| Model | Input | mAP50 validation | mAP50 test | Test, 95% interval |
|---|---:|---:|---:|---:|
| **YOLO11n**, three seeds | 640 | 0.39 / 0.44 / 0.35 | 0.48 / 0.45 / 0.42 | 0.33 to 0.63 (first seed) |
| YOLO11n | 960 | 0.46 | 0.46 | 0.31 to 0.54 |
| YOLO11s, 3.6 times the parameters | 640 | 0.38 | 0.44 | 0.29 to 0.52 |
| YOLO26n | 640 | 0.45 | 0.45 | 0.31 to 0.56 |
| YOLOv8s | 640 | 0.36 | 0.37 | 0.26 to 0.51 |

Changing only the random seed moves the score by up to 0.1, as much as changing the model. The small YOLO11n with
640 pixels is served because nothing beats it clearly and it is the cheapest. More sessions would help more than more
parameters. Training runs for a fixed 15 epochs and the last checkpoint is used, so no result profits from picking a
lucky epoch.

## Tracking and counting

Every animal keeps a number while it is visible, and the number of confirmed tracks is the count. The tracker is
written from scratch in [`tracker.py`](src/aquavision/tracker.py): a Kalman filter predicts where each animal should
be, the Hungarian algorithm assigns the detections. All settings were searched on the validation videos.

| Tracker | HOTA | IDF1 | MOTA | Identity switches |
|---|---:|---:|---:|---:|
| One stage (SORT): confident detections only | 0.37 | 0.42 | 0.32 | 40 |
| **Two stages (ByteTrack)**: weak detections get a second chance | 0.39 | 0.46 | 0.36 | 39 |
| Two stages, default settings (used by the service) | 0.39 | 0.47 | 0.34 | 22 |
| For comparison: ByteTrack of Ultralytics, default settings | 0.37 | 0.44 | 0.31 | 21 |

The second chance helps: a fish that fades in murky water keeps its number. Searching 54 settings on the validation
videos did not pay off on the test videos, so the service keeps the defaults. The comparison with another
implementation is there to catch mistakes in this one.

**Counting is the weak spot.** The tuned tracker reports 60 animals where the annotations have 84, and is off by 3.4 animals
per video on average. Many small fish in a shoal are missed (32 reported, 53 there), while too many large fish are reported (10 instead of 6).
Tracking cannot repair what the detector does not see.

## Running it

```bash
docker compose up --build        # http://127.0.0.1:8000
```

or without Docker, with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --no-dev                 # without PyTorch and Ultralytics
uv run --no-dev uvicorn --factory aquavision.api:create_app
```

```bash
curl -F file=@src/aquavision/static/samples/frame.jpg http://127.0.0.1:8000/api/v1/detect
```

| Endpoint | |
|---|---|
| `POST /api/v1/detect` | Boxes, classes and confidences for a JPEG or PNG |
| `POST /api/v1/videos` | Queues a video and returns a job number |
| `GET /api/v1/jobs/{id}` | Progress, then the tracks and the number of animals per class |
| `GET /api/v1/statistics` | Animals counted over all videos |
| `POST /api/v1/enhance` | The image after one of the enhancement methods |
| `GET /api/v1/model`, `/api/v1/health`, `/metrics` | Model details, health check, Prometheus |

«RUNTIME»

**Monitoring.** `docker compose --profile monitoring up` adds Prometheus and Grafana (port 3000). Nobody labels images in
production, so accuracy cannot be watched. An alarm goes off when the images become darker or brighter than nearly
all training images.

## How it works

```mermaid
flowchart LR
    V[Video] --> F[Frame<br/>at most 960 px wide]
    F --> D[YOLO11n<br/>ONNX Runtime]
    D --> K[Kalman filter<br/>where should it be?]
    K --> A1[Match confident<br/>detections]
    A1 --> A2[Second chance with<br/>weak detections]
    A2 --> C[One number per animal<br/>class by majority]
    C --> DB[(SQLite)]
    DB --> P[Demo page and API]
```

| Written here | Taken from a library |
|---|---|
| Session split, enhancement methods, decoding of the network output, Kalman filter, both tracker variants, job queue, confidence intervals | Network architecture and training loop (Ultralytics), FUnIE-GAN weights, mAP (pycocotools), HOTA, IDF1 and MOTA (TrackEval) |

## Reproduce the results

Needs a graphics card with 6 GB. All trainings together take about five and a half hours.

```bash
uv sync --extra train
uv run --extra train aquavision download       # 1 GB
uv run --extra train aquavision prepare        # one image folder per enhancement method
uv run --extra train aquavision train-all --parallel 1
uv run --extra train aquavision report-models
uv run --extra train aquavision export yolo11n
uv run --extra train aquavision report-serving yolo11n
uv run --extra train aquavision figures
uv run --extra train pytest
```

[`configs/split.json`](configs/split.json) holds the session of every video; `aquavision split` creates it again.

## Limits

- **One place, one camera.** All videos come from the same spot in the Limfjord. Another harbour would need new data.
- **Few test animals.** 84 animals in 6 sessions, of which one is a shrimp and three are jellyfish. Their class scores
  are anecdotes. The intervals resample sessions and are wide for this reason.
- **Crabs and shrimps are mostly missed.** They look like the sea bed and need more training material.
- **Sessions are a rule of thumb.** Nine videos have no recording time and were placed by the similarity of the
  sea bed, which is right for 90% of the videos with a known time.
- **One worker.** Videos are processed one after the other in the API process, and there is no login.

## Licences

Code: [AGPL-3.0](LICENSE), because the detector is trained with Ultralytics, which has this licence. Recordings:
[BrackishMOT](https://www.vap.aau.dk/brackishmot) by Aalborg University, CC BY-SA 4.0. The two samples on the demo page
come from it.

> M. Pedersen et al. *BrackishMOT: The Brackish Multi-Object Tracking Dataset.* SCIA 2023.
> M. Pedersen et al. *Detection of Marine Animals in a New Underwater Dataset with Varying Visibility.* CVPR Workshops 2019.
