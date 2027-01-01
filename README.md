# AquaVision AI

**Finds fish, crabs, shrimps, starfish and jellyfish in underwater video, follows every animal and counts it once.
Judged on recording sessions that the model has never seen.**

![Python](https://img.shields.io/badge/python-3.12-blue) ![YOLO](https://img.shields.io/badge/detector-YOLO11n-5b6b73) ![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-serving-005ced) ![FastAPI](https://img.shields.io/badge/FastAPI-service-009688) ![License](https://img.shields.io/badge/license-AGPL--3.0-green)

A camera on the sea bed of a Danish strait, murky water, small animals. This project goes from the raw recordings to a
service that runs without a graphics card, and answers two questions on the way: how good is such a detector really,
and does enhancing the image help it?

![The demo page with the animals found in a video](docs/screenshot.jpg)

**Contents:** [What it does](#what-it-does) · [Results](#results) · [The recordings](#the-recordings) ·
[The published split hides the problem](#the-published-split-hides-the-problem) · [The detector](#the-detector) ·
[Where it fails](#where-it-fails) · [Image enhancement](#does-image-enhancement-help-not-here) ·
[Tracking and counting](#tracking-and-counting) · [The service](#the-service) · [Running it](#running-it) ·
[Reproducing the results](#reproducing-the-results) · [Project layout](#project-layout) ·
[Design decisions](#design-decisions) · [Limits](#limits)

## What it does

An underwater camera records for hours, and somebody has to watch all of it. This program watches the recordings and
answers: which animals passed, when, and how many were there?

- **Image:** boxes, classes and confidences for a photo, with a slider for the confidence.
- **Video:** every animal gets a number that it keeps while it is visible. The result is a count per class, a timeline
  of who was visible when, and a download as CSV or JSON.
- **Enhancement:** six classical and one learned method to make underwater pictures clearer, and a measurement of what
  they do to the detector.
- **Service:** HTTP API, demo page, background jobs, a database, metrics, Docker image. About 11 MB of model, no PyTorch.

## Results

Measured on 17 test videos from six recording sessions that were not used for training or for any choice.

| | |
|---|---:|
| Detection, mAP50 / mAP50-95 of the served model | 0.48 / 0.26 <br/><sub>mAP50 95% interval 0.33 to 0.63</sub> |
| The same model, if frames are split at random as in the original data set | 0.88 <br/><sub>looks great, means nothing</sub> |
| At the confidence the service uses: precision / recall / F1 | 0.80 / 0.45 / 0.57 |
| Tracking, HOTA / IDF1 / MOTA | 0.39 / 0.46 / 0.36 |
| Animals counted / really there | 60 / 84 |
| Time per frame on a laptop processor, 384 × 640 pixels | about 50 ms |
| Model file | 10.6 MB |

In short: what it reports is mostly right, but it overlooks a lot. Starfish and large fish are found reliably, crabs
and shrimps hardly at all.

## The recordings

[BrackishMOT](https://www.vap.aau.dk/brackishmot) by Aalborg University: 98 short videos from a fixed camera in the
Limfjord, 15 frames per second, with a box and an identity for every animal. It is one of the few underwater
data sets in which animals can be counted and not only detected.

| | Training | Validation | Test |
|---|---:|---:|---:|
| Recording sessions | 22 | 4 | 6 |
| Videos | 65 | 16 | 17 |
| Frames | 11,018 | 2,677 | 2,923 |
| Small fish | 341 | 46 | 53 |
| Crabs | 72 | 7 | 11 |
| Starfish | 37 | 6 | 10 |
| Fish | 23 | 5 | 6 |
| Jellyfish | 9 | 1 | 3 |
| Shrimps | 4 | 3 | 1 |
| Brightness (gray value 0 to 255), median | 115 | 126 | 109 |

What the numbers say before any training ([`explore.py`](src/aquavision/explore.py)):

- **Classes are very uneven.** There are 341 small fish and 4 shrimps to learn from.
- **Animals are tiny.** In the picture that the network sees, half of the crabs are smaller than 23 × 23 pixels.
- **One shrimp and three jellyfish** are in the test videos. Their scores describe these animals, not a class. The
  comparison of methods therefore also uses a score over the four common classes.

## The published split hides the problem

The camera does not move, so neighbouring frames are nearly the same picture.

- In the original **Brackish** split, frames were drawn at random: all 89 videos have frames in more than one part.
- **BrackishMOT** splits by video, but some videos were recorded seconds apart. Of 32 recording sessions, 12 are in
  both the training and the test part, with the same starfish at the same place.

Here, videos less than 30 minutes apart form one session, and a session is never divided. BrackishMOT replaced the
recording times by numbers; they were recovered by matching the boxes with the original annotations
([`split.py`](src/aquavision/split.py)).

![Two nearly identical frames from both sides of the official split, and the effect on the score](reports/figures/leakage.png)

Same model, same test frames: **0.89 mAP50 if training may use other frames of the test videos, 0.45 if it may not**
(mean of two and three training runs). The first number looks better and says nothing about a new dive. Everything else
on this page uses the harder, honest split.

## The detector

A detector of the YOLO family, pretrained on everyday photos and trained on 2,227 frames (every fifth frame, because
neighbours add training time but hardly any information). Every run uses the same recipe: 15 epochs, 640 pixels,
batches of 16, the usual augmentation of Ultralytics, and **the last checkpoint instead of the best one**. The epoch
with the best validation score mostly follows noise here, because the validation videos show one jellyfish and three
shrimps, and those two classes are a third of the average.

| Model | Input | mAP50 validation | mAP50 test | Test, 95% interval |
|---|---:|---:|---:|---:|
| **YOLO11n**, three seeds | 640 | 0.39 / 0.44 / 0.35 | 0.48 / 0.45 / 0.42 | 0.33 to 0.63 (first seed) |
| YOLO11n | 960 | 0.46 | 0.46 | 0.31 to 0.54 |
| YOLO11s, 3.6 times the parameters | 640 | 0.38 | 0.44 | 0.29 to 0.52 |
| YOLO26n | 640 | 0.45 | 0.45 | 0.31 to 0.56 |
| YOLOv8s | 640 | 0.36 | 0.37 | 0.26 to 0.51 |

Changing only the random seed moves the score by up to 0.1, as much as changing the model. The small YOLO11n with
640 pixels is served because nothing beats it clearly and it is the cheapest. **Without the three seeds, this table would
have invited a wrong conclusion.** The intervals come from drawing whole sessions again and again
([`evaluate.py`](src/aquavision/evaluate.py)), because frames of one session are not independent of each other.

## Where it fails

![Average precision per class and the size of the animals](reports/figures/per_class.png)

![What happens to the animals of every class](reports/figures/mistakes.png)

Every annotated box of the test frames was compared with the answer of the served model at its usual confidence of 0.25
([`errors.py`](src/aquavision/errors.py)):

- **Most mistakes are overlooked animals**, not confusions: 675 of 1,424 boxes are missed, 31 get the wrong class.
- **Crabs are the hard case.** 86% are missed although training has 72 of them. They are the smallest animals and
  hard to tell from the sea bed.
- **The shrimp is called a small fish.** With four shrimps in training, this was to be expected.
- **What is reported can be trusted:** four of five detections are correct, and of 229 reported starfish only one is not.

## Does image enhancement help? Not here

Underwater pictures look green and flat, and enhancement makes them nicer for people. Six methods were tested twice: in
front of the finished detector, and with a detector trained on enhanced images.

![The same frame after every method](reports/figures/enhancement_examples.png)

| Method | Idea | Picture quality (UCIQE) | mAP50, only at test time | mAP50, also in training |
|---|---|---:|---:|---:|
| none | | 0.35 | 0.48 | 0.48 |
| Gray world | the average colour should be gray | 0.28 | 0.35 | 0.47 |
| White balance | the brightest pixels should be white | 0.35 | 0.40 | 0.38 |
| CLAHE | more contrast in every region | 0.34 | 0.29 | 0.45 |
| Gamma | the same brightness for every picture | 0.34 | 0.46 | 0.45 |
| Retinex | divide out the uneven light | 0.32 | 0.17 | 0.33 |
| FUnIE-GAN | a network trained to restore underwater photos | **0.39** | 0.00 | 0.32 |

![Accuracy of every method](reports/figures/enhancement.png)

- **None of them beats the plain image.** The best ones end up inside the range that three random seeds of the same
  model cover.
- **Nicer is not better.** FUnIE-GAN gets the highest quality score of all and leaves the detector nearly blind.
- **Enhancing only at test time usually hurts**, because the detector has never seen such colours.
- **Validation alone would have been misleading.** Retinex had the best validation score of all methods
  (mAP50 0.46 against 0.39 without enhancement) and one of the worst test scores. Four validation sessions are too
  few to pick a winner from small differences.

The service therefore detects on the original picture. “View as” on the demo page only changes what you see.

## Tracking and counting

Every animal keeps a number while it is visible, and the number of confirmed tracks is the count. The tracker is
written from scratch in [`tracker.py`](src/aquavision/tracker.py):

1. A **Kalman filter** predicts where each animal should be in the next frame.
2. Confident detections are assigned to the predictions with the **Hungarian algorithm**.
3. Animals without a partner get a **second chance with weak detections**, the idea of ByteTrack. A fish in murky water
   is often still detected, only with less confidence.
4. A new animal is counted after two hits, and a lost one is remembered for 30 frames (two seconds). Its class is
   decided by a vote over all frames.

| Tracker | HOTA | IDF1 | MOTA | Identity switches |
|---|---:|---:|---:|---:|
| One stage (SORT): confident detections only | 0.37 | 0.42 | 0.32 | 40 |
| **Two stages (ByteTrack)** | 0.39 | 0.46 | 0.36 | 39 |
| Two stages, default settings (used by the service) | 0.39 | 0.47 | 0.34 | 22 |
| For comparison: ByteTrack of Ultralytics, default settings | 0.37 | 0.44 | 0.31 | 21 |

The second chance helps. Searching 81 settings on the validation videos did not pay off on the test videos, so the
service keeps the defaults. The comparison with another implementation is there to catch mistakes in this one.

**Counting is the weak spot.** The tuned tracker reports 60 animals where the annotations have 84, and is off by 3.4
animals per video on average. Many small fish in a shoal are missed (32 reported, 53 there), while too many large fish
are reported (10 instead of 6). Tracking cannot repair what the detector does not see.

## The service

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
    D -.-> M[Prometheus] -.-> G[Grafana]
```

| Endpoint | |
|---|---|
| `POST /api/v1/detect` | Boxes, classes and confidences for a JPEG or PNG |
| `POST /api/v1/videos` | Queues a video and returns a job number |
| `GET /api/v1/jobs/{id}` | Progress, then the tracks, the boxes per frame and the number of animals per class |
| `GET /api/v1/jobs/{id}/tracks.csv` | One row per animal: number, class, first and last second |
| `GET /api/v1/statistics` | Animals counted over all videos |
| `POST /api/v1/enhance` | The image after one of the enhancement methods |
| `GET /api/v1/model`, `/api/v1/health`, `/metrics` | Model details, health check, Prometheus |

```bash
curl -F file=@src/aquavision/static/samples/frame.jpg http://127.0.0.1:8000/api/v1/detect
```

```json
{"width": 960, "height": 540, "inference_ms": 67.7, "counts": {"crab": 1, "fish": 1, "starfish": 1},
 "objects": [{"class_name": "fish", "confidence": 0.696, "box": [0.3, 414.5, 113.8, 539.7]}, "…"]}
```

**Uploads are not trusted.** Size and number of pixels are limited before anything is unpacked, the file name of the
client is never used, and videos are deleted after processing. If too many videos are waiting, the service answers 503
with a time to try again.

**Speed.** Median time for one image on an Intel Core i5-13500H, without a graphics card and with the usual programs
open in the background, from the decoded picture to the final boxes:

| Processor threads | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| Milliseconds | 118 | 73 | **52** | 125 | 271 |

More threads were not faster: this processor has four fast cores, and the slower ones also work for the other programs.
The service therefore uses four threads, which is enough for about 19 pictures per second; the recordings have 15. A version with 8-bit
numbers is 6 MB smaller, but it loses 0.03 mAP50 and was not clearly faster, so it is not used.

**Monitoring.** Nobody labels images in production, so accuracy cannot be watched. The service records brightness and
contrast of the incoming images instead, and an alarm goes off when they become darker or brighter than nearly all
training images: a dirty lens or a failing lamp shows up there first.

Settings are environment variables:

| Variable | Default | |
|---|---|---|
| `AQUAVISION_MODEL_PATH` | `models/detector.onnx` | The model to serve |
| `AQUAVISION_ENHANCER` | `none` | Enhancement before detection |
| `AQUAVISION_THREADS` | `4` | Processor threads for one image |
| `AQUAVISION_MAX_IMAGE_MB`, `AQUAVISION_MAX_VIDEO_MB` | 20, 200 | Upload limits |
| `AQUAVISION_MAX_VIDEO_FRAMES` | 3000 | Longest video |
| `AQUAVISION_STORAGE_DIR` | `data/service` | Database and uploads |

## Running it

```bash
docker compose up --build        # http://127.0.0.1:8000
```

With `docker compose --profile monitoring up`, Prometheus (port 9090) and Grafana (port 3000) start as well.

Without Docker, with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --no-dev                 # without PyTorch and Ultralytics
uv run --no-dev uvicorn --factory aquavision.api:create_app
```

One video file from the command line:

```bash
uv run --no-dev aquavision track src/aquavision/static/samples/clip.webm --output tracks.json
```

Tests and style, also run by [GitHub Actions](.github/workflows/ci.yml) on every push:

```bash
uv sync
uv run pytest
uv run ruff check .
```

The tests cover the geometry of boxes and letterboxing, births, gaps and identities of tracks, the rule that no session
is divided, the scores against hand-made examples, and the API with a real model, broken files and full queues.

## Reproducing the results

Needs a graphics card with 6 GB. All 15 trainings together take about five and a half hours.

```bash
uv sync --extra train
uv run --extra train aquavision download        # 1 GB
uv run --extra train aquavision explore         # reports/dataset.json
uv run --extra train aquavision export-funie    # the pretrained enhancement network
uv run --extra train aquavision prepare         # one image folder per enhancement method
uv run --extra train aquavision train-all --parallel 1
uv run --extra train aquavision report-models   # detection, enhancement, picture quality
uv run --extra train aquavision export yolo11n
uv run --extra train aquavision report-serving yolo11n   # mistakes, speed, tracking
uv run --extra train aquavision figures
uv run --extra train pytest
```

[`configs/split.json`](configs/split.json) holds the session of every video; `aquavision split` creates it again. Every
number on this page comes from a file in [`reports/`](reports).

## Project layout

```text
configs/split.json        session and part of every video
models/detector.onnx      the served model
monitoring/               Prometheus rules, Grafana dashboard
reports/                  all measurements as JSON, and the figures
src/aquavision/
  download.py dataset.py  fetch the recordings, write training images and labels
  split.py                recover recording times, build sessions, assign them to parts
  explore.py              animals, box sizes and light
  enhance.py funie.py     enhancement methods
  quality.py              picture quality without a reference
  experiments.py train.py the 15 trainings
  evaluate.py errors.py   mAP with intervals over sessions, kinds of mistakes
  tracker.py              Kalman filter and two-stage matching
  tracking_eval.py        HOTA, IDF1, MOTA and counting
  export.py detector.py   ONNX and INT8 export, decoding of the network output
  video.py jobs.py        pipeline for a file, job queue and database
  api.py monitoring.py    HTTP service and metrics
  static/                 demo page and two samples
tests/
```

| Written here | Taken from a library |
|---|---|
| Session split, enhancement methods, decoding of the network output, Kalman filter, both tracker variants, job queue, confidence intervals, error analysis | Network architecture and training loop (Ultralytics), FUnIE-GAN weights, mAP (pycocotools), HOTA, IDF1 and MOTA (TrackEval) |

## Design decisions

- **ONNX Runtime instead of PyTorch in the service.** The image stays small and starts fast, and training packages with
  their own licences and updates stay out of production.
- **SQLite and one worker thread instead of PostgreSQL, Redis and Celery.** One video already keeps the processor busy,
  so a second worker would only make both slower. The store is one class and can be replaced when there are more
  machines than one.
- **Input of 384 × 640 pixels instead of a square.** The videos are 16:9; a square would spend 40% of the work on gray
  padding.
- **The same preparation in training and service.** Pictures are reduced to 960 pixels before anything else happens,
  because filters such as CLAHE give other results at other sizes.
- **A page without a build step.** Three views and a canvas do not need a framework.
- **No litter detection.** The recordings show animals only. A model for litter needs a data set of its own.

## Limits

- **One place, one camera.** All videos come from the same spot in the Limfjord. Another harbour would need new data.
- **Few test animals.** 84 animals in 6 sessions. The intervals resample sessions and are wide for this reason.
- **Crabs and shrimps are mostly missed.** Shrimps need more training material. For crabs, a closer look at image parts
  in full resolution is the next thing to try.
- **Sessions are a rule of thumb.** Nine videos have no recording time and were placed by the similarity of the
  sea bed, which is right for 90% of the videos with a known time.
- **An animal that leaves and comes back is counted twice.** Nothing in the picture tells two small fish apart.
- **One worker, no login.** The service is meant for one machine and a trusted network.

## Licences

Code: [AGPL-3.0](LICENSE), because the detector is trained with Ultralytics, which has this licence. Recordings:
[BrackishMOT](https://www.vap.aau.dk/brackishmot) by Aalborg University, CC BY-SA 4.0. The two samples on the demo page
come from it.

> M. Pedersen et al. *BrackishMOT: The Brackish Multi-Object Tracking Dataset.* SCIA 2023.
> M. Pedersen et al. *Detection of Marine Animals in a New Underwater Dataset with Varying Visibility.* CVPR Workshops 2019.
> M. J. Islam et al. *Fast Underwater Image Enhancement for Improved Visual Perception.* IEEE RA-L 2020 (FUnIE-GAN).
> M. Yang, A. Sowmya. *An Underwater Color Image Quality Evaluation Metric.* IEEE TIP 2015 (UCIQE).
> Y. Zhang et al. *ByteTrack: Multi-Object Tracking by Associating Every Detection Box.* ECCV 2022.
