# HairSense

[![CI](https://github.com/arnavked/HairSense/actions/workflows/ci.yml/badge.svg)](https://github.com/arnavked/HairSense/actions/workflows/ci.yml)

**From a face photo to hairstyle ideas you can explain to your barber.**

HairSense is a prototype for a photo-based face-shape and hairstyle recommendation tool. It explores how facial landmarks and proportions can support hairstyle suggestions, while making the reasoning behind those suggestions clear. The project is still being validated: the current real-photo results are exploratory and are not a measure of production accuracy.

**Live demo:** <https://hairsense-k7j2.onrender.com/> (free Render instance; the first request after inactivity may take a while to start).

[Why HairSense](#-why-hairsense) · [How it works](#-how-it-works) · [Current status](#-current-status) · [Run locally](#-run-locally) · [Project layout](#-project-layout) · [Roadmap](#-roadmap)

## 🎯 Why HairSense?

Choosing a haircut can be difficult when it is unclear how a style might work with your face shape, hair texture, or maintenance preferences. HairSense is designed to connect those choices into one understandable flow:

- Start with a face photo and check whether it is suitable for analysis.
- Estimate face shape from measurable facial proportions.
- Combine the result with hair texture and maintenance preferences supplied by the user.
- Explain why a style may fit and turn the selected idea into useful barber instructions.

The goal is decision support, not a rating of someone's appearance. Face-shape categories have fuzzy boundaries, so the project prioritizes clear data, visible limitations, and understandable results over claiming certainty.

## 🧭 How it works

The repository contains both the computer-vision/model pipeline and a working V1 application flow: a FastAPI backend and a browser frontend that takes a photo through quality checks, face-shape classification, recommendation scoring, explanations, and a barber sheet. The classifier and real-photo validation remain exploratory.

```mermaid
flowchart LR
    A[Photo] --> B[Image quality checks]
    B --> C[MediaPipe face landmarks]
    C --> D[Geometric features]
    D --> E[Face-shape classifier]
    E --> F[Shape and class probabilities]
    F --> G[Recommendation flow]
    H[Hair texture and maintenance<br/>chosen by the user] --> G
    I[Hairstyle catalog] --> G
    G --> J[Ranked hairstyle ideas]
    J --> K[Explanation]
    J --> L[Barber instructions]

    classDef prototype fill:#eaf3ff,stroke:#3975a8,color:#172b4d
    classDef inprogress fill:#fff4d6,stroke:#c78b16,color:#4b3600
    class A,B,C,D,E,F prototype
    class G,H,I,J,K,L inprogress
```

The V1 application assembles the full flow: `POST /api/analyze-photo` runs the quality check and classifier, `POST /api/recommend` scores the catalog, `POST /api/explain` builds the explanation, and `GET /api/barber-sheet/{style_id}` returns barber instructions.

### The analysis pipeline

1. **Check the photo.** The quality-check module can flag blur, poor lighting, a small or cropped face, multiple faces, and excessive head pose.
2. **Find the face.** MediaPipe FaceLandmarker extracts facial landmarks from the image.
3. **Measure proportions.** HairSense derives six geometric features: face aspect ratio, jaw-to-cheek ratio, forehead-to-cheek ratio, jaw-to-forehead ratio, chin angle, and cheek prominence.
4. **Estimate the face shape.** The classifier returns a label and class probabilities. The six project labels are `oval`, `round`, `square`, `oblong`, `heart`, and `diamond`.
5. **Use personal preferences.** In the planned product flow, the user chooses their hair texture and how much maintenance they prefer. Those inputs are not inferred from the face photo.
6. **Connect the result to hairstyles.** The backend scores the structured hairstyle catalog, explains the match, and generates a barber sheet, and the browser frontend presents the whole flow.

## 🧪 Current status

| Area | What is in the repository |
|---|---|
| Face landmarks | MediaPipe Tasks-based face detection and landmark extraction. |
| Image quality | A quality checker for blur, lighting, face count, crop/size, and head pose. |
| Face features | Six geometric measurements derived from landmarks. |
| Six-class model | An ONNX classifier baseline trained on synthetic feature distributions. Its synthetic score does not predict accuracy on real photos. |
| Five-class real-photo pilot | A feature-only experiment using the uploaded Heart, Oblong, Oval, Round, and Square dataset. |
| Label review | Scripts to prepare a blind review packet and summarize agreement after human reviewers complete it. |
| Hairstyle guidance | A JSON hairstyle catalog, weighted recommendation scorer, template explanations, optional LLM polishing, and a barber-sheet generator. |
| Backend API | FastAPI endpoints for health, catalog, photo analysis, recommendations, explanations, and barber sheets. |
| Frontend | A static browser app covering landing, upload, quality-failure, questions, results, style detail, and barber sheet screens, with keyboard navigation, screen-reader announcements, reduced-motion support, and an in-app privacy notice. |
| Tests | Pytest coverage for API, end-to-end flow, recommendations, explanations, barber sheets, quality checks, landmarks, the classifier, and static frontend integrity. |

> **Status caveat:** the V1 app is assembled and tested locally, but the served classifier is still the synthetic-data baseline. The five-class real-photo pilot and the open validation work below are what stand between this prototype and a validated product.

### What the pilot results mean

The five-class pilot scored **56.6% accuracy**, **56.5% balanced accuracy**, and **55.7% macro F1** on 999 images from the dataset's supplied test folder. This is a useful diagnostic baseline, not a reliable estimate of performance on new people: the source has no subject IDs or annotation history, and the test errors have already been inspected. See [the full pilot report](data/face_shape_exploratory_results.md).

The supplied dataset covers five classes and contains no Diamond examples. A real-data six-class model still needs Diamond images, clearer labels, and an untouched subject-disjoint evaluation set. The current blind review packet is a training-label audit; it is not that evaluation set.

## 🚀 Run locally

### 1. Set up Python

Use Python 3.10 or newer. Runtime dependencies are pinned in `requirements.txt`; test and lint tools are in `requirements-dev.txt`.

```bash
git clone https://github.com/arnavked/HairSense.git
cd HairSense
python -m venv .venv
```

Activate the environment and install dependencies:

```bash
# macOS / Linux / Git Bash
source .venv/bin/activate

# Windows PowerShell
\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# For development and tests:
python -m pip install -r requirements-dev.txt

# For training/evaluation scripts (scikit-learn, skl2onnx, ONNX):
python -m pip install -r requirements-training.txt
```

The API runtime intentionally excludes the training-only packages to keep the Docker image smaller.

### 2. Download the MediaPipe model

The face landmark extractor expects `models/face_landmarker.task`. With Bash, run:

```bash
bash scripts/download_models.sh
```

In Windows PowerShell, download it directly:

```powershell
New-Item -ItemType Directory -Force models
Invoke-WebRequest `
  -Uri "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" `
  -OutFile "models/face_landmarker.task"
```

### 3. Generate the six-class synthetic baseline

Install `requirements-training.txt` first, then run:

```bash
python scripts/train_face_shape_classifier.py
```

This writes an ONNX model and metadata under `models/`. The generated training and holdout examples are synthetic geometric feature vectors; this command does not train on face photos. The repository already includes the generated `models/face_shape_classifier.onnx`, so you can skip this step unless you want to retrain.

### 4. Run the app

Start the FastAPI backend (it also serves the static frontend at `/`):

```bash
uvicorn api.app:app --reload --port 8000
```

Open <http://localhost:8000> for the frontend, or <http://localhost:8000/docs> for the interactive API docs. The backend requires `models/face_landmarker.task` and `models/face_shape_classifier.onnx`.

Run the test suite:

```bash
python -m pytest tests -q
```

#### Configuration

The API reads a few optional environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `HAIRSENSE_RATE_LIMIT_MAX` | `30` | Requests allowed per client per window. |
| `HAIRSENSE_RATE_LIMIT_WINDOW` | `60` | Rate-limit window in seconds. |
| `HAIRSENSE_REDIS_URL` | unset | Redis URL for shared rate limiting across workers/replicas (for example `redis://redis:6379/0`). Falls back to the in-process limiter if unset or unreachable. |
| `HAIRSENSE_ALLOWED_ORIGINS` | `http://localhost:8000,http://127.0.0.1:8000` | Comma-separated CORS origins. |
| `HAIRSENSE_TRUST_PROXY` | unset | Set to `1` only behind a trusted reverse proxy that sets `X-Real-IP` or appends to `X-Forwarded-For`. |
| `HAIRSENSE_FORCE_HTTPS` | on when `RENDER` is set | Set to `1` to redirect requests that the proxy reports as `X-Forwarded-Proto: http` to HTTPS. |
| `GEMINI_API_KEY` | unset | Turns on "Preview this cut on me". With the visitor's consent their photo is sent to Google Gemini; each preview is billed. |
| `HAIRSENSE_TRYON_DAILY_LIMIT` | `50` | Previews allowed for all visitors together in any 24 hours. |
| `HAIRSENSE_LLM_API_KEY` | unset | Enables opt-in LLM explanation polishing when set. |
| `HAIRSENSE_LLM_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible API base URL. |
| `HAIRSENSE_LLM_MODEL` | `gpt-4o-mini` | Chat-completions model name. |
| `HAIRSENSE_LLM_TIMEOUT_SECONDS` | `8` | LLM request timeout. |
| `HAIRSENSE_LLM_MAX_TOKENS` | `300` | Maximum response tokens. |

The rate limiter defaults to a per-process in-memory window. Set `HAIRSENSE_REDIS_URL` to share limits across uvicorn workers or replicas; the Redis backend uses an atomic Lua script and falls back to the in-process limiter (logging a warning) if Redis is unreachable.

LLM polishing is off by default. When enabled, only the face-shape label, hair texture, maintenance preference, style name/description, and compatibility percentage are sent; photos and landmarks are never sent to the LLM provider. (The separate haircut preview does send the photo to Google, only after the visitor agrees.) Any provider error, timeout, or malformed response falls back to the deterministic template explanation. `/health` reports whether the active mode is `llm` or `template`, the active `rate_limit_backend` (`memory` or `redis`), and includes the classifier's `training_data_source` and `real_photo_validation` status so the current synthetic baseline is not mistaken for a validated model.

#### Run with Docker

```bash
docker build -t hairsense .
docker run --rm -p 8000:8000 hairsense
```

The image runs as an unprivileged user and includes a `/health` healthcheck. The model files under `models/` are baked into the image; local datasets, test fixtures, and generated outputs are excluded via `.dockerignore`. Copy `.env.example` to `.env` if you need to override the defaults (the app reads environment variables directly; Docker users can pass them with `--env-file .env`). Set `WEB_CONCURRENCY` to run multiple uvicorn workers; pair it with `HAIRSENSE_REDIS_URL` so the workers share one rate-limit quota.

#### Deploy behind HTTPS

`docker-compose.yml` and `deploy/nginx.conf` provide a starting point: nginx terminates TLS, redirects HTTP to HTTPS, sets HSTS and a content security policy, caps uploads at 12 MB, and forwards to the app over the internal network. Place certificates in `deploy/certs/` (git-ignored) and replace `example.com` in the config. The app also sets baseline security headers, HSTS, and a content security policy itself, and marks API responses `Cache-Control: no-store`, so a managed host without nginx still gets those protections.

```bash
docker compose up -d --build
curl https://your-domain.example/health
```

See [deploy/README.md](deploy/README.md) for certificate, DNS, and operational notes. CI builds the image and smoke-tests the container. The compose/nginx stack has not been deployed from this repository; the managed Render deployment above is live.

#### Deploy to a managed host

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/arnavked/HairSense)

For a quick public deployment without managing a server, use the included [render.yaml](render.yaml) blueprint. Push the repository to GitHub, then open the button above or in Render choose **New → Blueprint**, select the repository, and apply it. Render builds the Dockerfile, provisions a free Key Value instance, wires `HAIRSENSE_REDIS_URL`, and serves the app over HTTPS. The Docker image honors the `PORT` variable that Render injects.

Free plans sleep after inactivity, so the first request after a pause is slow while MediaPipe loads, and the 512 MB free instance may be too small for CV inference. For production traffic, use a paid instance with at least 2 GB of memory or the compose/nginx stack on a VPS.

After the service is live, verify it with the deployment smoke test:

```bash
python scripts/smoke_test_deployment.py https://your-service.onrender.com
```

The script checks `/health`, the frontend, the catalog API, cache/security headers, and the reported model provenance. Add `--check-http-redirect` for an HTTPS deployment that also serves port 80.

Vercel is not a good fit for this app: its default request-body limit (4.5 MB) is below the app's 10 MB photo limit, Python functions have bundle-size and startup constraints that conflict with MediaPipe/ONNX, and there is no long-lived container for warm CV models. Use a container host instead.

#### Continuous integration

`.github/workflows/ci.yml` runs on pushes to `main`/`codex/**` and on pull requests. It installs the pinned dependencies, runs `ruff check .`, and runs `python -m pytest -q`. A second job then builds the Docker image, starts the container, and runs the deployment smoke test against it (health, frontend, catalog, cache, and security headers).

### 5. Run the five-class real-photo pilot

These steps need the training dependencies from `requirements-training.txt`. Place the dataset locally in the expected structure (`training_set/<class>/` and `testing_set/<class>/`) or point `--dataset` to its root. The face photos are not included in this repository.

```bash
python scripts/prepare_face_shape_features.py --dataset "path/to/FaceShape Dataset"
python scripts/train_face_shape_exploratory.py
```

The first command writes `data/processed/face_shape_features.csv`; the second creates the exploratory report and model under `data/processed/`. Add `--overwrite` to the feature preparation command if you intend to replace an existing feature file.

### 6. Review training labels

After feature preparation, create a blind sample for two independent reviewers:

```bash
python scripts/create_face_shape_label_review.py --per-class 50
```

Have the reviewers fill their sheets separately without seeing the source labels or model predictions. Each reviewer can use the local labeling page, which opens in the browser, saves every answer straight into their own sheet, and never reads the answer key or the other sheet:

```bash
python scripts/label_review_server.py --sheet a   # reviewer A
python scripts/label_review_server.py --sheet b   # reviewer B
```

Once both sheets are complete, summarize agreement and image visibility:

```bash
python scripts/analyze_face_shape_label_review.py
```

After the coordinator completes adjudication, compare those reviewed labels with the original folder labels:

```bash
python scripts/analyze_face_shape_label_review.py --compare-source-labels
```

The source folder labels are a comparison target, not verified ground truth. The review packet, photos, and generated reports stay local under `data/processed/`.

## 🔒 Data handling

The supplied face-photo archive, derived feature files, review packets, and completed evaluation manifests are intended to stay local unless you have permission to publish them. Generated data under `data/processed/` and local dataset folders are ignored by Git. Do not commit private photos, identity keys, consent records, or populated manifests.

For real-photo evaluation, use images with documented permission, at least two independent blind reviewers, an adjudicated label, and a pseudonymous subject ID from source or participant records. Do not infer identity from a face. Keep each subject entirely within one split. The protocol and manifest are in [06_Face_Shape_Evaluation.md](06_Face_Shape_Evaluation.md) and [the manifest template](data/face_shape_eval_manifest.template.csv).

Once a complete six-class manifest is ready, generate subject-level metrics with:

```bash
python scripts/evaluate_face_shape_classifier.py --manifest data/face_shape_eval_manifest.csv
```

The evaluator rejects incomplete class coverage, non-blind or unadjudicated labels, missing consent, and any subject split across train, validation, and test. No final real-photo evaluation manifest is included in this repository.

## 📂 Project layout

| Path | Purpose |
|---|---|
| `vision/` | Current Python package used by the app, training, and evaluation scripts. |
| `vision/face_landmarks.py` | MediaPipe face detection and landmark extraction. |
| `vision/face_features.py` | Landmark-to-proportion feature extraction. |
| `vision/face_classifier.py` | ONNX Runtime classifier wrapper. |
| `vision/quality.py` | Image quality and head-pose checks. |
| `api/app.py` | FastAPI application, request models, rate limiting, and endpoints. |
| `frontend/` | Static browser frontend (`index.html`, `app.js`, `style.css`). |
| `recommendation/` | Catalog schema, data models, and the scoring/ranking engine. |
| `explanation/` | Template explanation engine plus the opt-in OpenAI-compatible LLM client. |
| `barber/` | Barber instruction card generator. |
| `tests/` | Pytest suite for the API, end-to-end flow, and core modules. |
| `scripts/` | Model training, feature preparation, label review, and evaluation workflows. |
| `data/hairstyles.json` | Structured hairstyle catalog. |
| `models/face_shape_classifier.onnx` | Six-class synthetic-baseline ONNX model used by the API. |
| `models/face_shape_classifier_meta.json` | Class order, feature names, and model data-source metadata. |
| `requirements.txt` | Pinned API runtime dependencies (no training packages). |
| `requirements-dev.txt` | Runtime dependencies plus test and lint tooling. |
| `requirements-training.txt` | Training/evaluation extras (scikit-learn, skl2onnx, ONNX, joblib). |
| `pyproject.toml` | Pytest and Ruff configuration. |
| `Dockerfile` / `.dockerignore` | Container build and excluded local artifacts. |
| `docker-compose.yml` / `deploy/` | App plus nginx HTTPS reverse proxy and deployment notes. |
| `render.yaml` | Render blueprint for a managed Docker deploy with shared Redis rate limiting. |
| `.env.example` | Documented environment variables and safe defaults. |
| `.github/workflows/ci.yml` | Lint, test, Docker build, and container smoke-test CI pipeline. |
| `LICENSE` | MIT license. |
| `data/face_shape_exploratory_results.md` | Five-class pilot metrics and limitations. |
| `data/face_shape_dataset_audit.md` | Uploaded dataset audit and preparation notes. |
| `06_Face_Shape_Evaluation.md` | Real-photo evaluation protocol. |
| `07_Face_Shape_Labeling_Guide.md` | Face-shape annotation rubric. |
| `08_Model_Card.md` | Intended use, training-data provenance, limitations, and evaluation status for the bundled classifier. |

## 🌱 Roadmap

1. Complete the blind label review and use its agreement and visibility results to decide how much more of the training data needs review.
2. Recover subject IDs only from source records, or collect a new consented cohort; keep people separated across train, validation, and test.
3. Improve and re-evaluate the five-class pilot on clearer, independently reviewed data.
4. Collect Diamond examples and build a balanced six-class real-photo training set.
5. Replace the synthetic-baseline classifier with the validated real-photo model and improve recommendation tie-breaking so distinct styles do not all score the same.
6. Have the in-app privacy notice reviewed by the operator before exposing the app publicly.
7. Consider visual try-on or salon tools only after the core classifier and recommendation quality have been validated.

See [01_PRD_V1.md](01_PRD_V1.md), [02_Technical_Architecture.md](02_Technical_Architecture%20.md), and [05_Feature_Ticket_List.md](05_Feature_Ticket_List%20.md) for the broader product scope and implementation plan.
