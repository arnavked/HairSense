# HairSense

**From a face photo to hairstyle ideas you can explain to your barber.**

HairSense is a prototype for a photo-based face-shape and hairstyle recommendation tool. It explores how facial landmarks and proportions can support hairstyle suggestions, while making the reasoning behind those suggestions clear. The project is still being validated: the current real-photo results are exploratory and are not a measure of production accuracy.

[Why HairSense](#-why-hairsense) · [How it works](#-how-it-works) · [Current status](#-current-status) · [Run locally](#-run-locally) · [Project layout](#-project-layout) · [Roadmap](#-roadmap)

## 🎯 Why HairSense?

Choosing a haircut can be difficult when it is unclear how a style might work with your face shape, hair texture, or maintenance preferences. HairSense is designed to connect those choices into one understandable flow:

- Start with a face photo and check whether it is suitable for analysis.
- Estimate face shape from measurable facial proportions.
- Combine the result with hair texture and maintenance preferences supplied by the user.
- Explain why a style may fit and turn the selected idea into useful barber instructions.

The goal is decision support, not a rating of someone's appearance. Face-shape categories have fuzzy boundaries, so the project prioritizes clear data, visible limitations, and understandable results over claiming certainty.

## 🧭 How it works

The repository contains the computer-vision and model experiments that form the first part of the flow. The full recommendation experience is the product direction; its scoring and user-facing integration are still being built.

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

### The analysis pipeline

1. **Check the photo.** The quality-check module can flag blur, poor lighting, a small or cropped face, multiple faces, and excessive head pose.
2. **Find the face.** MediaPipe FaceLandmarker extracts facial landmarks from the image.
3. **Measure proportions.** HairSense derives six geometric features: face aspect ratio, jaw-to-cheek ratio, forehead-to-cheek ratio, jaw-to-forehead ratio, chin angle, and cheek prominence.
4. **Estimate the face shape.** The classifier returns a label and class probabilities. The six project labels are `oval`, `round`, `square`, `oblong`, `heart`, and `diamond`.
5. **Use personal preferences.** In the planned product flow, the user chooses their hair texture and how much maintenance they prefer. Those inputs are not inferred from the face photo.
6. **Connect the result to hairstyles.** The project includes a structured hairstyle catalog and explanation building blocks. The compatibility-ranking and end-to-end barber-guidance flow still need to be integrated into the published app.

## 🧪 Current status

| Area | What is in the repository |
|---|---|
| Face landmarks | MediaPipe Tasks-based face detection and landmark extraction. |
| Image quality | A quality checker for blur, lighting, face count, crop/size, and head pose. |
| Face features | Six geometric measurements derived from landmarks. |
| Six-class model | An ONNX classifier baseline trained on synthetic feature distributions. Its synthetic score does not predict accuracy on real photos. |
| Five-class real-photo pilot | A feature-only experiment using the uploaded Heart, Oblong, Oval, Round, and Square dataset. |
| Label review | Scripts to prepare a blind review packet and summarize agreement after human reviewers complete it. |
| Hairstyle guidance | A JSON hairstyle catalog, recommendation data schemas, and template-based explanation code. The complete scorer and user-facing flow are not yet connected in this repository. |

### What the pilot results mean

The five-class pilot scored **56.6% accuracy**, **56.5% balanced accuracy**, and **55.7% macro F1** on 999 images from the dataset's supplied test folder. This is a useful diagnostic baseline, not a reliable estimate of performance on new people: the source has no subject IDs or annotation history, and the test errors have already been inspected. See [the full pilot report](data/face_shape_exploratory_results.md).

The supplied dataset covers five classes and contains no Diamond examples. A real-data six-class model still needs Diamond images, clearer labels, and an untouched subject-disjoint evaluation set. The current blind review packet is a training-label audit; it is not that evaluation set.

## 🚀 Run locally

### 1. Set up Python

Use Python 3.10 or newer. Dependencies are not pinned in a requirements file yet; install the packages used by the prototype scripts:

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
python -m pip install mediapipe opencv-python numpy scikit-learn skl2onnx onnxruntime pillow
```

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

```bash
python scripts/train_face_shape_classifier.py
```

This writes an ONNX model and metadata under `models/`. The generated training and holdout examples are synthetic geometric feature vectors; this command does not train on face photos.

### 4. Run the five-class real-photo pilot

Place the dataset locally in the expected structure (`training_set/<class>/` and `testing_set/<class>/`) or point `--dataset` to its root. The face photos are not included in this repository.

```bash
python scripts/prepare_face_shape_features.py --dataset "path/to/FaceShape Dataset"
python scripts/train_face_shape_exploratory.py
```

The first command writes `data/processed/face_shape_features.csv`; the second creates the exploratory report and model under `data/processed/`. Add `--overwrite` to the feature preparation command if you intend to replace an existing feature file.

### 5. Review training labels

After feature preparation, create a blind sample for two independent reviewers:

```bash
python scripts/create_face_shape_label_review.py --per-class 50
```

Have the reviewers fill their sheets separately without seeing the source labels or model predictions. Once both sheets are complete, summarize agreement and image visibility:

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
| `vision/` | Current Python package used by the training and evaluation scripts. |
| `vision/face_landmarks.py` | MediaPipe face detection and landmark extraction. |
| `vision/face_features.py` | Landmark-to-proportion feature extraction. |
| `vision/face_classifier.py` | ONNX Runtime classifier wrapper. |
| `quality.py` | Image quality and head-pose checks. |
| `scripts/` | Model training, feature preparation, label review, and evaluation workflows. |
| `data/hairstyles.json` | Structured hairstyle catalog. |
| `recommendation/` | Catalog schema and recommendation data models. |
| `explanation/` | Template-based explanation interface and implementation. |
| `models/face_shape_classifier_meta.json` | Class order, feature names, and model data-source metadata. |
| `data/face_shape_exploratory_results.md` | Five-class pilot metrics and limitations. |
| `data/face_shape_dataset_audit.md` | Uploaded dataset audit and preparation notes. |
| `06_Face_Shape_Evaluation.md` | Real-photo evaluation protocol. |
| `07_Face_Shape_Labeling_Guide.md` | Face-shape annotation rubric. |

The repository currently contains both root-level face modules and the `vision/` package. The training and evaluation scripts import `vision/`; use that package as the reference implementation for these workflows while the duplicate files are consolidated.

## 🌱 Roadmap

1. Complete the blind label review and use its agreement and visibility results to decide how much more of the training data needs review.
2. Recover subject IDs only from source records, or collect a new consented cohort; keep people separated across train, validation, and test.
3. Improve and re-evaluate the five-class pilot on clearer, independently reviewed data.
4. Collect Diamond examples and build a balanced six-class real-photo training set.
5. Integrate recommendation scoring, explanations, and barber instructions into one end-to-end user flow.
6. Consider visual try-on or salon tools only after the core classifier and recommendation quality have been validated.

See [01_PRD_V1.md](01_PRD_V1.md), [02_Technical_Architecture.md](02_Technical_Architecture%20.md), and [05_Feature_Ticket_List.md](05_Feature_Ticket_List%20.md) for the broader product scope and implementation plan.
