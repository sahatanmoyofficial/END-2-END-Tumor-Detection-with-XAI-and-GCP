# 🧠 OncoScan AI — End-to-End Brain & Breast Tumor Detection with XAI and GCP (TDXAI)

> **5-class multi-modal tumor detection (Brain MRI + Breast scan) using a novel custom TrigConv2D layer — sinusoidal fixed-kernel convolutions — achieving 95% test accuracy with GradCAM explainability, served via FastAPI, containerised with Docker, and deployed to Google Kubernetes Engine via GitLab CI/CD**
>
> The core research contribution is `TrigConv2D`: a custom Keras layer that replaces learned convolutional weights with fixed mathematical sine/cosine wave patterns, forcing the model to examine specific textural frequencies in tumor images from the first forward pass. Model hosted on HuggingFace Hub (`Diveshj/brain-breast/trig_model.keras`), lazy-loaded into a `TumorDetectionService` on first request, with GradCAM heatmaps generated from the last convolutional layer and overlaid via OpenCV for radiologist-facing explainability.

---

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16+-orange?logo=tensorflow)](https://tensorflow.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![GKE](https://img.shields.io/badge/Cloud-GKE-4285F4?logo=google-cloud)](https://cloud.google.com/kubernetes-engine)
[![GitLab CI/CD](https://img.shields.io/badge/CI/CD-GitLab-orange?logo=gitlab)](https://gitlab.com/)
[![HuggingFace](https://img.shields.io/badge/🤗-HuggingFace%20Hub-yellow)](https://huggingface.co/Diveshj/brain-breast)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## 📊 Project Slides

👉 **[View the Project Presentation (PPTX)](https://docs.google.com/presentation/d/1IC3qu4GExukp2lkR7enY9YGpZe0GJaQV/edit?usp=sharing&ouid=117459468470211543781&rtpof=true&sd=true)**

---

## 📋 Table of Contents

| # | Section |
|---|---------|
| 1 | [Problem Statement](#1-problem-statement) |
| 2 | [Project Overview](#2-project-overview) |
| 3 | [Tech Stack](#3-tech-stack) |
| 4 | [System Architecture](#4-system-architecture) |
| 5 | [Repository Structure](#5-repository-structure) |
| 6 | [Dataset & Preprocessing](#6-dataset--preprocessing) |
| 7 | [The TrigConv2D Custom Layer](#7-the-trigconv2d-custom-layer) |
| 8 | [Model Experiments & Results](#8-model-experiments--results) |
| 9 | [GradCAM Explainability (XAI)](#9-gradcam-explainability-xai) |
| 10 | [FastAPI Backend](#10-fastapi-backend) |
| 11 | [Service Layer Architecture](#11-service-layer-architecture) |
| 12 | [Docker Containerisation](#12-docker-containerisation) |
| 13 | [GitLab CI/CD → GKE Deployment](#13-gitlab-cicd--gke-deployment) |
| 14 | [Kubernetes Deployment](#14-kubernetes-deployment) |
| 15 | [How to Replicate](#15-how-to-replicate) |
| 16 | [Business Applications](#16-business-applications) |
| 17 | [How to Improve This Project](#17-how-to-improve-this-project) |
| 18 | [Troubleshooting](#18-troubleshooting) |
| 19 | [Glossary](#19-glossary) |

---

## 1. Problem Statement

### Clinical Context

Brain tumours and breast cancer together represent two of the most diagnosed and deadliest cancers globally. Diagnostic imaging — MRI and mammography — generates thousands of scans per radiology department daily. Manual expert interpretation is time-consuming, subject to fatigue, and unavailable in resource-limited settings.

Beyond prediction accuracy, **clinical AI systems must be explainable** — a model that says "Malignant" without indicating *which region of the scan* it examined will not be trusted or adopted by radiologists. This is the core motivation behind the GradCAM integration.

### What OncoScan AI classifies

> *"Given a brain MRI or breast scan image — classify it into one of five categories: No Tumor, Tumor, Benign, Malignant, or Normal."*

| Class | Clinical meaning |
|-------|-----------------|
| **No Tumor** | Brain scan with no tumour present |
| **Tumor** | Brain scan with confirmed tumour |
| **Benign** | Breast scan — non-cancerous growth |
| **Malignant** | Breast scan — cancerous, aggressive |
| **Normal** | Normal breast scan — no finding |

### The Research Question

> *Can fixed trigonometric (sinusoidal) convolutional kernels replace learned kernels in medical image classification — and if so, does the model converge faster by focusing on predefined textural frequencies that may be intrinsically relevant to tissue structure?*

---

## 2. Project Overview

| Aspect | Detail |
|--------|--------|
| **Task** | 5-class multi-modal medical image classification |
| **Dataset** | Brain & Breast Tumor Dataset (Kaggle) — 2,645 raw → 4,455 balanced |
| **Classes** | No Tumor · Tumor · Benign · Malignant · Normal |
| **Input size** | 128 × 128 × 3 |
| **Baseline CNN** | 3-block CNN (3.3M params) — **96% test accuracy** (10 epochs) |
| **ResNet50 TL** | Comparison: ~23.9M total, 23.5K trainable |
| **TrigConv2D model** | Custom layer + standard CNN — **95% test accuracy** (10 epochs) |
| **XAI method** | GradCAM — heatmap from last convolutional layer |
| **Model hosting** | HuggingFace Hub: `Diveshj/brain-breast/trig_model.keras` |
| **API** | FastAPI: POST `/predict` → JSON · POST `/gradcam` → PNG |
| **Model loading** | Lazy-loaded via `TumorDetectionService` — downloaded from HF Hub on first request |
| **Container** | Docker `python:3.11-slim` |
| **CI/CD** | GitLab CI/CD: GCP Artifact Registry → GKE |
| **GCP Project** | `anime-483713` · Region: `us-central1` · Cluster: `brain-breast-cluster` |
| **Kubernetes** | Deployment (1 replica) + LoadBalancer Service (port 80 → 8000) |

---

## 3. Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Language** | Python 3.11 | Core language |
| **Deep Learning** | TensorFlow ≥ 2.16.1 | Model definition, training, inference |
| **Custom Layer** | `TrigConv2D` (custom Keras layer) | Fixed sinusoidal convolution kernels |
| **XAI** | GradCAM (custom implementation) | Heatmap generation via gradient w.r.t. conv activations |
| **Image processing** | OpenCV (`opencv-python-headless`) | Image decode, resize, GradCAM COLORMAP_JET, blend |
| **Model hosting** | HuggingFace Hub (`huggingface_hub`) | Remote model storage, versioned download |
| **Data resampling** | `sklearn.utils.resample` | Oversample minority classes to 891 each |
| **Web framework** | FastAPI + Uvicorn | Async REST API — `/predict`, `/gradcam` |
| **File handling** | `python-multipart` | Multipart form data for file uploads |
| **HTTP client** | `httpx` | Internal HTTP testing |
| **Frontend** | HTML/CSS/JS (static served by FastAPI) | Upload UI + results dashboard |
| **Logging** | Python `logging` + `TimedRotatingFileHandler` | Daily rotating log files (`YYYY-MM-DD.log`) |
| **Containerisation** | Docker (`python:3.11-slim`) | Reproducible deployment |
| **CI/CD** | GitLab CI/CD (`.gitlab-ci.yml`) | Automated build + GKE deploy on push |
| **Container Registry** | GCP Artifact Registry | `us-central1-docker.pkg.dev/anime-483713/my-repo/` |
| **Orchestration** | Kubernetes / GKE | Deployment + LoadBalancer Service |
| **Package install** | `setup.py` (`find_packages`) | Installs `backend` as importable package |

---

## 4. System Architecture

```
                           User Browser
                               │
                    GET / → index.html (static)
                   POST /predict → JSON
                   POST /gradcam → PNG
                               │
                       ┌───────▼────────┐
                       │   FastAPI App   │  main.py
                       │   (Uvicorn)    │  port 8000
                       └───────┬────────┘
                               │
                    ┌──────────▼──────────┐
                    │  TumorDetectionService │  service.py
                    │  (singleton)        │
                    │  _get_model()       │  lazy load on
                    │  process_and_predict│  first request
                    │  generate_gradcam   │
                    └─┬──────────────┬───┘
                      │              │
           ┌──────────▼──┐    ┌──────▼────────┐
           │ preprocess.py│    │   loader.py   │
           │ cv2.imdecode │    │ hf_hub_download│
           │ resize 128²  │    │ load TrigConv2D│
           │ /255 norm    │    │ model from HF  │
           │ expand_dims  │    │ Hub            │
           └──────────┬──┘    └───────────────┘
                      │
           ┌──────────▼──┐    ┌───────────────┐
           │  predict.py │    │  gradcam.py   │
           │ model.predict│    │ GradientTape  │
           │ CLASSES[idx] │    │ pooled_grads  │
           └─────────────┘    │ JET colormap  │
                              │ cv2.addWeighted│
                              └───────────────┘
```

---

## 5. Repository Structure

```
END-2-END-Tumor-Detection-with-XAI-and-GCP/
│
├── backend/
│   ├── config.py            # HF_REPO_ID, MODEL_FILENAME, IMG_SIZE=128, paths
│   ├── main.py              # FastAPI app — GET /, POST /predict, POST /gradcam
│   ├── models/
│   │   └── loader.py        # TrigConv2D class definition + load_model() from HF Hub
│   └── utils/
│       ├── preprocess.py    # preprocess_image() — decode → resize → normalise → expand
│       ├── predict.py       # predict_image() — CLASSES mapping + argmax
│       ├── gradcam.py       # get_gradcam_heatmap() + overlay_gradcam()
│       ├── service.py       # TumorDetectionService — lazy-load, orchestrate pipeline
│       └── logger.py        # Daily rotating file handler, console handler
│
├── frontend/frontend_simple/
│   ├── index.html           # Upload zone + results dashboard UI
│   ├── style.css            # Modern dark-mode dashboard styles
│   └── app.js               # Fetch /predict + /gradcam, render results
│
├── documentation/
│   ├── 01_project_overview.md
│   ├── 02_terminology_guide.md
│   ├── 03_prediction_pipeline_explanation.md
│   ├── 04_trigcon2d_explanation.md
│   ├── 05_gradcam_explanation.md
│   ├── 06_dockerfile_explanation.md
│   └── 07_kubernetes_explanation.md
│
├── experiments/
│   └── trignometric-cnn.ipynb    # EDA, balancing, Baseline CNN, ResNet50, TrigConv2D
│
├── Dockerfile                    # python:3.11-slim + pip install -e . + CMD run.py
├── .gitlab-ci.yml                # GitLab CI/CD: build → GCP AR push → GKE deploy
├── kubernetes-deployment.yaml    # Deployment (1 replica) + LoadBalancer Service
├── run.py                        # Uvicorn entrypoint — suppresses TF warnings
├── requirements.txt              # tensorflow, fastapi, uvicorn, opencv, huggingface_hub
├── setup.py                      # find_packages() — installs backend as package
│
└── ⚠️ gcp-key.json               # MUST BE DELETED + KEY REVOKED — contains private key
```

---

## 6. Dataset & Preprocessing

### Brain & Breast Tumor Dataset (Kaggle)

| Property | Detail |
|----------|--------|
| **Source** | Kaggle: `khaledhellmy/brain-breast-tumor` |
| **Raw images** | 2,645 total |
| **Input format** | JPEG images (brain MRIs + breast scans) |
| **Modalities** | Brain MRI (No Tumor, Tumor) + Breast scan (Benign, Malignant, Normal) |

### Class Distribution (Raw vs Balanced)

| Class | Raw Count | After Oversampling |
|-------|-----------|-------------------|
| **Benign** | 891 | 891 |
| **No Tumor** | 601 | 891 |
| **Tumor** | 600 | 891 |
| **Malignant** | 420 | 891 |
| **Normal** | 133 | 891 |
| **Total** | 2,645 | 4,455 |

**Balancing strategy:** `sklearn.utils.resample` with `replace=True` — oversamples minority classes to match the largest class (Benign: 891). All classes reach exactly 891 samples.

### Train/Test Split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# → 3,564 train, 891 test
```

### Preprocessing Pipeline

```python
IMG_SIZE = 128  # config.py

def preprocess_image(uploaded_file):
    uploaded_file.seek(0)
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)   # BGR image
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))         # 128×128
    img = img.astype(np.float32) / 255.0               # normalise [0,1]
    return np.expand_dims(img, axis=0)                  # (1, 128, 128, 3)
```

---

## 7. The TrigConv2D Custom Layer

### What Problem Does It Solve?

In standard CNNs, convolutional kernels start as random noise and learn meaningful patterns (edges, textures) over thousands of gradient updates. This learning process is data-hungry and computationally expensive for early epochs.

`TrigConv2D` bypasses this by providing **mathematically pre-determined kernels** — fixed sinusoidal wave patterns that are never updated by backpropagation. The hypothesis is that sine/cosine waves at specific spatial frequencies are naturally suited to detecting the textural regularity of biological tissues in medical imaging.

### How TrigConv2D Works

```python
class TrigConv2D(tf.keras.layers.Layer):
    def __init__(self, filters: int, kernel_size: int, frequency: float = 1.0, **kwargs):
        self.filters = filters
        self.kernel_size = kernel_size
        self.frequency = frequency

    def build(self, input_shape):
        super().build(input_shape)  # Mark as built FIRST (required by Keras)
        kernels = []
        x = np.linspace(-1, 1, self.kernel_size)  # 2D spatial grid [-1, 1]
        y = np.linspace(-1, 1, self.kernel_size)
        x_grid, y_grid = np.meshgrid(x, y)

        for i in range(self.filters):
            if i % 2 == 0:
                kernel = np.sin(frequency * (x_grid + y_grid))  # even filters: sin
            else:
                kernel = np.cos(frequency * (x_grid + y_grid))  # odd filters: cos
            kernel = kernel[:, :, np.newaxis, np.newaxis]
            kernel = np.repeat(kernel, input_shape[-1], axis=2)  # broadcast channels
            kernels.append(kernel)

        # Fixed constant — not a tf.Variable, never updated by backprop
        self.kernel = tf.constant(np.concatenate(kernels, axis=3), dtype=tf.float32)

    def call(self, inputs):
        return tf.nn.conv2d(inputs, self.kernel, strides=[1,1,1,1], padding="SAME")
```

### Kernel Pattern

With `frequency=2.0` and `kernel_size=3`, each 3×3 kernel looks like:

| Filter index | Pattern | Mathematical function |
|-------------|---------|----------------------|
| 0 (even) | Wave pattern 1 | `sin(2.0 × (x + y))` |
| 1 (odd) | Wave pattern 2 | `cos(2.0 × (x + y))` |
| 2 (even) | Wave pattern 3 | `sin(2.0 × (x + y))` (same, different channel broadcast) |
| ... | ... | ... |

### Why This Matters

- **No learned kernels** → model cannot waste early epochs learning basic edges
- **Fixed frequency** → forces examination of a specific spatial frequency band
- **Serialisation** → `get_config()` implemented correctly for Keras `model.save()` + `load_model(custom_objects={"TrigConv2D": TrigConv2D})`
- **Result** → achieves 87% val accuracy on Epoch 1 (vs. baseline CNN's 76%)

---

## 8. Model Experiments & Results

### Experiment 1 — Baseline CNN (3 blocks, from scratch)

```
Input(128,128,3) → Conv2D(32) → MaxPool → Conv2D(64) → MaxPool
                → Conv2D(128) → MaxPool → Flatten → Dense(128) → Dropout(0.5)
                → Dense(5, softmax)

Total: 3,305,285 params (all trainable)
```

| Epoch | Train Acc | Val Acc | Val Loss |
|-------|-----------|---------|---------|
| 1 | 54.7% | **76.1%** | 0.637 |
| 2 | 73.2% | 83.9% | 0.479 |
| 3 | 82.1% | 89.6% | 0.279 |
| 10 | ~99% | ~96% | — |

**Final Classification Report (Epoch 10):**

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| No Tumor | 1.00 | 0.97 | 0.98 |
| Tumor | 0.97 | 1.00 | 0.98 |
| Benign | 0.89 | 0.95 | 0.92 |
| Malignant | 0.96 | 0.88 | 0.92 |
| Normal | 0.98 | 1.00 | 0.99 |
| **Overall** | **0.96** | **0.96** | **0.96** |

---

### Experiment 2 — ResNet50 Transfer Learning (comparison)

```
ResNet50 (imagenet, include_top=False) → GlobalAveragePooling2D
         → Dense(128, relu) → Dropout(0.5) → Dense(5, softmax)

Total: 23,850,629 params · Trainable: ~23.5K (head only)
```

ResNet50 was also explored as a comparison architecture to understand how the custom TrigConv2D approach compares to state-of-the-art transfer learning.

---

### Experiment 3 — TrigConv2D Model (Deployed)

```
Input(128,128,3)
→ TrigConv2D(filters=16, kernel_size=3, frequency=2.0)  ← fixed sin/cos kernels
→ Activation('relu')
→ MaxPooling2D(2,2)
→ Conv2D(32, (3,3), 'relu')                              ← learned kernels follow
→ MaxPooling2D(2,2)
→ Flatten()
→ Dense(64, 'relu')
→ Dense(5, 'softmax')
```

| Epoch | Train Acc | Val Acc | Val Loss |
|-------|-----------|---------|---------|
| 1 | 56.6% | **87.1%** | 0.380 |
| 2 | 94.1% | 93.4% | 0.205 |
| 3 | 98.7% | 94.3% | 0.193 |
| 10 | ~99%+ | ~95% | — |

**Final Classification Report (Epoch 10):**

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| No Tumor | 0.99 | 0.97 | 0.98 |
| Tumor | 0.97 | 0.99 | 0.98 |
| Benign | 0.87 | 0.92 | 0.90 |
| Malignant | 0.95 | 0.87 | 0.91 |
| Normal | 0.97 | 1.00 | 0.98 |
| **Overall** | **0.95** | **0.95** | **0.95** |

### Key Observation

The TrigConv2D model achieves **87.1% val accuracy on Epoch 1** versus the baseline CNN's **76.1%** — an 11 percentage-point advantage in early convergence. This supports the hypothesis that pre-defined frequency patterns provide a superior inductive bias for medical texture classification compared to random kernel initialisation.

---

## 9. GradCAM Explainability (XAI)

### What is GradCAM?

Gradient-weighted Class Activation Mapping (GradCAM) produces a visual explanation of which spatial regions of the input image most influenced the model's prediction. For medical AI, this is critical: it transforms a black-box prediction into an auditable, spatially-grounded explanation that radiologists can validate.

### Implementation (`backend/utils/gradcam.py`)

```python
def get_gradcam_heatmap(model, img_array, layer_name: str) -> np.ndarray:
    # 1. Build sub-model exposing both target conv layer output AND final predictions
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, preds = grad_model(img_array)
        tape.watch(conv_outputs)         # Watch intermediate tensor (not a Variable)
        loss = preds[:, tf.argmax(preds[0])]  # Score for top predicted class

    # 2. Gradients of the top-class score w.r.t. conv feature maps
    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))  # Global average pool

    # 3. Weight feature maps by gradient importance, collapse to 2D
    heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # 4. ReLU (keep only positive activations) + normalise to [0,1]
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()

def overlay_gradcam(original_img, heatmap, alpha=0.4):
    heatmap_resized = cv2.resize(heatmap, (original_img.shape[1], original_img.shape[0]))
    heatmap_uint8   = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)  # JET: red=high
    return cv2.addWeighted(heatmap_colored, alpha, original_img, 1.0 - alpha, 0)
```

### Layer Selection

`TumorDetectionService._find_last_conv_layer()` automatically walks model layers in reverse and returns the last `Conv2D`, `TrigConv2D`, `DepthwiseConv2D`, or `SeparableConv2D` — ensuring GradCAM always targets the most semantically rich convolutional representation, without hardcoding layer names.

### Colour Interpretation

| GradCAM colour | Meaning |
|---------------|---------|
| 🔴 Red/Yellow | High importance — model focused here |
| 🔵 Blue | Low importance — model largely ignored this region |
| ⚫ Dark | No activation |

---

## 10. FastAPI Backend

### Routes

| Method | Route | Input | Output | Description |
|--------|-------|-------|--------|-------------|
| `GET` | `/` | — | `index.html` | Serves the web frontend |
| `POST` | `/predict` | Image file (multipart) | JSON | Classification result + all class probabilities |
| `POST` | `/gradcam` | Image file (multipart) | PNG image | GradCAM heatmap overlay |

### `/predict` Response Schema

```json
{
  "filename": "brain_scan.jpg",
  "prediction": "No Tumor",
  "confidence": "94.23%",
  "all_probs": {
    "No Tumor": 0.9423,
    "Tumor": 0.0312,
    "Benign": 0.0154,
    "Malignant": 0.0087,
    "Normal": 0.0024
  }
}
```

### `/gradcam` Response

Returns a raw `image/png` binary — the GradCAM heatmap overlaid on the original uploaded image. The frontend renders this directly as an `<img>` source.

### Application Setup (`backend/main.py`)

```python
app = FastAPI(title="Tumor Detection AI API", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], ...)

# Serve the frontend HTML/CSS/JS as static files
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

@app.get("/")
async def root():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))
```

---

## 11. Service Layer Architecture

`TumorDetectionService` is the core orchestrator — a singleton that lazy-loads the model on first use and coordinates all inference operations:

```python
class TumorDetectionService:
    def __init__(self):
        self.model = None   # Not loaded until first request

    def _get_model(self):
        if self.model is None:        # First request only
            self.model = load_model() # Downloads from HuggingFace Hub + caches
        return self.model

    def _find_last_conv_layer(self, model) -> str:
        conv_types = ("Conv2D", "TrigConv2D", "DepthwiseConv2D", "SeparableConv2D")
        for layer in reversed(model.layers):
            if layer.__class__.__name__ in conv_types:
                return layer.name     # Automatically identifies the right layer
        return "conv2d"               # Fallback

    def process_and_predict(self, file_io):
        img_array = preprocess_image(file_io)
        model = self._get_model()
        label, confidence, all_probs = predict_image(model, img_array)
        file_io.seek(0)
        original_img = cv2.imdecode(np.asarray(bytearray(file_io.read())), cv2.IMREAD_COLOR)
        return label, confidence, all_probs, img_array, original_img

    def generate_gradcam_image(self, img_array, original_img, layer_name=None):
        model = self._get_model()
        if layer_name is None:
            layer_name = self._find_last_conv_layer(model)
        heatmap = get_gradcam_heatmap(model, img_array, layer_name)
        return overlay_gradcam(original_img, heatmap)

tumor_service = TumorDetectionService()  # Module-level singleton
```

**Module-level singleton:** `tumor_service` is instantiated once when `service.py` is imported by `main.py`. Subsequent requests reuse the same model in memory — avoiding re-downloading 100MB+ model weights on each request.

---

## 12. Docker Containerisation

### Dockerfile

```dockerfile
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY . .
RUN pip install --no-cache-dir -e .

EXPOSE 8000
CMD ["python", "run.py"]
```

**Notes:**
- `PYTHONDONTWRITEBYTECODE=1` — no `.pyc` files in container (smaller image)
- `PYTHONUNBUFFERED=1` — logs appear immediately in Docker logs (not buffered)
- `pip install -e .` — installs `backend` as a proper package, resolving `from backend.xxx import` imports
- `build-essential` — required by some OpenCV/NumPy compile-time dependencies

### Build & Run

```bash
docker build -t mlops-app:latest .
docker run -p 8000:8000 mlops-app:latest
# Access at http://localhost:8000
```

---

## 13. GitLab CI/CD → GKE Deployment

### `.gitlab-ci.yml` Pipeline

```yaml
image: gcr.io/google.com/cloudsdktool/cloud-sdk:latest
stages: [build, deploy]

variables:
  PROJECT_ID: "anime-483713"
  REGION:     "us-central1"
  REPO:       "my-repo"
  REGISTRY:   "us-central1-docker.pkg.dev"
  CLUSTER:    "brain-breast-cluster"

build_docker_image:
  stage: build
  before_script:
    - echo "$GCP_SA_KEY" | base64 -d > key.json      # Decode service account key
    - gcloud auth activate-service-account --key-file=key.json
    - gcloud auth configure-docker $REGISTRY           # Auth Artifact Registry
  script:
    - docker build -t $REGISTRY/$PROJECT_ID/$REPO/mlops-app:latest .
    - docker push $REGISTRY/$PROJECT_ID/$REPO/mlops-app:latest

deploy_to_gke:
  stage: deploy
  before_script:
    - echo "$GCP_SA_KEY" | base64 -d > key.json
    - gcloud auth activate-service-account --key-file=key.json
  script:
    - gcloud container clusters get-credentials $CLUSTER --region $REGION --project $PROJECT_ID
    - kubectl apply -f kubernetes-deployment.yaml
```

**Required GitLab CI/CD Variables:**

| Variable | Description |
|----------|-------------|
| `$GCP_SA_KEY` | Base64-encoded GCP service account JSON key (store in GitLab Settings → CI/CD → Variables, not in repo) |

---

## 14. Kubernetes Deployment

### `kubernetes-deployment.yaml`

```yaml
# Deployment — manages Pod lifecycle
apiVersion: apps/v1
kind: Deployment
metadata:
  name: mlops-app
spec:
  replicas: 1                              # 1 pod initially; scale by changing this
  selector:
    matchLabels: { app: mlops-app }
  template:
    metadata:
      labels: { app: mlops-app }
    spec:
      containers:
      - name: mlops-app
        image: us-central1-docker.pkg.dev/anime-483713/my-repo/mlops-app:latest
        ports:
        - containerPort: 8000              # FastAPI listens on 8000

---
# Service — exposes Deployment to internet
apiVersion: v1
kind: Service
metadata:
  name: mlops-service
spec:
  selector:
    app: mlops-app
  ports:
    - protocol: TCP
      port: 80            # Public-facing internet port
      targetPort: 8000    # Internal container port
  type: LoadBalancer      # GKE provisions a public IP + Google Cloud Load Balancer
```

### Useful kubectl Commands

```bash
kubectl apply -f kubernetes-deployment.yaml    # Deploy
kubectl get pods                               # Check pod status
kubectl get svc mlops-service                  # Get public IP
kubectl logs -f deploy/mlops-app               # Stream logs
kubectl scale deployment mlops-app --replicas=3 # Scale to 3 pods
```

---

## 15. How to Replicate

### Step 1 — Clone and Install

```bash
git clone https://github.com/sahatanmoyofficial/END-2-END-Tumor-Detection-with-XAI-and-GCP.git
cd END-2-END-Tumor-Detection-with-XAI-and-GCP

python -m venv brenv
source brenv/bin/activate      # Windows: brenv\Scripts\activate

pip install -r requirements.txt
pip install -e .
```

### Step 2 — Run Locally

```bash
python run.py
# API: http://localhost:8000
# Docs: http://localhost:8000/docs
```

### Step 3 — Test the API

```bash
# Predict
curl -X POST http://localhost:8000/predict \
  -F "file=@/path/to/brain_scan.jpg"

# GradCAM
curl -X POST http://localhost:8000/gradcam \
  -F "file=@/path/to/brain_scan.jpg" \
  --output gradcam_output.png
```

### Step 4 — Run in Docker

```bash
docker build -t oncoscan:latest .
docker run -p 8000:8000 oncoscan:latest
```

---

## 16. Business Applications

| Stakeholder | Application |
|-------------|------------|
| **Radiology departments** | AI-assisted screening triage — flag high-confidence malignant findings for urgent review |
| **Telemedicine platforms** | Rural clinics upload scans remotely; AI pre-reads and flags for specialist review |
| **Research labs** | Large-scale epidemiological studies on tumour prevalence using automated classification |
| **Medical device companies** | Embed TrigConv2D-based classification in digital stethoscopes, imaging headsets |
| **Insurance actuarial** | Automated severity scoring from medical imaging for risk underwriting |

### Why GradCAM Is Clinically Essential

Without explainability, a radiologist cannot validate whether the model is looking at the tumour region or an imaging artefact. GradCAM enables:

1. **Clinical trust** — radiologists see *where* the model focused
2. **Error detection** — if GradCAM highlights a background region, the prediction is suspect
3. **Regulatory compliance** — EU AI Act and FDA guidance require explainability for high-risk medical AI systems

---

## 17. How to Improve This Project

### 🧠 Model Improvements

| Area | Priority | Recommendation |
|------|----------|---------------|
| **Add multiple TrigConv2D frequencies** | 🔴 High | Use different `frequency` values per layer (e.g., 1.0, 2.0, 4.0) to capture multi-scale textural patterns |
| **Train on larger dataset** | 🔴 High | 4,455 balanced images is small — incorporate The Cancer Imaging Archive (TCIA) or additional Kaggle datasets |
| **Add class activation threshold** | 🟡 Medium | Return "Uncertain" when `max(all_probs) < 0.70` — critical for medical safety |
| **Per-class AUROC metrics** | 🟡 Medium | For clinical validation, report AUROC per class rather than just overall accuracy |

### 🏗️ Engineering Improvements

| Area | Recommendation |
|------|---------------|
| **Add async model warm-up** | Call `_get_model()` during FastAPI startup event to avoid slow first-request latency |
| **Add input validation** | Validate image dimensions, file type, and size before processing |
| **Add TensorBoard logging** | TensorBoard event file is already generated in `backend/logs/fit/` — expose `/tensorboard` endpoint |
| **Increase K8s replicas** | `replicas: 1` is single point of failure — increase to 3 for production availability |

---

## 18. Troubleshooting

| Error / Symptom | Fix |
|----------------|-----|
| `ModuleNotFoundError: backend` | Run `pip install -e .` to install the package |
| First request very slow | Normal — HuggingFace Hub download of `trig_model.keras` happens on first request; subsequent requests use cached model |
| `GradCAM: gradient is None` | `tape.watch(conv_outputs)` must be called after `grad_model(img_array)` — the layer name may be incorrect; check `_find_last_conv_layer` output in logs |
| OpenCV import error in container | Use `opencv-python-headless` (not `opencv-python`) for headless server environments — already in `requirements.txt` |
| `custom_objects` error on model load | Ensure `TrigConv2D` is passed as `custom_objects={"TrigConv2D": TrigConv2D}` — already implemented in `loader.py` |
| GKE deployment fails | Check that GCP SA has `roles/container.developer` + `roles/artifactregistry.writer` IAM roles |

---

## 19. Glossary

| Term | Definition |
|------|-----------|
| **TrigConv2D** | Custom Keras layer using fixed sinusoidal (sin/cos) convolution kernels instead of learned weights |
| **GradCAM** | Gradient-weighted Class Activation Mapping — uses gradients of the top-class score w.r.t. a conv layer's activations to produce a spatial heatmap |
| **XAI** | Explainable AI — methods that make model predictions interpretable to humans |
| **GradientTape** | TensorFlow mechanism for computing gradients of computations; used in GradCAM to track gradients w.r.t. intermediate tensors |
| **Lazy loading** | Design pattern where the model is only downloaded + loaded on the first incoming request, not at server startup |
| **Singleton** | Design pattern ensuring a class has only one instance — `tumor_service` is a module-level singleton |
| **HuggingFace Hub** | Cloud platform for hosting and sharing ML models; `hf_hub_download` downloads to a local cache |
| **GKE** | Google Kubernetes Engine — managed Kubernetes service on GCP |
| **Artifact Registry** | GCP service for storing Docker images (`gcr.io` replacement) |
| **LoadBalancer** | Kubernetes `Service.type=LoadBalancer` — provisions a public IP and routes external traffic to pods |
| **`PYTHONDONTWRITEBYTECODE`** | Environment variable suppressing `.pyc` bytecode files in Docker containers |
| **`PYTHONUNBUFFERED`** | Forces Python output to be unbuffered — important for real-time log streaming in Docker |
| **`TimedRotatingFileHandler`** | Python logging handler that creates a new log file daily and keeps N days of history |
| **Oversampling** | Technique to balance imbalanced datasets by duplicating minority class examples with replacement |
| **COLORMAP_JET** | OpenCV colour map: blue=low → cyan → green → yellow → red=high; used to colour GradCAM heatmaps |
| **`tf.nn.conv2d`** | Low-level TensorFlow 2D convolution op used in TrigConv2D to apply fixed kernel tensors |
| **`get_config()`** | Keras layer method enabling serialisation — required for `model.save()` to persist custom layer parameters |

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

> ⚠️ **Medical Disclaimer (repeated):** Educational and research use only. Not for clinical diagnosis.

---

## 👤 Author

**Tanmoy Saha**
[linkedin.com/in/sahatanmoyofficial](https://linkedin.com/in/sahatanmoyofficial) | sahatanmoyofficial@gmail.com


