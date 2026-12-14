# Sugarcane Disease Detection: Technical Guide and Learning Roadmap

This guide explains the repository from its current source code, not just from
the proposed research design. It is intended as a beginner-friendly reference
for understanding the data, model, training utilities, uncertainty, explainability,
distillation, demo, and research limitations.

> **Source-of-truth rule:** executable code and tests describe what is implemented.
> Architecture documents and phase notes sometimes describe plans or earlier
> versions. Those differences are called out below rather than silently reconciled.

## 1. Executive summary

The central idea is to classify a sugarcane leaf using two kinds of clues:

1. **Visual clue:** an RGB image of the leaf.
2. **Environmental clue:** temperature, relative humidity, soil moisture, and
   rainfall.

The main model encodes the image with Swin-Tiny, encodes the four environmental
values with a small multilayer perceptron (MLP), combines their features using
cross-attention, and produces disease-class scores. The project also contains
utilities for Monte Carlo Dropout (MC-Dropout), Grad-CAM-style heatmaps, and
knowledge distillation to a MobileNetV3-Small student model.

The most important qualification is that **the repository does not currently
pair every dataset photo with measured weather from that photo's location and
time**. The standard configuration uses synthetic images and metadata for
pipeline tests. The real-image dataset path currently generates approximate
metadata from the class label. The field-data GPS/weather synchronization
described in project documents is future work, not an active loader.

### Current disease labels in the dataset code

| Class index | Folder name used by the loader | Model display name |
|---:|---|---|
| 0 | `Healthy Leaves` | Healthy |
| 1 | `Grassy shoot` | Grassy Shoot |
| 2 | `smut` | Smut |
| 3 | `Pokkah Boeng` | Pokkah Boeng |

These are defined in [`src/data/dataset.py`](../src/data/dataset.py). **Red Rot
is discussed in some research text but is not one of these four dataset labels.**
Do not present Red Rot classification as part of this four-class implementation.
Disease symptoms shown in the demo are descriptive strings in code, not
independently verified agricultural references.

## 2. Repository map

| Area | Purpose and implementation status |
|---|---|
| [`src/data/`](../src/data/) | Dataset class, image transforms, and PyTorch DataLoaders. |
| [`src/models/backbone/swin_backbone.py`](../src/models/backbone/swin_backbone.py) | Swin-Tiny image feature extractor. |
| [`src/models/encoders/metadata_encoder.py`](../src/models/encoders/metadata_encoder.py) | Four-value environmental MLP encoder. |
| [`src/models/fusion/cross_attention.py`](../src/models/fusion/cross_attention.py) | Image-query/environment-key-value fusion. |
| [`src/models/sugarcane_classifier.py`](../src/models/sugarcane_classifier.py) | Main model assembly and classification layer. |
| [`src/models/student_classifier.py`](../src/models/student_classifier.py) | MobileNetV3-Small student with concatenation fusion. |
| [`src/training/trainer.py`](../src/training/trainer.py) | One-epoch training, evaluation, and checkpoint saving helpers. |
| [`src/training/metrics.py`](../src/training/metrics.py) | Accuracy and macro F1. |
| [`src/training/distillation.py`](../src/training/distillation.py) | Teacher/student loss and student training epoch. |
| [`src/evaluation/`](../src/evaluation/) | Test evaluation, MC-Dropout, model statistics, and Grad-CAM-style heatmaps. |
| [`demo/app.py`](../demo/app.py) | Gradio comparison demo for five model variants. |
| [`demo/api.py`](../demo/api.py) | Optional FastAPI endpoint; currently has an import/API mismatch described below. |
| [`configs/`](../configs/) | YAML settings for the main model, baselines, and a concatenation ablation. |
| [`tests/`](../tests/) | Unit tests and a synthetic end-to-end training smoke test. |
| [`notebooks/`](../notebooks/) | Notebook-based experiment and evaluation workflows. |
| [`Phases/`](../Phases/) and [`ARCHITECTURE.md`](../ARCHITECTURE.md) | Research plans, walkthroughs, and historical/aspirational descriptions. |

The [`scripts/`](../scripts/) directory,
[`experiments/obj1/results/`](../experiments/obj1/results/),
[`experiments/obj1/plots/`](../experiments/obj1/plots/), and
[`checkpoints/`](../checkpoints/) contain no files at the time this guide was
prepared. The [`src/data/preprocessing/`](../src/data/preprocessing/) and
[`src/models/baselines/`](../src/models/baselines/) packages do not contain the
planned standalone pipelines/models beyond package initialization files.

## 3. Implemented versus documented

| Feature | What the repository currently does |
|---|---|
| Main multimodal classifier | Implemented: Swin-Tiny + metadata MLP + one cross-attention fusion block + linear classifier. |
| Synthetic data | Implemented and used by the standard config. Images are random tensors; labels and metadata are generated. |
| Real image loading | Implemented in `SugarcaneDataset(synthetic=False, images_dir=...)`; reads known class folders recursively. |
| Real paired weather | Not implemented in the dataset loader. `metadata_csv` is accepted but not read. No active EXIF/GPS/weather lookup path is present. |
| Approximate metadata for real images | Implemented, but generated using the image's disease-folder label. This can leak label information. |
| Quality filtering (BRISQUE), deduplication (pHash), KNN imputation, GPS/weather synchronization | Described in documents/plans; not part of the active [`src/data/`](../src/data/) loading path. |
| Image augmentation | Implemented in [`src/data/augmentation.py`](../src/data/augmentation.py). |
| MC-Dropout | Implemented as repeated predictions with dropout enabled; uncertainty is based on probability variance. |
| ECE | A helper is implemented. No repository result proves a particular ECE target was achieved. |
| Grad-CAM++ | The class is named GradCAMPlusPlus, but its weight calculation is a simpler Grad-CAM-style approximation. |
| Knowledge distillation | Loss and one student-training epoch are implemented. The student is MobileNetV3-Small. |
| Severity grading | Not in the main classifier; there is no severity output head in the inspected model code. |
| Disease set of five classes | Not the active dataset/model setup: the config and tests use four classes. |
| Full training orchestration | The reusable loop is implemented; optimizer, scheduler, epoch selection, and much experiment orchestration live in notebooks/docs rather than a single command-line trainer. |
| FastAPI inference | [`demo/api.py`](../demo/api.py) imports `run_inference` and `num_classes` from [`demo/app.py`](../demo/app.py), but that module defines `diagnose_all` and no module-level `run_inference` or `num_classes`. The API endpoint therefore needs repair before it can be considered working. |

## 4. Data: what enters the model

### 4.1 Photo path

For a real image, `SugarcaneDataset` opens the file with Pillow and converts it
to RGB. If no custom transform is supplied, the real-image transform resizes the
image to a square and normalizes it. The training transform additionally applies
random augmentation:

```text
RGB photo
  → resize to 224 × 224
  → sometimes horizontal/vertical flip
  → sometimes rotate, jitter color, apply CLAHE, or blur
  → ImageNet mean/std normalization
  → tensor [3, 224, 224]
```

The exact training augmentation probabilities and normalization constants are
in [`src/data/augmentation.py`](../src/data/augmentation.py). The image is
resized directly to `(224, 224)`, so a non-square source photo can be stretched
or squeezed. There is no active BRISQUE quality filter or pHash deduplicator in
this path.

### 4.2 Metadata values and normalization

The expected feature order is:

```text
[temperature, humidity, soil_moisture, rainfall]
```

Units are degrees Celsius, percent, percent, and millimeters respectively. This
order is used by the dataset, metadata encoder, and demo form.

For real-image mode, the current dataset samples values from a
disease-class-specific climate range and normalizes them as:

```text
temperature_norm   = (temperature - 15) / 30
humidity_norm      = (humidity - 20) / 80
soil_moisture_norm = soil_moisture / 100
rainfall_norm      = rainfall / 300
```

For synthetic mode, the four values are instead generated randomly using
different formulas/ranges in `_generate_synthetic_metadata()`. In demo
inference, `_build_meta()` uses the same min/max-style bounds as the
real-image approximate path. These differences matter: "metadata normalized
to [0, 1]" in a document should not be assumed to describe every code path
exactly.

### 4.3 The two dataset modes

#### Standard configured mode: synthetic

[`configs/obj1_cross_attention.yaml`](../configs/obj1_cross_attention.yaml) sets
`synthetic: true`, and [`src/data/dataloader.py`](../src/data/dataloader.py)
passes that setting to all three splits. In this mode:

- The image is `torch.rand(3, image_size, image_size)`, not a leaf photograph.
- Labels are generated from a seeded random sequence.
- Metadata is random and not a weather observation.
- `synthetic_metadata` is stored by the dataset but does not choose a different
  implementation.

This is useful for checking tensor shapes and whether training code runs. It is
not evidence of disease recognition performance.

#### Real-image mode: explicit folder path

The notebook can create a dataset with `synthetic=False` and `images_dir=...`.
The loader recursively scans folders, assigns labels from folder names, and
splits the discovered images with a seeded random permutation into 80% train,
10% validation, and 10% test.

The folder mapping only includes the four names in the table above. Other
folders in a dataset are ignored. The split is not stratified and does not
group related images by plant, field, or capture session. If near-duplicate
photos or photos of the same plant cross splits, test performance can be
overoptimistic.

The workspace's [`data/raw/thite_6748/`](../data/raw/thite_6748/) directory
also contains folder names such as `Banded Chlorosis`, `Brown Spot`,
`BrownRust`, `Dried Leaves`, `Sett Rot`, `Viral Disease`, and `Yellow Leaf`;
these names are not in the four-label mapping and therefore are not loaded by
this dataset class. The code does not perform class balancing or stratified
splitting.

The standard `get_dataloaders()` helper does not accept an image-directory
argument. The notebook's explicit real-image examples construct
`SugarcaneDataset` directly. Thus setting only `synthetic: false` in the YAML
is not sufficient to make that helper load a real dataset.

Most importantly, this path calls `_get_approximate_metadata(class_idx)`.
That function chooses metadata ranges using the already-known class label.
Consequences:

1. It is not measured environmental data.
2. The metadata is correlated with the answer by construction.
3. The model may exploit that artificial correlation.
4. A multimodal performance gain would not establish that real weather helps.

`metadata_csv` is present in the constructor signature but is not used to load a
CSV. No current path reads GPS or EXIF timestamps to pair a photo with weather.

### 4.4 Dataset flow diagram

```mermaid
flowchart LR
    A[Config synthetic=true] --> B[Random image tensor]
    A --> C[Generated label and random metadata]
    B --> D[Dataset sample]
    C --> D

    E[Folder of real images] --> F[Scan recognized class folders]
    F --> G[Label from folder name]
    G --> H[Seeded 80/10/10 image split]
    E --> I[RGB, resize, normalize/augment]
    G --> J[Approximate metadata sampled from class-specific range]
    I --> K[Dataset sample]
    J --> K

    L[GPS/time + weather CSV/API] -. planned, not wired .-> K
```

## 5. Model architecture and exact dimensions

### 5.1 Main model tensor path

`B` means batch size. The configured batch size is 32, but the model can accept
other batch sizes.

| Stage | One sample | Batch form | What it means |
|---|---:|---:|---|
| Image input | `[3, 224, 224]` | `[B, 3, 224, 224]` | RGB channels, height, width. |
| Environmental input | `[4]` | `[B, 4]` | Four ordered readings. |
| Swin-Tiny visual tokens | `[49, 768]` | `[B, 49, 768]` | 49 positions in a 7×7 feature grid, each with 768 features. |
| Metadata MLP token | `[1, 256]` | `[B, 1, 256]` | One token combining all four readings. |
| Projected visual tokens | `[49, 256]` | `[B, 49, 256]` | A learned 768→256 linear projection. |
| Fused pooled vector | `[256]` | `[B, 256]` | Mean of the 49 fused image-position vectors. |
| Classifier output | `[4]` when configured for 4 classes | `[B, 4]` | Raw class logits, not probabilities. |

```mermaid
flowchart TB
    IMG["Image [B, 3, 224, 224]"] --> SWIN["Swin-Tiny"]
    SWIN --> VT["Visual tokens [B, 49, 768]"]
    VT --> PROJ["Linear projection 768 → 256"]
    PROJ --> Q["Queries [B, 49, 256]"]

    META["Metadata [B, 4]"] --> MLP["Linear 4→64→128→256; ReLU and Dropout"]
    MLP --> KV["One metadata token [B, 1, 256]"]

    Q --> ATT["8-head cross-attention"]
    KV --> ATT
    ATT --> RES["Residual + LayerNorm"]
    RES --> FFN["Feed-forward 256→512→256"]
    FFN --> POOL["Mean over 49 positions"]
    POOL --> FUSED["Fused vector [B, 256]"]
    FUSED --> HEAD["Linear classifier"]
    HEAD --> LOGITS["Logits [B, 4] if num_classes=4"]
```

### 5.2 Metadata MLP and activation functions

The metadata encoder applies:

```text
Linear(4 → 64) → ReLU → Dropout(0.1)
Linear(64 → 128) → ReLU → Dropout(0.1)
Linear(128 → 256) → unsqueeze(token dimension)
```

The fusion feed-forward block is:

```text
Linear(256 → 512) → ReLU → Dropout(0.1) → Linear(512 → 256)
```

The student classifier uses ReLU and Dropout(0.2) in its small fusion head.
Swin-Tiny is supplied by `timm`; the wrapper does not override its internal
activation. Standard Swin-Tiny uses GELU. This should not be confused with the
explicit ReLU layers in the project-owned MLPs.

The main classifier returns raw **logits**. Training uses
`CrossEntropyLoss`, which handles the normalized class probability calculation
internally. The explicit `softmax` calls appear in MC-Dropout inference.

### 5.3 Cross-attention: what Q, K, and V mean here

The code sets:

```text
Q = projected visual tokens      [B, 49, 256]
K = metadata token               [B,  1, 256]
V = metadata token               [B,  1, 256]
```

The standard attention formula is:

```text
Attention(Q, K, V) = softmax(Q Kᵀ / √dₖ) V
```

- **Query (Q):** image-position feature asking for context.
- **Key (K):** metadata representation used to calculate a match score.
- **Value (V):** metadata representation passed into the result.
- **Softmax:** turns scores into weights that sum to one.
- **Multi-head:** repeats attention with several learned projections; here there
  are 8 heads.

There is a critical implementation detail: the metadata encoder produces **one
key/value token**, not four tokens. For each query, softmax is taken over a
sequence of length one, so that one attention weight is necessarily 1. The
attention layer therefore cannot choose “humidity rather than rainfall” as
separate tokens. Those four variables have already been mixed by the metadata
MLP. The weather representation can still be transformed and added to each
visual position, but the attention map is not selecting among four independent
environment tokens. For example, even if a query/key score is `1.5`, with only
one key the attention softmax is `softmax([1.5]) = [1]`; the single value is
passed through with weight 1.

After attention, the code adds the projected image features as a residual,
applies LayerNorm, applies a feed-forward block and a second LayerNorm, then
averages over the 49 positions. There is one fusion block in the assembled
model; documents describing a configurable two-layer stack do not match this
implementation.

### 5.4 Concatenation comparison model

The demo's concatenation model does not use cross-attention:

```text
Visual tokens [B, 49, 768] → mean pool → [B, 768]
Metadata [B, 4] → MLP → [B, 1, 256] → squeeze → [B, 256]
Concatenate → [B, 1024] → Linear → class logits
```

This is simpler than cross-attention. However, the comparison is only a fair
scientific ablation if both models use the same split, preprocessing, training
budget, initialization policy, and model-selection process. The repository
contains notebook experiments and documentation about comparisons, but not
tracked raw result artifacts in
[`experiments/obj1/results/`](../experiments/obj1/results/).

## 6. Training: actual reusable loop

The reusable training functions are in
[`src/training/trainer.py`](../src/training/trainer.py).

```text
For every batch:
  get image, metadata, and integer label
  clear old gradients
  compute logits = model(image, metadata)
  compute cross-entropy loss against labels
  backpropagate loss
  optimizer updates trainable weights
```

During training, the main model is put in train mode and both branches are
included in the forward pass. In the example training workflows, the optimizer
receives `model.parameters()`, so both the Swin and metadata/fusion/classifier
parameters are optimized. Validation switches to evaluation mode and disables
gradient computation.

The core helper does **not** create an optimizer, scheduler, early-stopping
policy, or “best checkpoint” rule. Those are supplied by notebook workflows or
phase instructions. The YAML config lists batch size 32, 30 epochs, learning
rate `1e-4`, and weight decay `1e-4`. Notebook cells use AdamW and some
experiment workflows add schedulers. Do not assume one notebook's scheduler
settings are automatically used by `get_dataloaders()` or
[`trainer.py`](../src/training/trainer.py).

`save_checkpoint()` stores epoch, model state, and optimizer state.
`load_checkpoint()` in the evaluator restores the model state for evaluation;
there is no complete resume-training orchestration in the reusable trainer.

### Training flow

```mermaid
flowchart TD
    A[Dataset sample: image, metadata, label] --> B[DataLoader batch]
    B --> C[Main model forward pass]
    C --> D[Class logits]
    D --> E[CrossEntropyLoss]
    E --> F[Backward: compute gradients]
    F --> G[Optimizer step]
    G --> H[Next batch]
    H --> B
    H --> I[End of epoch]
    I --> J[Validation in eval/no-grad mode]
    J --> K[Accuracy and macro F1]
    K --> L[Notebook decides checkpoint/scheduler policy]
```

### What the tests demonstrate

The tests verify shapes, basic forward passes, non-crashing training/evaluation
helpers, and selected output properties. The integration test performs one
synthetic training epoch. These tests are valuable software checks, but they do
not establish real-world disease accuracy or scientific validity.

## 7. Evaluation and reported results

`compute_metrics()` returns:

- **Accuracy:** fraction of all examples predicted correctly.
- **Macro F1:** calculates F1 per class and averages the classes equally.
  This prevents a large class from completely dominating the summary.

The test evaluator can also print a scikit-learn classification report
(including per-class precision/recall/F1) and produce a confusion matrix.
ROC-AUC and PR-AUC are not in the core evaluation implementation.

The README and phase documents report model scores (for example Cross-Attention
test accuracy `0.886` and macro F1 `0.873`). At inspection time, the repository
has no checkpoint files under [`checkpoints/`](../checkpoints/) and no files
under [`experiments/obj1/results/`](../experiments/obj1/results/) to
independently reproduce those values here.
Treat them as **documented claims**, not as newly verified results from this
guide. The README also gives different split/class descriptions in different
sections, so dataset counts should be checked against the exact notebook run
and saved split files before being presented.

## 8. Uncertainty: repeated guesses and calibration

The MC-Dropout implementation first puts the model in evaluation mode, then
turns its `Dropout` modules back on. It runs the same image and metadata
multiple times and applies softmax to each set of logits.

For pass `t` and class `c`, let `p(t,c)` be its predicted probability:

```text
mean_probability(c) = average_t p(t,c)
confidence          = max_c mean_probability(c)
uncertainty          = max_c variance_t p(t,c)
```

In everyday language: confidence is the average top guess; uncertainty is how
much the class probabilities jump around between tries.

For `N` passes, the per-class population variance is
`Var(c) = (1/N) Σ_t (p(t,c) - mean_probability(c))²`. The implementation
returns the largest class variance.

```mermaid
flowchart LR
    A[Same image + metadata] --> B1[Pass 1 with dropout]
    A --> B2[Pass 2 with dropout]
    A --> B3[... up to N passes]
    B1 --> C[Softmax probabilities]
    B2 --> C
    B3 --> C
    C --> D[Average probabilities]
    C --> E[Variance across passes]
    D --> F[Prediction + confidence]
    E --> G[Variance-based uncertainty]
    F --> H[Optional ECE calculation with labels]
```

`mc_predict()` defaults to 50 passes; the Gradio demo explicitly uses 30 for
models marked as uncertainty-capable and one pass for image-only baselines. The
README also mentions 30. Report the setting used by the specific caller.

The ECE helper groups predictions into confidence bins, compares average
confidence with the fraction correct in each bin, and takes a weighted average
of the absolute differences:

```text
ECE = Σ_m (|bin_m| / N) × |accuracy(bin_m) - confidence(bin_m)|
```

ECE measures calibration; it does not itself change the model's predictions.

Important distinctions:

- MC-Dropout variance is the implemented uncertainty value.
- Entropy is mentioned in some architecture text but is not returned by
  `mc_predict()`.
- There is no separate learned `UncertaintyHead` in the main model code.
- ECE is implemented as a helper, but no tracked experiment result here proves
  a target ECE value.
- Repeated-dropout disagreement mainly approximates model uncertainty; the
  repository does not separately estimate all sources of uncertainty.

## 9. Explainability: Grad-CAM implementation

The `GradCAMPlusPlus` class hooks a late Swin layer, captures its activations
and gradients for a chosen class score, pools gradients into weights, and
combines the weights with activations. It then applies ReLU, reshapes 49 values
to a 7×7 map, upsamples to 224×224, normalizes, and overlays a color heatmap.

```text
Image + metadata → model → selected class score
                         │
                         ├─ gradients at selected Swin stage
                         └─ activations at selected Swin stage
                                      ↓
                             weighted 7 × 7 map
                                      ↓
                             resize to 224 × 224
                                      ↓
                              heatmap overlay
```

The current weight calculation uses the mean gradient across channels and a
weighted activation sum. It is a **Grad-CAM-style approximation**, not the
full Grad-CAM++ alpha-weight equation, despite the class name. It is hard-coded
for a 7×7 feature grid and 224×224 input. Tests verify output shape/range, not
that highlighted pixels are a faithful causal explanation.

## 10. Knowledge distillation

The teacher is the main Swin-Tiny + metadata + cross-attention classifier. The
student uses a MobileNetV3-Small image encoder and the same type of metadata
encoder:

```mermaid
flowchart LR
    IMG[Image] --> T[Swin-Tiny teacher]
    META[Four metadata values] --> TM[Teacher metadata encoder]
    T --> TF[Cross-attention fusion]
    TM --> TF
    TF --> TL[Teacher logits]

    IMG --> S[MobileNetV3-Small student]
    META --> SM[Student metadata encoder]
    S --> SC[Visual vector 1024]
    SM --> SE[Metadata vector 256]
    SC --> CAT[Concatenate: 1280]
    SE --> CAT
    CAT --> SH[MLP head]
    SH --> SL[Student logits]

    TL -. softened class probabilities .-> LOSS[Combined distillation loss]
    SL --> LOSS
    LABEL[True label] --> LOSS
```

The student concatenates a 1024-number visual vector and 256-number metadata
vector, creating `[B, 1280]`. Its head is `Linear(1280→256)`, ReLU,
Dropout(0.2), then a final linear classifier.

The loss in `distillation_loss()` is:

```text
p_teacher = softmax(teacher_logits / T)
log_p_student = log_softmax(student_logits / T)
L_KD = T² × KL(p_teacher || p_student)
L_hard = CrossEntropy(student_logits, true_labels)
L_total = α × L_hard + (1 - α) × L_KD
```

Defaults are `T = 4` and `α = 0.5`. Temperature softens class probabilities;
the `T²` factor rescales the distillation term. Alpha controls the mix:
`0.5` gives equal formula weights to the true-label and teacher-guidance terms.
The teacher is evaluated under `no_grad`; the student receives gradients.

The code's call to `torch.nn.functional.kl_div(input=student_log_probs,
target=teacher_probs)` computes teacher-to-student KL divergence. The docstring
currently writes the KL order the other way around; the executed operation is
the authoritative behavior.

The repository includes student training and shape/parameter-ratio tests. It
does not contain tracked benchmark output proving inference latency, energy
use, MACs/FLOPs, or a particular accuracy-retention figure. The model-stat
helper returns `torchinfo`'s multiply-add count (MAC-like), which should not be
reported as FLOPs without a clearly stated conversion convention.

## 11. Demo and deployment paths

### Gradio

The Gradio app asks for an image and four environmental values. It converts the
photo to RGB, resizes and normalizes it, normalizes the form values using
configured min/max bounds, and runs five models: Cross-Attention, concatenation,
student, ResNet50, and EfficientNet-B3. It displays each model's prediction
card and a heatmap from the Cross-Attention model.

The app loads checkpoints during module import from
[`checkpoints/`](../checkpoints/). Those checkpoint files are not present in
the inspected workspace, so the demo needs
the expected external `.pt` files before it can start. It does not collect
weather automatically; the user supplies the numbers.

### FastAPI

The API defines a `/diagnose` endpoint with an uploaded image and optional form
values, but it imports `run_inference` and `num_classes` from
[`demo/app.py`](../demo/app.py). The Gradio app defines
`diagnose_all` and no `run_inference` symbol. Therefore the API import path
currently appears broken. The declared project dependencies also do not list
FastAPI/Uvicorn as core dependencies. Treat API deployment as unfinished until
this is fixed and tested.

Neither demo path visibly rejects out-of-range values before normalization.
The Gradio sliders constrain their UI inputs, but direct API requests would
need explicit validation.

## 12. Configuration and technical stack

The main config sets four classes, image size 224, metadata dimension 4,
batch size 32, 300 synthetic examples, learning rate `1e-4`, weight decay
`1e-4`, and 30 epochs. `SugarcaneClassifier` has a constructor default of six
classes, so callers should pass `num_classes=4`; the integration test does.

| Technology | Use in this project |
|---|---|
| PyTorch | Tensors, neural-network modules, training, gradients, checkpoints. |
| `timm` | Swin-Tiny and MobileNet/ResNet/EfficientNet model construction. |
| torchvision | Image transforms in the real dataset fallback and demo. |
| Pillow | Opening images and converting to RGB. |
| Albumentations | Training-time image augmentation. |
| NumPy | MC-Dropout probability stacking and ECE calculations. |
| scikit-learn | Accuracy, macro F1, classification report, confusion matrix. |
| OpenCV | Colorizing and overlaying Grad-CAM heatmaps. |
| PyYAML | Reading YAML configuration. |
| torchinfo | Parameter and multiply-add summary helper. |
| Gradio | Interactive five-model demo. |
| FastAPI | Optional API declaration, currently blocked by the missing import target. |
| pytest | Unit and integration tests. |

[`pyproject.toml`](../pyproject.toml) also declares additional packages for research notebooks,
visualization, experiment tracking, and development. A dependency declaration
does not by itself prove a feature is used in the active training path.

## 13. Research validity: what can and cannot be concluded

| Concern | Why it matters | Current evidence/status |
|---|---|---|
| Synthetic default data | Random pixels cannot demonstrate disease recognition. | Main YAML enables synthetic mode; tests use synthetic samples. |
| Class-conditioned approximate metadata | Metadata is generated from the target class, creating a shortcut/label leakage risk. | Implemented in `_get_approximate_metadata()`. |
| Missing real photo-weather pairing | Cannot validate the central claim that real environmental context helps. | No CSV, EXIF, GPS, or weather lookup is used by current dataset code. |
| Image-level random split | Related images can land in both train and test splits. | Real loader uses random permutation; no plant/session grouping or duplicate removal. |
| Folder class subset | Other dataset folders are ignored by the four-class mapping. | Exact mapping is in [`src/data/dataset.py`](../src/data/dataset.py); raw folder names include more categories. |
| Cross-attention with one metadata token | No attention choice among separate weather-feature tokens. | Metadata shape is `[B,1,256]`. |
| Baseline fairness | Different seeds, pretraining, data, or epoch policies can confound model comparisons. | Must be checked in the exact notebook run; config files alone do not prove fairness. |
| Uncertainty validation | Variance can be computed without proving calibrated/clinically useful uncertainty. | MC helper and ECE helper exist; no tracked calibration results found. |
| Grad-CAM++ naming | The implementation is Grad-CAM-style rather than the full Grad-CAM++ weighting. | Source calculation and tests show approximation/shape validation only. |
| Reported metrics | Numbers without checkpoint, split, and run evidence are not independently reproducible. | README/phase docs contain results; experiment result and checkpoint folders are empty in this workspace. |
| API path | A broken endpoint cannot serve as a validated deployment. | Missing `run_inference` and module-level `num_classes` imports from [`demo/api.py`](../demo/api.py). |

The main defensible software contribution is an implemented multimodal model
pipeline and accompanying utilities. Whether it demonstrates a research
improvement requires paired real data, leakage-safe splits, controlled
baselines, repeatable runs, and saved evaluation artifacts.

## 14. Complete implemented-system diagram

```mermaid
flowchart TB
    subgraph DATA["Data options"]
      SYN["Configured default: random tensors and metadata"]
      REAL["Explicit real-image folder mode"]
      LABEL["Folder-derived 4-class label"]
      APPROX["Synthetic class-conditioned metadata"]
      WEATHER["Real GPS/time matched weather"]
      REAL --> LABEL
      LABEL --> APPROX
      WEATHER -. future work; not loaded .-> REAL
    end

    SYN --> SAMPLE[Image + metadata + label sample]
    LABEL --> SAMPLE
    APPROX --> SAMPLE

    SAMPLE --> DL[DataLoader]
    DL --> MODEL["Swin-Tiny + Metadata MLP + Cross-Attention"]
    MODEL --> LOGITS[Class logits]
    LOGITS --> LOSS[Cross-entropy training]
    LOSS --> OPT[Optimizer updates]
    MODEL --> MC["Optional MC-Dropout repeated inference"]
    MC --> PRED[Mean probabilities + variance]
    MODEL --> CAM["Optional Grad-CAM-style heatmap"]
    PRED --> DEMO[Gradio comparison UI]
    CAM --> DEMO
    MODEL -. teacher logits .-> KDLOSS["Distillation loss"]
    SAMPLE --> SDATA["Student image + metadata"]
    SDATA --> STUDENT["Optional MobileNetV3-Small student"]
    STUDENT --> KDLOSS
    SAMPLE -. true label .-> KDLOSS
    KDLOSS -. updates student .-> STUDENT
```

## 15. Learning roadmap

This order builds prerequisites before advanced topics. The detailed lessons
should be taken interactively, one module at a time.

| Order | Module | Prerequisites |
|---:|---|---|
| 1 | Research problem, classes, inputs, and what the current code truly does | None |
| 2 | Python tensors, shapes, batches, and image representation | Module 1 |
| 3 | Neural-network basics: weights, bias, activations, logits, loss | Module 2 |
| 4 | Training: forward pass, backpropagation, optimizer, epochs, validation | Module 3 |
| 5 | Image preprocessing and augmentation | Modules 2–4 |
| 6 | CNN concepts and image-only baselines | Modules 3–5 |
| 7 | Transformers, patches, Swin-Tiny, and attention | Modules 3–6 |
| 8 | MLP metadata encoding and normalization | Modules 2–4 |
| 9 | Cross-attention math and the one-metadata-token limitation | Modules 7–8 |
| 10 | Metrics, class imbalance, data leakage, and fair evaluation | Modules 1–9 |
| 11 | Uncertainty: MC-Dropout, variance, calibration, ECE | Modules 3–4, 10 |
| 12 | Grad-CAM and limitations of the current Grad-CAM++ implementation | Modules 6–7, 10 |
| 13 | Teacher/student distillation, KL divergence, temperature | Modules 3–4, 10 |
| 14 | Demo/inference workflow and deployment limitations | Modules 1–13 |
| 15 | Research validity, reproducibility, and defense questions | All previous modules |

## 16. Module 1 — the research problem

### Beginner explanation

The project is trying to answer this question:

> Can a computer classify a sugarcane leaf better when it sees both the leaf
> picture and environmental information, instead of only the picture?

Imagine two leaves that look similar in a photo. The model's idea is that
temperature, humidity, soil moisture, or rainfall might offer extra clues. A
model that uses different kinds of clues is called a **multimodal model**:
“multi” means many, and “modalities” means kinds of information.

### Technical explanation

The input can be written as a pair:

```text
(X_image, X_environment)
```

where `X_image` is an RGB tensor and `X_environment` is a four-value vector.
The model maps both through separate encoders, fuses their learned
representations, and produces class logits:

```text
f_image = ImageEncoder(X_image)
f_env   = MetadataEncoder(X_environment)
fused   = Fusion(f_image, f_env)
logits  = Classifier(fused)
```

For the implemented main model, the image encoder is Swin-Tiny, the metadata
encoder is an MLP, and the fusion block is cross-attention. The dataset code
uses four labels. This describes the software architecture; it does **not**
prove that environmental context improves disease recognition, especially
because current metadata is synthetic or class-conditioned.

### Module 1 diagram

```text
Leaf pixels ─────┐
                 ├── model combines clues ──→ one of four class scores
Four environment ┘
values
```

### Key distinction

- **What is built:** code that accepts an image and four numbers.
- **What is hypothesized:** real environmental information may improve
  classification.
- **What still needs evidence:** a fair experiment using correctly paired,
  measured metadata and leakage-safe data splits.

### Knowledge check — answer these before moving to Module 2

1. What are the two kinds of input the main model accepts?
2. In your own words, what does “multimodal” mean?
3. Does the current real-image loader obtain real weather measurements for each
   photograph? What does it do instead?
4. Why could metadata generated using the disease label make test results
   misleading?
5. What experiment would you need before claiming that real environmental
   information improves disease classification?

## 17. Main code reference map

| Question | Start here |
|---|---|
| How are labels, images, splits, and metadata returned? | [`src/data/dataset.py`](../src/data/dataset.py) |
| What transforms/augmentations are applied? | [`src/data/augmentation.py`](../src/data/augmentation.py) |
| How are train/validation/test loaders made? | [`src/data/dataloader.py`](../src/data/dataloader.py) |
| How are image features produced? | [`src/models/backbone/swin_backbone.py`](../src/models/backbone/swin_backbone.py) |
| How are four metadata values encoded? | [`src/models/encoders/metadata_encoder.py`](../src/models/encoders/metadata_encoder.py) |
| How do image and metadata features meet? | [`src/models/fusion/cross_attention.py`](../src/models/fusion/cross_attention.py) |
| How is the full teacher assembled? | [`src/models/sugarcane_classifier.py`](../src/models/sugarcane_classifier.py) |
| How does one training/evaluation epoch work? | [`src/training/trainer.py`](../src/training/trainer.py) |
| Which metrics are returned? | [`src/training/metrics.py`](../src/training/metrics.py) |
| How is the test report made? | [`src/evaluation/evaluator.py`](../src/evaluation/evaluator.py) |
| How is uncertainty estimated? | [`src/evaluation/mc_dropout.py`](../src/evaluation/mc_dropout.py) |
| How are heatmaps generated? | [`src/evaluation/gradcam.py`](../src/evaluation/gradcam.py) |
| How is distillation performed? | [`src/training/distillation.py`](../src/training/distillation.py) and [`src/models/student_classifier.py`](../src/models/student_classifier.py) |
| How does the interactive demo work? | [`demo/app.py`](../demo/app.py) |
| What is the intended research design? | [`README.md`](../README.md), [`ARCHITECTURE.md`](../ARCHITECTURE.md), and [`docs/objectives/obj1_cross_attention.md`](./objectives/obj1_cross_attention.md) |

## 18. Detailed workflow with code line references

This section follows one sample through the actual repository. Line links jump
to the relevant source location. The simple descriptions tell you what that
code is doing without requiring you to already know PyTorch.

### One-picture overview

```mermaid
flowchart TD
    CFG["YAML config: 4 classes, 224px, synthetic=true"]
    CFG --> DATA["SugarcaneDataset creates sample"]
    DATA --> BATCH["DataLoader makes batches"]
    BATCH --> IN["image [B,3,224,224] + metadata [B,4]"]
    IN --> BACK["Swin-Tiny: image → [B,49,768]"]
    IN --> META["Metadata MLP: four values → [B,1,256]"]
    BACK --> FUSE["Cross-attention fusion"]
    META --> FUSE
    FUSE --> POOL["Mean over 49 image locations → [B,256]"]
    POOL --> CLS["Linear classifier → [B,4] logits"]
    CLS --> LOSS["Cross-entropy compares scores to labels"]
    LOSS --> BP["Backpropagation + optimizer update"]
    BP --> VAL["Validation: accuracy and macro F1"]
    CLS --> MC["Optional MC-Dropout repeated predictions"]
    MC --> RESULT["Mean class probabilities + variance"]
    CLS --> CAM["Optional Grad-CAM-style heatmap"]
    RESULT --> DEMO["Gradio displays five model predictions"]
    CAM --> DEMO
```

### Step-by-step: building and training the model

#### Step 1 — Read the experiment settings

Open [`configs/obj1_cross_attention.yaml`](../configs/obj1_cross_attention.yaml)
at [line 9](../configs/obj1_cross_attention.yaml#L9). It sets four classes;
[lines 11–16](../configs/obj1_cross_attention.yaml#L11) set image size 224,
four metadata fields, batch size 32, 300 synthetic examples, and synthetic
mode. [Lines 27–29](../configs/obj1_cross_attention.yaml#L27) give 30 epochs
and learning/weight-decay values.

**In simple words:** this is the model's recipe card. It says what size the
picture is, how many examples to make, how many disease answers exist, and
whether to use made-up sample data.

#### Step 2 — Create the train, validation, and test datasets

[`get_dataloaders()`](../src/data/dataloader.py#L10) reads the synthetic setting
and makes three dataset objects. Its train, validation, and test setup starts
at [lines 19](../src/data/dataloader.py#L19), [27](../src/data/dataloader.py#L27),
and [35](../src/data/dataloader.py#L35). It then wraps them in PyTorch
`DataLoader`s at [lines 43–62](../src/data/dataloader.py#L43). The training
loader shuffles examples; validation and test do not.

The dataset constructor and mode selection are in
[`SugarcaneDataset.__init__()`](../src/data/dataset.py#L58). Synthetic splitting
uses an 80/10/10 division at
[`_setup_synthetic()`](../src/data/dataset.py#L86); with 300 configured items,
that means 240 train, 30 validation, and 30 test examples.

**In simple words:** the DataLoader packs examples into groups (usually 32) so
the model can process a small stack at once. The training groups are shuffled
so the model doesn't always see examples in the same order.

#### Step 3 — Notice what the configured data really is

The default synthetic sample is made in
[`_get_synthetic_sample()`](../src/data/dataset.py#L189). It creates random
pixel values with `torch.rand`, random metadata through
[`_generate_synthetic_metadata()`](../src/data/dataset.py#L260), and a
generated integer class label.

**Important:** this default path does not load sugarcane photos. The transforms
passed by the DataLoader are not applied by `_get_synthetic_sample()`. This
mode checks whether the software pipeline runs; it does not train a genuine
disease recognizer.

For real-image mode, folder scanning and class-label assignment are in
[`_setup_real()`](../src/data/dataset.py#L109). Real photos are opened and
converted to RGB in
[`_get_real_sample()`](../src/data/dataset.py#L195). However, metadata is
created from the known folder label by
[`_get_approximate_metadata()`](../src/data/dataset.py#L222). This is
approximate synthetic data—not weather measured beside the photo—and can leak
information about the answer into the input.

#### Step 4 — Prepare each real photo

Training image changes are in
[`get_train_transforms()`](../src/data/augmentation.py#L5): resize, random
flips, rotation, color jitter, CLAHE, blur, ImageNet normalization, and tensor
conversion. Validation/test use the simpler
[`get_val_transforms()`](../src/data/augmentation.py#L23): resize, normalize,
convert to tensor.

**In simple words:** resizing gives each picture the same canvas size.
Augmentation makes slightly changed versions during training so the model
doesn't memorize only one exact angle or brightness. This augmentation is used
when processing real images through the transforms, not the synthetic tensor
path described above.

#### Step 5 — Turn the picture into visual clues

[`SwinBackbone`](../src/models/backbone/swin_backbone.py#L6) builds the
Swin-Tiny image encoder; its `forward()` starts at
[line 30](../src/models/backbone/swin_backbone.py#L30). For a batch, the
expected output is `[B,49,768]`: 49 spatial feature notes, each with 768
numbers. If `timm` returns a four-dimensional feature grid, the wrapper flattens
its height and width into the 49-note sequence at
[line 45](../src/models/backbone/swin_backbone.py#L45).

**In simple words:** Swin-Tiny looks at the image and turns different regions
into number descriptions. The later model works with those descriptions rather
than raw pixels.

#### Step 6 — Turn four weather values into one context note

[`MetadataEncoder`](../src/models/encoders/metadata_encoder.py#L5) defines the
metadata MLP. Its layers at [lines 17–24](../src/models/encoders/metadata_encoder.py#L17)
map four values through 64, then 128, then 256 features, with ReLU and Dropout
between layers. `forward()` adds the single-token dimension at
[line 30](../src/models/encoders/metadata_encoder.py#L30).

So `[B,4]` becomes `[B,1,256]`: one 256-number context note per example. This
isn't four separate attention tokens; the MLP has already combined the four
environment measurements.

#### Step 7 — Combine the visual and environment clues

The full model's `forward()` is in
[`SugarcaneClassifier`](../src/models/sugarcane_classifier.py#L16):

1. The backbone makes visual features.
2. The metadata encoder makes one context token.
3. The fusion block combines them.
4. A linear layer produces class logits.

The projection, eight-head attention, residual/normalization, and feed-forward
layers are defined in
[`CrossAttentionFusion`](../src/models/fusion/cross_attention.py#L4). Its
forward pass begins at
[line 27](../src/models/fusion/cross_attention.py#L27). The image tokens are
projected from 768 to 256 features, used as queries, and the metadata token is
used as both key and value at [lines 29–33](../src/models/fusion/cross_attention.py#L29).
The 49 positions are averaged at
[line 38](../src/models/fusion/cross_attention.py#L38), producing `[B,256]`.

**In simple words:** the image regions are the questions, and the encoded
weather is the context offered to each region. Because there is just one
weather token, attention cannot select one separate token for humidity and a
different one for rainfall.

#### Step 8 — Produce disease scores

The final linear layer is created in
[`SugarcaneClassifier.__init__()`](../src/models/sugarcane_classifier.py#L9).
The classifier call and returned logits are at
[lines 20–21](../src/models/sugarcane_classifier.py#L20). With `num_classes=4`,
the output is `[B,4]`, one raw score for each class. The model's constructor
default is six classes, so training/demo callers should explicitly construct it
with four; the integration test does this.

**In simple words:** the four output scores are not yet percentages. They are
the model's raw votes for Healthy, Grassy Shoot, Smut, and Pokkah Boeng.

#### Step 9 — Compare the scores with the correct answers and learn

The training loop is
[`train_one_epoch()`](../src/training/trainer.py#L8). It reads image, metadata,
and label from each batch at [lines 14–16](../src/training/trainer.py#L14),
clears old gradients, runs the model and calculates the supplied loss at
[lines 18–22](../src/training/trainer.py#L18), then backpropagates and updates
weights at [lines 24–25](../src/training/trainer.py#L24).

The core helper receives the optimizer and loss from its caller. The
integration test shows one concrete setup: AdamW and cross-entropy at
[`tests/integration/test_full_pipeline.py`](../tests/integration/test_full_pipeline.py#L22).
The class's accuracy and macro-F1 calculations are in
[`compute_metrics()`](../src/training/metrics.py#L4).

**In simple words:** the model makes guesses, the loss measures how wrong the
guesses are, and backpropagation helps adjust the internal numbers so future
guesses can improve. The optimizer is the rule that applies those adjustments.

#### Step 10 — Validate and save model weights

[`evaluate()`](../src/training/trainer.py#L32) runs without training updates,
collects class guesses, and calculates metrics. The helper for writing model
and optimizer state is
[`save_checkpoint()`](../src/training/trainer.py#L60). Best-checkpoint
selection and complete multi-epoch orchestration are not implemented in this
file; notebook code decides when to call the helper.

**In simple words:** validation is a practice exam on examples not used for
that training update. A checkpoint is a saved snapshot of the model's learned
settings.

### After training: uncertainty and visual explanation

#### Optional uncertainty estimate

[`mc_predict()`](../src/evaluation/mc_dropout.py#L18) runs the model multiple
times with Dropout active. The repeated passes and Softmax are at
[lines 47–55](../src/evaluation/mc_dropout.py#L47); the returned average
confidence and largest probability variance are at
[lines 57–61](../src/evaluation/mc_dropout.py#L57).

**In simple words:** it asks the model the same question several times while
slightly changing its internal Dropout gates. Similar answers mean low
variance; answers that jump around mean higher variance. This is not a
guarantee that a confident answer is correct.

#### Optional heatmap

[`GradCAMPlusPlus.__call__()`](../src/evaluation/gradcam.py#L44) selects a
class score, obtains gradients and activations, builds a 7×7 map and resizes it.
[`apply_heatmap()`](../src/evaluation/gradcam.py#L109) overlays that map on the
photo. The code is a Grad-CAM-style approximation despite the class name; it
does not implement the full Grad-CAM++ weighting formula.

**In simple words:** the heatmap colors parts of the leaf that influenced a
chosen class score. It is an explanation aid, not proof the model reasoned
correctly.

### Separate side workflow: making a smaller student

Knowledge distillation is separate from the teacher's ordinary training
workflow. [`StudentClassifier`](../src/models/student_classifier.py#L11) builds
a MobileNetV3-Small plus metadata encoder; its image and metadata features are
concatenated before classification in
[`forward()`](../src/models/student_classifier.py#L42). The loss function is
[`distillation_loss()`](../src/training/distillation.py#L6), which combines
true-label cross-entropy and teacher-guided KL divergence. One student training
epoch is in
[`train_student_one_epoch()`](../src/training/distillation.py#L52).

**In simple words:** the large teacher gives the smaller student extra advice
about how likely each disease is, in addition to the correct label. The student
is intended to be cheaper to run, but benchmark speed/accuracy claims require
separate measured results.

### Inference workflow in the Gradio demo

[`diagnose_all()`](../demo/app.py#L290) is called when the user clicks the
Gradio button at
[line 448](../demo/app.py#L448). It converts the uploaded image to the model's
tensor format and builds a normalized metadata tensor at
[lines 295–296](../demo/app.py#L295). It then calls `mc_predict()` on each of
the five loaded models at
[lines 300–315](../demo/app.py#L300), and generates a heatmap for the
Cross-Attention model after that.

The demo expects checkpoint files to exist under `checkpoints/`; those files
are absent from the current workspace. The Gradio interface also asks a person
to enter the four environment values—the demo does not get them automatically
from GPS or a weather service.

### What to remember when explaining the real workflow

```text
Configured ordinary loader:
random image + random metadata + generated label
    → DataLoader → multimodal model → logits → synthetic training/evaluation

Explicit real-image loader:
photo + folder-derived label + class-derived approximate metadata
    → model → prediction

Desired future field workflow:
photo + independently measured, time/location-matched weather
    → model → prediction
```

Only the first two paths are represented in current dataset code. The desired
paired field-weather path is not yet wired into the loader. Also,
[`main.py`](../main.py#L1) only prints a greeting; it does not launch model
training. The reusable training pieces are in `src/training/`, and experiment
workflows are in the notebooks.

