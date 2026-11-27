# 🌊 AquaVision — Underwater Image Enhancement & Marine Object Detection

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics YOLO11n](https://img.shields.io/badge/YOLO11n-Ultralytics-00FFFF?logo=yolo&logoColor=black)](https://docs.ultralytics.com/)
[![Gradio](https://img.shields.io/badge/Gradio-Dashboard-FF7C00?logo=gradio&logoColor=white)](https://www.gradio.app/)
[![Datasets](https://img.shields.io/badge/Datasets-UIEB%20%7C%20LSUI%20%7C%20DUO-008080)](docs/DATASETS.md)

**AquaVision** is an end-to-end computer vision system combining **physics-guided underwater image enhancement (`APGNet`)** with **custom-trained marine object detection (`YOLO11n`)**, accompanied by an interactive **Gradio dashboard**. Beyond building the two-stage pipeline, this project systematically investigates a core research question:

> **Does visually enhancing an underwater image necessarily improve downstream object detection accuracy?**

---

## 📑 Table of Contents

- [1. Problem Statement](#-1-problem-statement)
- [2. Motivation & Objectives](#-2-motivation--objectives)
- [3. System Architecture](#-3-system-architecture)
- [4. End-to-End Project Workflow](#-4-end-to-end-project-workflow)
- [5. Enhancement Model (`APGNet`)](#-5-enhancement-model-apgnet)
- [6. Object Detection Model (`YOLO11n`)](#-6-object-detection-model-yolo11n)
- [7. Four Marine Detection Classes](#-7-four-marine-detection-classes)
- [8. Datasets & Statistics](#-8-datasets--statistics)
- [9. Data Preprocessing](#-9-data-preprocessing)
- [10. Training Methodology & Configuration](#-10-training-methodology--configuration)
- [11. Experimental Results & Analysis](#-11-experimental-results--analysis)
- [12. Original vs. Enhanced Image Comparison](#-12-original-vs-enhanced-image-comparison)
- [13. Evaluation Metrics](#-13-evaluation-metrics)
- [14. Visual Results & Qualitative Samples](#-14-visual-results--qualitative-samples)
- [15. Technologies & Libraries](#-15-technologies--libraries)
- [16. Repository Structure](#-16-repository-structure)
- [17. Installation & Requirements](#-17-installation--requirements)
- [18. Running the Notebook & Dashboard](#-18-running-the-notebook--dashboard)
- [19. Challenges Faced](#-19-challenges-faced)
- [20. Limitations](#-20-limitations)
- [21. Future Improvements](#-21-future-improvements)
- [22. Contributors](#-22-contributors)
- [23. References & Acknowledgements](#-23-references--acknowledgements)

---

## 🎯 1. Problem Statement

Underwater images captured in marine environments suffer from wavelength-dependent light absorption and scattering by suspended particles. This results in severe **blue/green color casts, low contrast, haze, blur, and loss of fine structural details**. These degradations hinder both human visual inspection and automated marine organism detection in oceanographic research, habitat monitoring, and underwater robotics.

---

## 💡 2. Motivation & Objectives

### Motivation
- Improve underwater visual clarity using a **learned, physics-guided neural network** rather than static color-correction filters.
- Train a lightweight **YOLO11n** detector capable of localizing small, crowded, low-contrast benthic organisms.
- Rigorously measure whether enhancement helps or hurts object detection under both **original-only** and **mixed-domain** detector training.
- Deliver an accessible **Gradio web interface** for still-image and webcam snapshot inference on CPU.

### Objectives
1. Curate and validate paired enhancement datasets (**UIEB**, **LSUI**) and convert **DUO** COCO annotations into YOLO format.
2. Design, train, and ablate a custom APGNet-inspired enhancement network across UIEB, LSUI, and balanced mixed stages.
3. Train and evaluate `YOLO11n` on original DUO vs. mixed original + APGNet-enhanced DUO (`DUO_YOLO_Mixed`).
4. Quantify detection performance (`Precision`, `Recall`, `mAP@50`, `mAP@50–95`) on original and enhanced held-out test sets.
5. Deploy a two-stage CPU-compatible Gradio dashboard (`APGNet` → `YOLO11n`).

---

## 🏗️ 3. System Architecture

AquaVision executes a **two-stage sequential pipeline**: an input underwater RGB image is first enhanced by `APGNet`, and the enhanced output is passed to custom-trained `YOLO11n` for marine species localization.

```mermaid
flowchart LR
    A["Input Underwater RGB Image<br/>(Upload / Webcam)"] --> B["Preprocessing<br/>Normalize [0,1] + Pad % 16"]
    B --> C["APGNet Enhancer<br/>(144,990 params)"]
    C --> D["Crop Padding + Clamp [0,1]<br/>Enhanced RGB Image"]
    D --> E["Custom YOLO11n Detector<br/>(imgsz=640, conf=0.25)"]
    E --> F["Annotated Image + Species Counts<br/>+ Bounding Box Table + Timing"]

    subgraph APGNet ["APGNet Internal Branches"]
        direction TB
        C1["Physics Branch (SmallUNet)<br/>Transmission T + Background B"]
        C2["Detail Branch (SmallUNet)<br/>Residual Detail Enhancement"]
        C3["Adaptive Fusion Gate<br/>G * Phys + (1 - G) * Detail"]
        C4["Uncertainty Branch + Refine<br/>Final Enhanced Output"]
        C1 --> C3
        C2 --> C3
        C3 --> C4
    end
```

For full layer-by-layer specifications and loss equations, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 🔄 4. End-to-End Project Workflow

```mermaid
flowchart TD
    S1["1. Enhancement Datasets<br/>UIEB (890) & LSUI (4,279)"] --> S2["2. 3-Stage APGNet Training<br/>UIEB -> LSUI Fine-tune -> Mixed UIEB+LSUI"]
    S2 --> S3["3. Enhancement Evaluation<br/>PSNR / SSIM & Branch Ablation"]
    S3 --> S4["4. DUO Dataset Preparation<br/>COCO JSON -> YOLO Format (7,782 imgs)"]
    S4 --> S5["5. Generate APGNet-Enhanced DUO<br/>6,671 Train + 1,111 Test Images"]
    S5 --> S6["6. YOLO11n Training Experiments<br/>Exp A: Original DUO | Exp B: Mixed DUO"]
    S6 --> S7["7. Held-Out Test Evaluation<br/>Original vs. Enhanced DUO (1,111 imgs)"]
    S7 --> S8["8. Gradio Dashboard Deployment<br/>CPU Two-Stage Inference"]
```

---

## ✨ 5. Enhancement Model (`APGNet`)

> **Implementation Note:** As noted in the project presentation, AquaVision's `APGNet` ([models/apgnet.py](models/apgnet.py)) is a **custom APGNet-inspired CNN** (`144,990` parameters at `ch=16`), not an exact reproduction of the original published APGNet paper.

- **Backbone (`SmallUNet`)**: 3-level encoder–decoder using `Conv2d(3x3)` + `GroupNorm(8)` + `GELU`, `MaxPool2d(2)`, and bilinear skip connections.
- **Physics Branch**: Estimates transmission map $T(x) \in [0.05, 1.0]$ and global background light $B \in (0, 1)^3$ via `AdaptiveAvgPool2d(1)` + MLP, inverting the underwater image formation model:
  $$J_{\text{phys}}(x) = \text{clamp}\left(\frac{I(x) - B(1 - T(x))}{T(x)},\; 0,\; 1\right)$$
- **Detail Branch**: Zero-initialized `SmallUNet` predicting residual high-frequency details $J_{\text{detail}} = \text{clamp}(I + \Delta, 0, 1)$.
- **Adaptive Fusion Gate**: Learns a spatial blending map $G \in (0, 1)$ over `[I, J_phys, J_detail]` to fuse `J_fuse = G * J_phys + (1 - G) * J_detail`.
- **Uncertainty-Guided Refinement**: Predicts log-uncertainty $U = 3 \tanh(\cdot / 3)$ and applies a final residual refinement gated by $\sigma(U)$.
- **Multi-Term Loss ([models/losses.py](models/losses.py))**: Weighted sum of `L1` (`1.0`), `1 - SSIM` (`0.2`), `Fusion L1` (`0.5`), `Physics Reconstruction L1` (`0.1`), `Uncertainty` (`0.1`), and `Color Consistency L1` (`0.05`).

---

## 🎯 6. Object Detection Model (`YOLO11n`)

- **Architecture**: Ultralytics `YOLO11n` (nano variant) — `101` layers, `2,597,780` parameters, `6.4 GFLOPs` (from the mixed-model validation summary).
- **Input Size**: `640 × 640`
- **Inference Threshold**: Confidence `0.25` (configurable in the earlier standalone detection UI; fixed at `0.25` in the final two-stage dashboard).

---

## 🐚 7. Four Marine Detection Classes

The DUO dataset defines four benthic marine organism classes:

| Class ID | Class Name | Description | Test Instances (1,111 images) |
|---:|---|---|---:|
| `0` | `holothurian` | Sea cucumbers | 1,079 |
| `1` | `echinus` | Sea urchins | 7,201 |
| `2` | `scallop` | Scallops | 217 |
| `3` | `starfish` | Starfish / sea stars | 2,020 |
| **Total** | **4 Classes** | **All DUO test objects** | **10,517** |

---

## 📊 8. Datasets & Statistics

| Dataset | Role | Train | Validation | Held-Out Test | Total |
|---|---|---:|---:|---:|---:|
| **UIEB** | Enhancement baseline & ablation | 760 | 40 | 90 | 890 |
| **LSUI** | Fine-tuning & cross-dataset eval | 3,423 | 427 | 429 | 4,279 |
| **DUO (Original)** | Marine object detection | 5,336 | 1,335 | 1,111 | 7,782 |
| **DUO_YOLO_Mixed** | Mixed original + enhanced detection | 10,672 | 2,670 | 1,111 (orig) + 1,111 (enh) | — |

See [docs/DATASETS.md](docs/DATASETS.md) for dataset structure, integrity verification details, and reproduction instructions.

---

## ⚙️ 9. Data Preprocessing

1. **Enhancement Training (`src/dataset.py`)**:
   - **Train**: Resize to `288 × 288` → random crop to `256 × 256` → random horizontal flip (`p = 0.5`) → normalize to `[0, 1]`.
   - **Validation / Test**: Resize to `256 × 256` → normalize to `[0, 1]`.
2. **Enhancement Inference (`app/dashboard.py`)**:
   - Preserve arbitrary input dimensions by applying right/bottom **replication padding** to multiples of `16`, running `APGNet`, and cropping back to `(width, height)`.
3. **DUO Detection Preparation**:
   - Convert COCO JSON (`instances_train.json`, `instances_test.json`) into normalized YOLO `.txt` bounding-box labels.
   - Verify exact 1-to-1 image/label correspondence (`0` missing, `0` extra labels).
   - Generate `DUO_Enhanced` using the mixed `APGNet` checkpoint (`~1h 30m` for 6,671 train images; `~15m` for 1,111 test images on Tesla T4).

---

## 🏋️ 10. Training Methodology & Configuration

### Enhancement Training (`APGNet`, `ch=16`)
- **Stage 1 — UIEB Baseline**: `30` epochs, `AdamW` (`lr=0.0002`), `batch_size=4`, `256×256` crops, Tesla T4 GPU. Best checkpoint at **Epoch 29** (Val PSNR `23.40 dB`).
- **Stage 2 — LSUI Fine-Tuning**: `5` epochs initialized from Stage 1 best checkpoint. Best checkpoint at **Epoch 5** (Val PSNR `24.73 dB`).
- **Stage 3 — Mixed UIEB + LSUI**: `5` epochs with balanced UIEB + LSUI sampling. Best checkpoint saved at **Epoch 4** (`checkpoints/mixed/best.pt`).

### Object Detection Training (`YOLO11n`)
Two separate 30-epoch training runs were conducted on Tesla T4 GPU (`14,913 MiB`):

| Parameter | Experiment A (Original-Only) | Experiment B (Mixed-Domain) |
|---|---|---|
| Dataset | Original DUO (`5,336` train / `1,335` val) | `DUO_YOLO_Mixed` (`10,672` train / `2,670` val) |
| Epochs | 30 | 30 (resumed via `last.pt`) |
| Image Size / Batch | `640` / `16` | `640` / `16` |
| Optimizer / LR | Ultralytics default | `AdamW` / `lr0=0.00125`, `weight_decay=0.0005` |
| Seed / Workers | — | `42` / `2` |

---

## 📈 11. Experimental Results & Analysis

> **Important:** Results from different experimental stages are reported separately below. See [docs/RESULTS.md](docs/RESULTS.md) for complete tables including branch ablations and per-class breakdowns.

### A. Enhancement Performance (`APGNet`)

| Training Stage | UIEB Test PSNR | UIEB Test SSIM | LSUI Test PSNR | LSUI Test SSIM | Key Observation |
|---|---:|---:|---:|---:|---|
| Unenhanced Original | 16.94 dB | 0.7651 | 17.83 dB | 0.7766 | Strong blue/green cast |
| **Stage 1: UIEB Baseline** | **23.12 dB** | **0.9127** | 21.63 dB | 0.8587 | +6.19 dB PSNR on UIEB |
| **Stage 2: LSUI Fine-Tuned** | 20.66 dB | 0.8811 | **25.31 dB** | **0.9012** | Forgets UIEB (-2.46 dB) |
| **Stage 3: Mixed (UIEB + LSUI)** | **23.05 dB** | **0.9102** | **24.03 dB** | **0.8853** | Best cross-dataset balance |

### B. Detection Experiment A — Original-Trained `YOLO11n` on Enhanced DUO
When `YOLO11n` trained *only* on original DUO images was evaluated on enhanced DUO test images (`1,111` images):
- **Original DUO Test**: Precision `0.8455`, Recall `0.7391`, **mAP@50 `0.8261`**, mAP@50–95 `0.6266`
- **50% Blended DUO Test**: mAP@50 dropped by **-4.75 points**
- **APGNet-Enhanced DUO Test**: Precision `0.7773`, **mAP@50 `0.6873` (-13.88 points)**, mAP@50–95 `0.4700`

### C. Detection Experiment B — Mixed-Trained `YOLO11n` (Final Model)
Training `YOLO11n` on `DUO_YOLO_Mixed` (`10,672` train / `2,670` val) achieved `0.845` Precision, `0.737` Recall, `0.828` mAP@50, and `0.632` mAP@50–95 on mixed validation. On the `1,111`-image held-out test set (`10,517` instances):

| Metric | Original DUO Test | APGNet-Enhanced DUO Test | Δ (Enhanced − Original) |
|---|---:|---:|---:|
| **Precision** | 0.8408 | **0.8567** | **+0.0159** |
| **Recall** | **0.7434** | 0.7107 | -0.0327 |
| **mAP@50** | **0.8321** | 0.8071 | -0.0250 |
| **mAP@50–95** | **0.6355** | 0.6033 | -0.0322 |

#### Per-Class Test Results (Mixed-Trained `YOLO11n`)
| Class | Orig P | Orig R | Orig mAP@50 | Orig mAP@50–95 | Enh P | Enh R | Enh mAP@50 | Enh mAP@50–95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `holothurian` | 0.840 | 0.760 | 0.853 | 0.620 | **0.858** | 0.728 | 0.829 | 0.589 |
| `echinus` | 0.904 | 0.835 | 0.914 | 0.725 | **0.909** | 0.809 | 0.905 | 0.697 |
| `scallop` | 0.730 | 0.536 | 0.645 | 0.476 | **0.759** | 0.508 | 0.602 | 0.442 |
| `starfish` | 0.890 | 0.843 | 0.917 | 0.721 | **0.901** | 0.798 | 0.893 | 0.686 |

---

## 🔍 12. Original vs. Enhanced Image Comparison

1. **Domain-Shift Mitigation**: Mixed-domain training reduced the mAP@50 drop on enhanced images from **-13.88 points** (original-only detector) to **-2.50 points** (mixed detector).
2. **Precision vs. Recall Trade-off**: On the mixed-trained detector, enhancement consistently increased **Precision** across all 4 classes (`0.8408 → 0.8567`), but reduced **Recall** (`0.7434 → 0.7107`) and **mAP@50** (`0.8321 → 0.8071`).
3. **Single-Image Example (`1.jpg`)**: Original produced `25` detections (`22` echinus, `3` starfish) in `258.54 ms` on CPU, while enhanced produced `27` detections (`23` echinus, `4` starfish) in `303.56 ms`. As noted in the report, more detections do not imply higher accuracy without ground-truth verification.
4. **Core Finding**: **Visual enhancement and object detection accuracy are not interchangeable.** Enhancement models optimized solely for human-perceptual metrics (PSNR/SSIM) can alter subtle edge/texture cues relied upon by object detectors.

![Original vs Enhanced Detection Performance](assets/detection_performance_chart.png)

---

## 📏 13. Evaluation Metrics

| Metric | Domain | Definition |
|---|---|---|
| **PSNR (dB)** | Enhancement | Peak Signal-to-Noise Ratio; measures pixel-level fidelity against reference images (higher is better). |
| **SSIM** | Enhancement | Structural Similarity Index (`[0, 1]`); measures luminance, contrast, and structural preservation. |
| **Precision** | Detection | Fraction of predicted bounding boxes that match ground-truth objects. |
| **Recall** | Detection | Fraction of ground-truth objects successfully detected. |
| **mAP@50** | Detection | Mean Average Precision across all classes at IoU threshold `0.50`. |
| **mAP@50–95** | Detection | Mean Average Precision averaged across IoU thresholds from `0.50` to `0.95` (step `0.05`). |

---

## 🖼️ 14. Visual Results & Qualitative Samples

### APGNet Internal Branch Visualization
![APGNet Internal Visualization](assets/apgnet_internal_visualization.png)

### UIEB & LSUI Enhancement Comparisons
![UIEB Enhancement Samples](assets/uieb_enhancement_samples.jpg)
![LSUI Model Comparison](assets/lsui_model_comparison.jpg)

### DUO Before/After Enhancement & Detection Comparison
![DUO Before and After Enhancement](assets/duo_before_after_enhancement.jpg)
![Original vs Enhanced YOLO11n Detection](assets/detection_comparison_sample.png)

---

## 🛠️ 15. Technologies & Libraries

- **Language & Environment**: Python (`3.13.16` in Colab training logs; `3.10+` supported), Google Colab (Tesla T4 GPU), Google Drive
- **Deep Learning**: PyTorch (`2.11.0+cu130` / `2.14.1+cu130` in Colab logs), TorchVision, Ultralytics YOLO (`8.4.204` / `8.4.205`)
- **Image Processing & Metrics**: OpenCV (`opencv-python-headless`), Pillow, NumPy, SciPy, scikit-image, `pytorch-msssim`
- **Data & Visualization**: Pandas, Matplotlib, PyYAML, `tqdm`
- **Web Interface**: Gradio (`6.31.04` in Colab logs)

---

## 📁 16. Repository Structure

```text
AquaVision/
├── app/
│   └── dashboard.py                         # Standalone two-stage Gradio dashboard (CPU mode)
├── assets/
│   ├── apgnet_internal_visualization.png    # APGNet branches, transmission, gate & uncertainty
│   ├── detection_comparison_sample.png      # Original vs. APGNet-enhanced YOLO11n sample
│   ├── detection_performance_chart.png      # Overall Precision/Recall/mAP comparison chart
│   ├── duo_before_after_enhancement.jpg     # Qualitative DUO enhancement samples
│   ├── duo_ground_truth_samples.jpg         # DUO ground-truth bounding-box examples
│   ├── lsui_model_comparison.jpg            # UIEB-trained vs. Mixed-trained on LSUI
│   └── uieb_enhancement_samples.jpg         # Original vs. AquaVision vs. UIEB reference
├── docs/
│   ├── ARCHITECTURE.md                      # Detailed APGNet & YOLO11n architecture & losses
│   ├── AquaVision_Internship_Report.docx    # Full internship project report
│   ├── AquaVision_Project_Presentation.pptx # Project presentation slides
│   ├── DATASETS.md                          # UIEB, LSUI, DUO & Mixed dataset preparation
│   └── RESULTS.md                           # Complete experimental tables & ablations
├── models/
│   ├── __init__.py
│   ├── apgnet.py                            # SmallUNet & APGNet implementation
│   └── losses.py                            # 6-term enhancement loss function
├── notebooks/
│   └── aquavision_pipeline.ipynb            # Complete end-to-end Colab notebook (126 cells)
├── src/
│   └── dataset.py                           # UnderwaterDataset loader for paired PNGs
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 🚀 17. Installation & Requirements

```bash
# 1. Clone the repository
git clone https://github.com/abhirupojha/AquaVision.git
cd AquaVision

# 2. Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 💻 18. Running the Notebook & Dashboard

### Option A: Execute the Complete Notebook
Open [notebooks/aquavision_pipeline.ipynb](notebooks/aquavision_pipeline.ipynb) in Google Colab (recommended with a T4 GPU) or Jupyter:
1. Mount Google Drive and point the dataset archive paths (`UIEB`, `LSUI`, `DUO`) to your storage.
2. Run Cells `0–37` for `APGNet` training, ablation, and UIEB/LSUI evaluation.
3. Run Cells `38–100` for `DUO` preparation, `DUO_Enhanced` generation, and `YOLO11n` training/evaluation.
4. Run Cell `125` to launch the interactive two-stage Gradio dashboard.

### Option B: Run the Standalone Gradio Dashboard
Trained checkpoints (`.pt` files) are excluded from Git due to size. Place your checkpoints at:
- `checkpoints/mixed/best.pt` (APGNet mixed checkpoint)
- `weights/duo_mixed_original_enhanced_yolo11n_best.pt` (Custom YOLO11n mixed checkpoint)

Or set custom paths via environment variables and launch:

```bash
# Optional custom checkpoint paths
export APGNET_CHECKPOINT=/path/to/apgnet_best.pt
export YOLO_CHECKPOINT=/path/to/yolo11n_best.pt

python app/dashboard.py
```

The dashboard accepts **image uploads** or **webcam snapshots**, runs `APGNet` → `YOLO11n` on CPU (`torch.set_num_threads(2)`, `imgsz=640`, `conf=0.25`), and outputs the enhanced image, annotated detections, bounding-box coordinates table, species counts, and stage-wise latency.

---

## ⚠️ 19. Challenges Faced

- **Runtime Disconnections in Colab**: Interrupted 30-epoch YOLO11n training and wiped temporary `/content/` directories; resolved by persisting checkpoints (`last.pt`, `best.pt`) to Google Drive and re-extracting/rebuilding `data.yaml`.
- **Cross-Dataset Forgetting**: Fine-tuning `APGNet` on LSUI alone improved LSUI PSNR (`21.63 → 25.31 dB`) but degraded UIEB PSNR (`23.12 → 20.66 dB`); resolved via balanced mixed UIEB+LSUI training (`23.05 dB` UIEB / `24.03 dB` LSUI).
- **Enhancement Domain Shift**: Feeding APGNet-enhanced images to an original-only YOLO11n detector caused a `-13.88` mAP@50 drop; mitigated to `-2.50` via mixed original+enhanced training.
- **Small & Crowded Targets**: DUO frames contain up to 10+ small benthic objects under heavy green casts, making `scallop` (only `217` test instances) particularly challenging.

---

## 🔒 20. Limitations

- **Recall/mAP Trade-off on Enhanced Images**: Even with mixed training, APGNet enhancement slightly lowers Recall (`-0.0327`) and mAP@50 (`-0.0250`) compared to original DUO test images.
- **Still-Image / Snapshot Scope**: The Gradio dashboard processes one uploaded image or webcam snapshot at a time (no continuous video stream analytics).
- **Fixed Dashboard Inference Settings**: Uses CPU execution (`conf=0.25`, `imgsz=640`) without interactive threshold tuning in the final two-stage dashboard.
- **Class Imbalance**: `scallop` has substantially fewer test instances (`217`) than `echinus` (`7,201`) and lower mAP@50 (`0.645` orig / `0.602` enh).
- **Single-Run Evaluation**: Metrics reflect single training runs rather than multi-seed statistical averages.

---

## 🔭 21. Future Improvements

- Explore **detector-aware enhancement losses** (e.g., perceptual/edge or joint end-to-end training with YOLO feature supervision) so enhancement preserves object boundaries.
- Address `scallop` class imbalance via targeted augmentation or class-balanced sampling.
- Add interactive confidence/IoU sliders, side-by-side Original vs. Enhanced vs. Detected views, and downloadable CSV/JSON/annotated outputs to `app/dashboard.py`.
- Extend to **continuous video-stream inference** with GPU/CPU latency benchmarking.

---

## 👥 22. Contributors

| Name | Role |
|---|---|
| **Abhirup Kumar** ([abhirupojha](https://github.com/abhirupojha)) | Project Member |
| **Piyush Kumar** | Project Member |
| **Sajal Singh** | Project Member |
| **Dr. Vipal Sharma** | Project Guide |

---

## 📚 23. References & Acknowledgements

- **UIEB Dataset**: Li et al., *An Underwater Image Enhancement Benchmark Dataset and Beyond*, IEEE TIP, 2019.
- **LSUI Dataset**: Peng et al., *U-Shape Transformer for Underwater Image Enhancement*, IEEE TIP, 2023.
- **DUO Dataset**: Liu et al., *A Dataset and Benchmark for Underwater Object Detection*, 2021.
- **Frameworks**: [PyTorch](https://pytorch.org/), [Ultralytics YOLO](https://docs.ultralytics.com/), [Gradio](https://www.gradio.app/docs), [pytorch-msssim](https://github.com/VainF/pytorch-msssim).
