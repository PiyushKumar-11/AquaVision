# Experimental Results & Evaluation

All metrics below are taken directly from the executed notebook (`notebooks/aquavision_pipeline.ipynb`), presentation (`docs/AquaVision_Project_Presentation.pptx`), and internship report (`docs/AquaVision_Internship_Report.docx`). Different experimental stages are kept strictly separate.

---

## 1. Underwater Image Enhancement Results (`APGNet`)

### Stage 1: UIEB Baseline (30 Epochs, Best Epoch 29)
- **Best Validation PSNR**: `23.40 dB` (`23.3968 dB`)
- **UIEB Held-Out Test Set (90 images)**:
  - Original: PSNR `16.94 dB` | SSIM `0.7651`
  - Enhanced: **PSNR `23.12 dB`** (+6.19 dB) | **SSIM `0.9127`** (+0.1476)

#### Branch Ablation on UIEB Test Set (Cell 20)
| Branch Output | PSNR (dB) | SSIM |
|---|---:|---:|
| Physics Branch (`phys`) | 16.73 | 0.7876 |
| Detail Branch (`detail`) | 22.69 | 0.9042 |
| Adaptive Fusion (`fuse`) | 22.68 | 0.9075 |
| **Final Refined (`out`)** | **23.12** | **0.9127** |

### Stage 2: LSUI Fine-Tuning (5 Epochs from UIEB Best)
- **LSUI Held-Out Test Set (429 images)**:
  - Original: PSNR `17.83 dB` | SSIM `0.7766`
  - UIEB-only model (before fine-tuning): PSNR `21.63 dB` | SSIM `0.8587`
  - **LSUI fine-tuned (Epoch 5)**: **PSNR `25.31 dB`** (+3.69 dB) | **SSIM `0.9012`** (+0.0425)
- **Cross-Dataset Check on UIEB Test Set**:
  - Dropped from `23.12 dB` → `20.66 dB` PSNR (-2.46 dB) and `0.9127` → `0.8811` SSIM (-0.0316), demonstrating catastrophic forgetting when fine-tuning on LSUI alone.

### Stage 3: Mixed UIEB + LSUI Training (5 Epochs, Balanced Sampling, Best Epoch 4)
| Model Stage | UIEB Test PSNR | UIEB Test SSIM | LSUI Test PSNR | LSUI Test SSIM |
|---|---:|---:|---:|---:|
| Stage 1: UIEB Only | **23.12 dB** | **0.9127** | 21.63 dB | 0.8587 |
| Stage 2: LSUI Fine-Tuned | 20.66 dB | 0.8811 | **25.31 dB** | **0.9012** |
| **Stage 3: Mixed (UIEB + LSUI)** | **23.05 dB** | **0.9102** | **24.03 dB** | **0.8853** |

*(Validation outputs at the loaded Epoch 4 checkpoint also reported UIEB `23.1079 dB` and LSUI `23.3033 dB`.)*

---

## 2. Marine Object Detection Results (`YOLO11n`)

Two distinct YOLO11n training experiments were conducted on the DUO dataset (`1,111` held-out test images, `10,517` instances):

### Experiment A: Original-Trained YOLO11n (Stage 1 Baseline)
Trained for 30 epochs on original DUO images only (`5,336` train / `1,335` val, `imgsz=640`, `batch=16`, Tesla T4 GPU).

| Test Condition | Precision | Recall | mAP@50 | mAP@50–95 | Δ mAP@50 vs Original |
|---|---:|---:|---:|---:|---:|
| **Original DUO Test** | **0.8455** | **0.7391** | **0.8261** | **0.6266** | — |
| 50% Blended DUO Test | — | — | 0.7786 | — | **-4.75 pts** |
| **APGNet-Enhanced DUO Test** | 0.7773 | — | 0.6873 | 0.4700 | **-13.88 pts** |

*Per-class mAP@50 / mAP@50–95 on Enhanced DUO with Original-Trained YOLO11n*:
- `holothurian`: `0.6269` / `0.4090`
- `echinus`: `0.8441` / `0.5733`
- `scallop`: `0.5139` / `0.3633`
- `starfish`: `0.7643` / `0.5343`

### Experiment B: Mixed-Domain YOLO11n (Final Model)
Trained for 30 epochs on `DUO_YOLO_Mixed` (`10,672` train / `2,670` val, `imgsz=640`, `batch=16`, `AdamW`, `lr0=0.00125`, `weight_decay=0.0005`, `seed=42`, Tesla T4 GPU).
- **Mixed Validation Set (`2,670` images, `25,504` instances)**: Precision `0.845`, Recall `0.737`, mAP@50 `0.828`, mAP@50–95 `0.632`.

#### Overall Test Comparison (`1,111` images, `10,517` instances)
| Metric | Original DUO Test | APGNet-Enhanced DUO Test | Difference (Enhanced − Original) |
|---|---:|---:|---:|
| **Precision** | 0.8408 | **0.8567** | **+0.0159** |
| **Recall** | **0.7434** | 0.7107 | -0.0327 |
| **mAP@50** | **0.8321** | 0.8071 | -0.0250 |
| **mAP@50–95** | **0.6355** | 0.6033 | -0.0322 |

#### Per-Class Test Breakdown (Mixed-Trained YOLO11n)
| Class | Images | Instances | Orig P | Orig R | Orig mAP@50 | Orig mAP@50–95 | Enh P | Enh R | Enh mAP@50 | Enh mAP@50–95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `holothurian` | 490 | 1,079 | 0.840 | 0.760 | 0.853 | 0.620 | **0.858** | 0.728 | 0.829 | 0.589 |
| `echinus` | 967 | 7,201 | 0.904 | 0.835 | 0.914 | 0.725 | **0.909** | 0.809 | 0.905 | 0.697 |
| `scallop` | 78 | 217 | 0.730 | 0.536 | 0.645 | 0.476 | **0.759** | 0.508 | 0.602 | 0.442 |
| `starfish` | 659 | 2,020 | 0.890 | 0.843 | 0.917 | 0.721 | **0.901** | 0.798 | 0.893 | 0.686 |

![Original vs Enhanced Detection Performance](../assets/detection_performance_chart.png)

---

## 3. Key Scientific Takeaway

1. **Mixed-domain training dramatically reduced the enhancement domain-shift penalty**: The mAP@50 gap on enhanced images shrank from **-13.88 points** (original-only detector) to **-2.50 points** (mixed-domain detector).
2. **Visual quality ≠ Detection accuracy**: Even with mixed training, APGNet enhancement increased Precision (`0.8408` → `0.8567`) across all four classes while reducing Recall (`0.7434` → `0.7107`) and mAP@50 (`0.8321` → `0.8071`). This motivates future work on **detector-aware enhancement losses** and **joint end-to-end optimization**.
