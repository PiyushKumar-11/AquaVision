# 🌊 AquaVision

**Underwater Image Enhancement & Marine Object Detection**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![YOLO11n](https://img.shields.io/badge/YOLO11n-Object%20Detection-008080)](https://docs.ultralytics.com/)
[![Gradio](https://img.shields.io/badge/Gradio-Dashboard-FF7C00?logo=gradio)](https://www.gradio.app/)

AquaVision combines a custom physics-guided enhancement network with a mixed-domain YOLO11n detector to improve underwater visibility and identify four marine organism categories. Developed as a collaborative B.Tech CSE mini-project at Shri Mata Vaishno Devi University.

> Research question: Does improving underwater image quality necessarily improve object detection?

## Visual results

![Underwater enhancement samples](assets/uieb_enhancement_samples.jpg)

![Marine detection comparison](assets/detection_comparison_sample.png)

## Architecture

```mermaid
flowchart LR
 A[Underwater image] --> B[RGB normalisation and padding]
 B --> C[APGNet enhancement]
 C --> D[Restore original dimensions]
 D --> E[Mixed-domain YOLO11n]
 E --> F[Detections and species counts]
```

- **Enhancement:** Custom APGNet-inspired CNN (144,990 parameters), combining physics-guided restoration, residual detail enhancement, adaptive fusion and uncertainty-guided refinement. Not an exact reproduction of the published APGNet architecture.
- **Detection:** YOLO11n trained on original and enhanced DUO images; four classes: holothurian, echinus, scallop and starfish.
- **Deployment:** CPU-compatible Gradio interface for image uploads and webcam snapshots, annotated predictions, confidence scores, coordinates, species counts and processing latency.

![Enhancement network internal outputs](assets/apgnet_internal_visualization.png)

## Experimental results

### Enhancement on held-out test sets

| Model | UIEB PSNR | UIEB SSIM | LSUI PSNR | LSUI SSIM |
|---|---:|---:|---:|---:|
| UIEB-only | 23.12 dB | 0.9127 | 21.63 dB | 0.8587 |
| LSUI fine-tuned | 20.66 dB | 0.8811 | 25.31 dB | 0.9012 |
| Balanced mixed training | 23.05 dB | 0.9102 | 24.03 dB | 0.8853 |

### Final mixed-domain detector

| Test domain | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|---:|
| Original DUO | 84.08% | 74.34% | 83.21% | 63.55% |
| Enhanced DUO | 85.67% | 71.07% | 80.71% | 60.33% |

![Detection performance comparison](assets/detection_performance_chart.png)

**Key finding:** Visual enhancement does not automatically improve detection. Mixed-domain training reduces the original-versus-enhanced mAP@50 gap to 2.50 percentage points. Results reflect single training runs, not multi-seed averages.

See [experimental results](docs/RESULTS.md) for baseline experiments, blending and branch-output comparisons. Baseline figures should be reconciled with the executed notebook before further reporting.

## Datasets

| Dataset | Purpose | Train | Validation | Test |
|---|---|---:|---:|---:|
| UIEB | Paired enhancement | 760 | 40 | 90 |
| LSUI | Paired enhancement | 3,423 | 427 | 429 |
| DUO | Detection | 5,336 | 1,335 | 1,111 |
| Mixed DUO | Original + enhanced detection | 10,672 | 2,670 | Evaluated separately by domain |

See [dataset preparation](docs/DATASETS.md). Datasets are not bundled.

## Getting started

Python 3.10+ is recommended. From the repository root:

```bash
python -m venv .venv
```

Activate the environment: `source .venv/bin/activate` on Linux/macOS, or `.venv\Scripts\activate` on Windows Command Prompt.

```bash
pip install -r requirements.txt
```

### Run the dashboard

The trained checkpoints are **not bundled**. Obtain authorised copies or reproduce training using the notebook, then place them at:

```text
checkpoints/mixed/best.pt
weights/duo_mixed_original_enhanced_yolo11n_best.pt
```

```bash
python app/dashboard.py
```

Open the local URL printed by Gradio. Custom checkpoint paths can be configured using `APGNET_CHECKPOINT` and `YOLO_CHECKPOINT` environment variables.

### Reproduce training

Open [the training notebook](notebooks/aquavision_pipeline.ipynb) in Google Colab or Jupyter, configure dataset paths and follow the enhancement and detection training stages. A GPU is recommended for training.

## Repository structure

```text
app/          Gradio inference dashboard
models/       APGNet architecture and training losses
src/          Paired-image dataset loader
notebooks/    End-to-end training and evaluation
assets/       Experimental visualisations
docs/         Architecture, datasets and results
```

## Limitations and future work

- Enhancement can reduce detection recall and mAP even after mixed-domain training.
- DUO class imbalance makes scallop detection particularly challenging.
- Current dashboard supports still images and webcam snapshots, not continuous video.
- Future work: detector-aware enhancement, class-balanced training and multi-seed evaluation.

## Personal contributions — Piyush Kumar

As a co-developer, my contributions focused on:

- Research and literature review on underwater image enhancement.
- Implementation of the custom APGNet-inspired physics-guided CNN.
- Training and fine-tuning underwater image enhancement models.
- Dataset preparation and preprocessing.
- Development of the Gradio dashboard integrating enhancement and detection.
- Technical documentation and academic project presentation.

The detection training strategy and reported experimental results are collective project achievements.

## Contributors and attribution

Collaborative academic project by:

- [Abhirup Kumar](https://github.com/abhirupojha)
- [Piyush Kumar](https://github.com/PiyushKumar-11)
- Sajal Singh

Project guide: Dr. Vipal Sharma.

Original project: [abhirupojha/AquaVision](https://github.com/abhirupojha/AquaVision).

## References

- Li et al., *An Underwater Image Enhancement Benchmark Dataset and Beyond* (UIEB).
- Peng et al., *U-Shape Transformer for Underwater Image Enhancement* (LSUI).
- Liu et al., *A Dataset and Benchmark for Underwater Object Detection* (DUO).
- [PyTorch](https://pytorch.org/), [Ultralytics](https://docs.ultralytics.com/), [Gradio](https://www.gradio.app/).

## Licensing

Review the original project permissions, dataset terms and third-party software licences before redistribution. No new licence is asserted by this README.
