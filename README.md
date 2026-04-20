# Underwater Microplastic Detection System

An AI-powered system that detects and classifies underwater microplastics
using deep learning (EfficientNet-B0).

## Features
- 5-class polymer classification (Alkyd, Bead, Cellophane, Degraded, Fiber)
- 5 contamination state levels (0 = Clean → 4 = Critical)
- Real-time web dashboard with animated UI
- 100% validation accuracy on test set
- Runs entirely on CPU — no GPU needed

## Project Structure
## Setup

### 1. Install dependencies
```bash
pip install torch torchvision flask opencv-python albumentations matplotlib scikit-learn seaborn pillow
```

### 2. Prepare dataset
Download the Kaggle microplastic dataset and run:
```bash
python setup_dataset.py
```

### 3. Train the model
```bash
python train.py
```

### 4. Run the dashboard
```bash
python dashboard.py
```
Then open `http://127.0.0.1:5000` in your browser.

## Model Details
| Property | Value |
|---|---|
| Architecture | EfficientNet-B0 |
| Input size | 224 × 224 px |
| Classes | 5 (alkyd, bead, cellophane, degraded, fiber) |
| Training images | 453 |
| Validation images | 204 |
| Best val accuracy | 100% |
| Device | CPU |

## Classes
| Class | Contamination State | Hazard |
|---|---|---|
| Alkyd | State 1 — Trace debris | Low |
| Bead | State 2 — Moderate | Medium |
| Cellophane | State 2 — Moderate | Medium |
| Degraded | State 3 — Heavy | High |
| Fiber | State 4 — Critical | Danger |

## Tech Stack
- Python 3.10
- PyTorch + TorchVision
- EfficientNet-B0 (pretrained ImageNet)
- Flask (web dashboard)
- OpenCV, Albumentations
- Scikit-learn