# Facial Expression Recognition (FER2013)

PyTorch training and evaluation pipeline for the **FER2013** (`msambare/fer2013`) dataset.

## Setup

```powershell
uv sync
```

## 1. Download Dataset

```powershell
uv run python download_data.py
```

This downloads `msambare/fer2013` into `data/fer2013/` (`train/` and `test/`).

## 2. Train

```powershell
uv run python -m src.train --arch vgg13 --epochs 15 --batch-size 64
```

You can also switch to `resnet18` or `efficientnet_b0`:

```powershell
uv run python -m src.train --arch resnet18 --epochs 15 --batch-size 64
```

## 3. Evaluate on Test Set

Generates precision/recall/F1-score per emotion and saves a confusion matrix to `outputs/`:

```powershell
uv run python -m src.evaluate --checkpoint outputs/best_vgg13.pt
```

## 4. Launch Interactive Demo App

Compare **VGG-13**, **ResNet-18**, **EfficientNet-B0**, and their **3-Model Ensemble** via image upload or webcam:

```powershell
uv run --no-sync python app.py
```
