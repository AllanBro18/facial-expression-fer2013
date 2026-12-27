# Hyperparameter & Training Spec: FER2013 (ResNet18 & EfficientNet-B0)

**Target stack:** PyTorch `2.6.0+cu124`, torchvision `0.21.0+cu124`, CUDA GPU, `scikit-learn`, `pandas`, `matplotlib`, `seaborn`.
**Dataset:** FER2013 (7 classes: angry, disgust, fear, happy, sad, surprise, neutral). Keep the official `train` / `val` / `test` split strictly separated; never train on `test` or merge `val` into `train` for the primary benchmark.

---

## 1. Models & Initialization

Use `torchvision.models` with ImageNet-1K pretrained weights:

| Model | Constructor | Classifier Head Replacement |
|---|---|---|
| **ResNet18** | `resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)` | `model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(512, 7))` |
| **EfficientNet-B0** | `efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)` | `model.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(1280, 7))` |

---

## 2. Preprocessing & Data Augmentation

- **Input conversion:** Convert `48×48` grayscale to 3-channel RGB (`Grayscale(num_output_channels=3)`).
- **Resolution:** Resize to `224×224` (bilinear) for both models.
- **Normalization:** ImageNet stats — `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`.
- **Train augmentations:**
  - `RandomHorizontalFlip(p=0.5)`
  - `RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1))`
  - `RandomErasing(p=0.25, scale=(0.02, 0.15))` *(applied after `ToTensor()` and `Normalize()`)*
- **Val / Test transforms:** Resize to `224×224` → 3-channel → `ToTensor()` → `Normalize()`. No random augmentations.

---

## 3. Two-Stage Training Recipe

Train both models using a **warm-up → full fine-tuning** schedule to protect pretrained ImageNet filters.

### Stage 1: Head Warm-up (Backbone Frozen)
- **Trainable layers:** Classifier head only (`fc` / `classifier`). Freeze all backbone parameters.
- **Epochs:** `3`
- **Optimizer:** `AdamW(lr=1e-3, weight_decay=1e-4)`
- **Scheduler:** None

### Stage 2: Full Fine-Tuning (All Layers Unfrozen)
- **Trainable layers:** Unfreeze all parameters.
- **Max epochs:** `45`
- **Early stopping:** Patience `8` epochs monitoring **validation accuracy** (`restore_best_weights` via checkpoint).
- **Optimizer & Learning Rates (differential LR):**
  - **ResNet18:** `AdamW`, backbone `lr=1e-4`, head `lr=5e-4`, `weight_decay=1e-4`
  - **EfficientNet-B0:** `AdamW`, backbone `lr=5e-5`, head `lr=3e-4`, `weight_decay=1e-4`
- **LR Scheduler:** `ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=4, min_lr=1e-6)` stepped on validation accuracy.

### Shared Training Settings
- **Batch size:** `64` (fall back to `32` if GPU VRAM OOM)
- **DataLoader:** `num_workers=4`, `pin_memory=True`
- **Loss function:** `nn.CrossEntropyLoss(label_smoothing=0.05)`
  - *Optional ablation for class imbalance:* pass clipped inverse-frequency class weights capped at `max=4.0` (`torch.clamp(weights, max=4.0)`) and compare against unweighted.
- **Mixed precision (PyTorch 2.6 API):** `torch.amp.autocast('cuda')` + `torch.amp.GradScaler('cuda')`
- **Gradient clipping:** `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`
- **Reproducibility:** Fix seeds (`seed=42`) for `random`, `numpy`, `torch`, and `torch.cuda`.

---

## 4. Evaluation & Reporting

1. **Checkpointing:** Save the model weights with the highest **validation accuracy**.
2. **Test evaluation (report both):**
   - **Standard:** single pass on the official test set.
   - **With TTA:** average predicted probabilities across 5 views per image (original, horizontal flip, `+5°` rotation, `-5°` rotation, and 90% center crop resized to `224×224`).
3. **Metrics (`scikit-learn` + `pandas`):**
   - Test accuracy (standard & TTA)
   - Macro-F1 and weighted-F1
   - Per-class precision, recall, F1 (`classification_report`)
   - Trainable parameter count and average single-image inference time (ms) on GPU
4. **Visualizations (`matplotlib` + `seaborn`):**
   - Training & validation loss/accuracy curves (marking the Stage 1 → Stage 2 transition)
   - Normalized confusion matrix (`seaborn.heatmap`) for each model on the test set

---

## 5. Optional Follow-up Ablation (If Time Permits)

If ResNet18 plateaus below ~72%, run a second Stage-2 experiment replacing `AdamW` with **SGD + Nesterov** (`lr=1e-2`, `momentum=0.9`, `nesterov=True`, `weight_decay=1e-4`, `ReduceLROnPlateau` factor `0.5`, patience `5`), which outperformed Adam in both Khaireddin & Chen (2021) and LHC-Net (2022).
