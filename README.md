# Pneumonia Detection using CNN (ResNet-50 Transfer Learning)

Binary medical image classification on chest X-rays using PyTorch and ResNet-50.

---

## Project Structure

```
pneumonia_detection/
│
├── config.py        # All hyperparameters and paths (edit this first)
├── data.py          # Dataset loading, transforms, augmentation, DataLoaders
├── model.py         # ResNet-50 transfer learning + custom FC head
├── train.py         # Training loop, fine-tuning, checkpointing
├── evaluate.py      # Metrics: accuracy, recall, F1, confusion matrix
├── predict.py       # Single image inference
├── utils.py         # Seed, checkpoint, AverageMeter, plotting
├── requirements.txt
└── README.md
```

---

## Dataset Structure

Download from [Kaggle: Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia) and arrange as:

```
data/
  train/
    NORMAL/
    PNEUMONIA/
  val/
    NORMAL/
    PNEUMONIA/
  test/
    NORMAL/
    PNEUMONIA/
```

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Usage

### 1. Train the model
```bash
python train.py
```

### 2. Evaluate on test set
```bash
python evaluate.py
```

### 3. Predict on a single X-ray
```bash
python predict.py path/to/xray.jpg
```

---

## Transfer Learning Strategy

| Phase | Epochs | What's trained |
|-------|--------|----------------|
| Phase 1 | 1 → 5 | Only the new FC head (backbone frozen) |
| Phase 2 | 6 → 20 | Entire network fine-tuned (lower LR for backbone) |

---

## Key Design Decisions

- **Recall over Accuracy** — Missing a pneumonia case (false negative) is clinically dangerous, so recall is the primary metric.
- **Weighted Loss** — Handles class imbalance between NORMAL and PNEUMONIA images.
- **Modular structure** — Each file has one responsibility; easy to swap models or tune hyperparameters via `config.py`.
- **Checkpointing** — Best model saved automatically based on validation accuracy.

---

## Results (Reference)

| Metric | Value |
|--------|-------|
| Test Accuracy | ~83% |
| Pneumonia Recall | ~94% (300/316) |
| Pretrained Model | ResNet-50 (ImageNet) |
