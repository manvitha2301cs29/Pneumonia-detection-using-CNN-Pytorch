# config.py — Central configuration for all hyperparameters

import torch

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_DIR   = "data"               # root folder containing train/ val/ test/
TRAIN_DIR  = f"{DATA_DIR}/train"
VAL_DIR    = f"{DATA_DIR}/val"
TEST_DIR   = f"{DATA_DIR}/test"
CHECKPOINT_DIR = "checkpoints"
BEST_MODEL_PATH = f"{CHECKPOINT_DIR}/best_model.pth"

# ── Classes ────────────────────────────────────────────────────────────────────
CLASSES = ["NORMAL", "PNEUMONIA"]   # index 0 → NORMAL, index 1 → PNEUMONIA
NUM_CLASSES = 2

# ── Image settings ─────────────────────────────────────────────────────────────
IMAGE_SIZE = 224          # ResNet-50 expects 224×224
CHANNELS   = 3            # convert grayscale X-rays to 3-channel for ResNet

# ── Training hyperparameters ───────────────────────────────────────────────────
BATCH_SIZE    = 32
NUM_EPOCHS    = 20
LEARNING_RATE = 1e-3      # initial LR for the new FC head
FINE_TUNE_LR  = 1e-4      # lower LR when fine-tuning backbone layers
WEIGHT_DECAY  = 1e-4

# ── Transfer learning strategy ─────────────────────────────────────────────────
FREEZE_BACKBONE  = True   # freeze ResNet layers initially
FINE_TUNE_EPOCH  = 5      # unfreeze backbone after this many epochs

# ── Class weights (handle imbalance: more PNEUMONIA than NORMAL images) ────────
# Computed as: total_samples / (num_classes * class_count)
# Adjust these after inspecting your actual dataset split.
CLASS_WEIGHTS = torch.tensor([1.5, 1.0])   # higher weight → NORMAL penalised more

# ── Device ─────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42

# ── DataLoader ─────────────────────────────────────────────────────────────────
NUM_WORKERS = 4
PIN_MEMORY  = True if torch.cuda.is_available() else False
