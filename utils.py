# utils.py — Utility functions: seeding, checkpointing, metrics, plotting

import os
import random
import numpy as np
import torch
import matplotlib.pyplot as plt


# ── Reproducibility ────────────────────────────────────────────────────────────

def set_seed(seed: int = 42):
    """Sets random seeds for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False
    print(f"Random seed set to {seed}")


# ── Checkpointing ──────────────────────────────────────────────────────────────

def save_checkpoint(model, optimizer, epoch, best_val_acc, path: str):
    """
    Saves model weights + optimizer state so training can be resumed.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "epoch":        epoch,
        "model_state":  model.state_dict(),
        "optim_state":  optimizer.state_dict() if optimizer else None,
        "best_val_acc": best_val_acc,
    }, path)


def load_checkpoint(model, optimizer, path: str):
    """
    Loads model (and optionally optimizer) weights from a checkpoint file.
    Returns (epoch, best_val_acc).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])

    if optimizer and ckpt.get("optim_state"):
        optimizer.load_state_dict(ckpt["optim_state"])

    epoch        = ckpt.get("epoch", 0)
    best_val_acc = ckpt.get("best_val_acc", 0.0)
    print(f"Checkpoint loaded: epoch={epoch}, best_val_acc={best_val_acc:.2f}%")
    return epoch, best_val_acc


# ── Running average ────────────────────────────────────────────────────────────

class AverageMeter:
    """Tracks running average of a metric (e.g., loss) over batches."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val   = 0
        self.avg   = 0
        self.sum   = 0
        self.count = 0

    def update(self, val, n=1):
        self.val    = val
        self.sum   += val * n
        self.count += n
        self.avg    = self.sum / self.count


# ── Training curve plots ───────────────────────────────────────────────────────

def plot_curves(history: dict):
    """
    Plots and saves training/validation loss and accuracy curves.
    history keys: train_loss, train_acc, val_loss, val_acc
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curve
    ax1.plot(epochs, history["train_loss"], label="Train Loss", marker="o")
    ax1.plot(epochs, history["val_loss"],   label="Val Loss",   marker="s")
    ax1.set_title("Loss vs Epoch", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy curve
    ax2.plot(epochs, history["train_acc"], label="Train Acc", marker="o")
    ax2.plot(epochs, history["val_acc"],   label="Val Acc",   marker="s")
    ax2.set_title("Accuracy vs Epoch", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.suptitle("ResNet-50 Training Curves — Pneumonia Detection",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    plt.show()
    print("Training curves saved → training_curves.png")


# ── Inference helper ───────────────────────────────────────────────────────────

def predict_single_image(model, image_tensor, class_names, device):
    """
    Runs inference on a single preprocessed image tensor.
    Returns predicted class name and confidence score.

    image_tensor: shape [1, 3, 224, 224]
    """
    model.eval()
    with torch.no_grad():
        image_tensor = image_tensor.unsqueeze(0).to(device)   # add batch dim
        outputs = model(image_tensor)
        probs   = torch.softmax(outputs, dim=1)[0]
        pred_idx = probs.argmax().item()

    pred_class  = class_names[pred_idx]
    confidence  = probs[pred_idx].item() * 100
    return pred_class, confidence
