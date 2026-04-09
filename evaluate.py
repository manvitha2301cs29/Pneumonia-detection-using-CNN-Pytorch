# evaluate.py — Evaluation: Accuracy, Recall, Precision, F1, Confusion Matrix

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    recall_score, precision_score, f1_score, accuracy_score,
)

import config
from data  import get_transforms, get_datasets, get_dataloaders
from model import build_model
from utils import load_checkpoint


@torch.no_grad()
def get_predictions(model, loader, device):
    """
    Runs inference on the entire loader and returns:
      all_preds  : list of predicted class indices
      all_labels : list of true class indices
      all_probs  : list of softmax probabilities [N, 2]
    """
    model.eval()
    all_preds  = []
    all_labels = []
    all_probs  = []

    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)                          # logits [B, 2]
        probs   = torch.softmax(outputs, dim=1)         # probabilities
        preds   = outputs.argmax(dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())

    return (np.array(all_preds),
            np.array(all_labels),
            np.array(all_probs))


def print_metrics(y_true, y_pred, class_names):
    """Prints accuracy, per-class precision, recall, F1."""
    acc  = accuracy_score(y_true, y_pred) * 100
    rec  = recall_score(y_true, y_pred, pos_label=1) * 100    # pneumonia recall
    prec = precision_score(y_true, y_pred, pos_label=1) * 100
    f1   = f1_score(y_true, y_pred, pos_label=1) * 100

    print("\n" + "="*55)
    print("  EVALUATION RESULTS")
    print("="*55)
    print(f"  Overall Accuracy        : {acc:.2f}%")
    print(f"  Pneumonia Recall        : {rec:.2f}%  ← key metric")
    print(f"  Pneumonia Precision     : {prec:.2f}%")
    print(f"  Pneumonia F1-Score      : {f1:.2f}%")
    print("="*55)
    print("\nDetailed Classification Report:")
    print(classification_report(y_true, y_pred,
                                target_names=class_names, digits=4))


def plot_confusion_matrix(y_true, y_pred, class_names):
    """Saves a heatmap of the confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                linewidths=0.5, linecolor="gray")
    plt.title("Confusion Matrix — Test Set", fontsize=14, fontweight="bold")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.show()
    print("Confusion matrix saved → confusion_matrix.png")

    # Print raw matrix for interview reference
    print(f"\n  TN (Normal  → Normal)   : {cm[0][0]}")
    print(f"  FP (Normal  → Pneumonia): {cm[0][1]}")
    print(f"  FN (Pneum.  → Normal)   : {cm[1][0]}  ← false negatives (dangerous!)")
    print(f"  TP (Pneum.  → Pneumonia): {cm[1][1]}")


def plot_sample_predictions(model, loader, device, class_names, n=8):
    """Visualises n sample predictions from the test set."""
    model.eval()
    images_shown = 0
    fig, axes = plt.subplots(2, n // 2, figsize=(16, 6))
    axes = axes.flatten()

    with torch.no_grad():
        for images, labels in loader:
            images_gpu = images.to(device)
            outputs = model(images_gpu)
            preds   = outputs.argmax(dim=1).cpu()

            for i in range(images.size(0)):
                if images_shown >= n:
                    break
                img = images[i].permute(1, 2, 0).numpy()
                # Denormalize for display
                mean = np.array([0.485, 0.456, 0.406])
                std  = np.array([0.229, 0.224, 0.225])
                img  = std * img + mean
                img  = np.clip(img, 0, 1)

                ax = axes[images_shown]
                ax.imshow(img[:, :, 0], cmap="gray")   # show 1 channel
                true_lbl = class_names[labels[i]]
                pred_lbl = class_names[preds[i]]
                color    = "green" if true_lbl == pred_lbl else "red"
                ax.set_title(f"T: {true_lbl}\nP: {pred_lbl}",
                             color=color, fontsize=9)
                ax.axis("off")
                images_shown += 1

            if images_shown >= n:
                break

    plt.suptitle("Sample Predictions (Green=Correct, Red=Wrong)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("sample_predictions.png", dpi=150)
    plt.show()
    print("Sample predictions saved → sample_predictions.png")


def evaluate():
    """Full evaluation pipeline on the test set."""
    # ── Data ──────────────────────────────────────────────────────────────────
    transforms  = get_transforms()
    datasets    = get_datasets(transforms)
    dataloaders = get_dataloaders(datasets)
    class_names = config.CLASSES

    # ── Load best model ────────────────────────────────────────────────────────
    model = build_model(freeze_backbone=False).to(config.DEVICE)
    load_checkpoint(model, optimizer=None, path=config.BEST_MODEL_PATH)
    print(f"Loaded model from: {config.BEST_MODEL_PATH}")

    # ── Get predictions ────────────────────────────────────────────────────────
    preds, labels, probs = get_predictions(
        model, dataloaders["test"], config.DEVICE)

    # ── Print metrics ──────────────────────────────────────────────────────────
    print_metrics(labels, preds, class_names)

    # ── Confusion matrix ───────────────────────────────────────────────────────
    plot_confusion_matrix(labels, preds, class_names)

    # ── Sample predictions ─────────────────────────────────────────────────────
    plot_sample_predictions(model, dataloaders["test"],
                            config.DEVICE, class_names, n=8)


if __name__ == "__main__":
    evaluate()
