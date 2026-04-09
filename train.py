# train.py — Training loop with checkpointing and fine-tuning support

import os
import time
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import StepLR

import config
from data  import get_transforms, get_datasets, get_dataloaders, print_dataset_info
from model import build_model, unfreeze_backbone, get_loss_function, count_parameters
from utils import set_seed, save_checkpoint, load_checkpoint, AverageMeter, plot_curves


def train_one_epoch(model, loader, optimizer, criterion, device):
    """
    Runs one full pass over the training set.
    Returns average loss and accuracy for this epoch.
    """
    model.train()
    loss_meter = AverageMeter()
    correct    = 0
    total      = 0

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)                     # forward pass
        loss    = criterion(outputs, labels)        # compute loss
        loss.backward()                             # backpropagation
        optimizer.step()                            # update weights

        # Track metrics
        loss_meter.update(loss.item(), images.size(0))
        preds    = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

        if (batch_idx + 1) % 20 == 0:
            print(f"  Batch [{batch_idx+1}/{len(loader)}]  "
                  f"Loss: {loss_meter.avg:.4f}  "
                  f"Acc: {100.*correct/total:.2f}%")

    return loss_meter.avg, 100. * correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    """
    Evaluates the model on val or test split.
    Returns average loss and accuracy.
    """
    model.eval()
    loss_meter = AverageMeter()
    correct    = 0
    total      = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss    = criterion(outputs, labels)

        loss_meter.update(loss.item(), images.size(0))
        preds    = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

    return loss_meter.avg, 100. * correct / total


def train(resume: bool = False):
    """
    Full training pipeline:
      Phase 1 (epochs 1 → FINE_TUNE_EPOCH)   : backbone frozen, only FC trained
      Phase 2 (epochs FINE_TUNE_EPOCH → END) : backbone unfrozen, full fine-tune
    """
    set_seed(config.SEED)
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    # ── Data ──────────────────────────────────────────────────────────────────
    transforms   = get_transforms()
    datasets     = get_datasets(transforms)
    dataloaders  = get_dataloaders(datasets)
    print_dataset_info(datasets)

    # ── Model ─────────────────────────────────────────────────────────────────
    model     = build_model(freeze_backbone=True).to(config.DEVICE)
    criterion = get_loss_function()

    print("\n── Model Summary (Phase 1: backbone frozen) ──")
    count_parameters(model)

    # Phase 1 optimizer — only FC head parameters
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = StepLR(optimizer, step_size=5, gamma=0.5)

    start_epoch = 0
    best_val_acc = 0.0
    history = {"train_loss": [], "train_acc": [],
               "val_loss":   [], "val_acc":   []}

    # Resume from checkpoint if requested
    if resume and os.path.exists(config.BEST_MODEL_PATH):
        start_epoch, best_val_acc = load_checkpoint(
            model, optimizer, config.BEST_MODEL_PATH)
        print(f"Resumed from epoch {start_epoch}, best val acc: {best_val_acc:.2f}%")

    # ── Training loop ─────────────────────────────────────────────────────────
    print(f"\nTraining on : {config.DEVICE}")
    print(f"Epochs      : {config.NUM_EPOCHS}")
    print(f"Batch size  : {config.BATCH_SIZE}\n")

    for epoch in range(start_epoch, config.NUM_EPOCHS):
        t0 = time.time()

        # ── Switch to Phase 2 fine-tuning ─────────────────────────────────────
        if epoch == config.FINE_TUNE_EPOCH:
            print("\n── Switching to Phase 2: Unfreezing backbone for fine-tuning ──")
            optimizer = unfreeze_backbone(model)
            scheduler = StepLR(optimizer, step_size=5, gamma=0.5)
            count_parameters(model)

        # ── Train & validate ──────────────────────────────────────────────────
        print(f"\nEpoch [{epoch+1}/{config.NUM_EPOCHS}]")
        train_loss, train_acc = train_one_epoch(
            model, dataloaders["train"], optimizer, criterion, config.DEVICE)
        val_loss, val_acc = validate(
            model, dataloaders["val"], criterion, config.DEVICE)
        scheduler.step()

        elapsed = time.time() - t0
        print(f"  → Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.2f}%")
        print(f"  → Val   Loss: {val_loss:.4f}  Val   Acc: {val_acc:.2f}%")
        print(f"  → Time: {elapsed:.1f}s")

        # ── Save history ──────────────────────────────────────────────────────
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # ── Checkpoint best model ─────────────────────────────────────────────
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(model, optimizer, epoch + 1,
                            best_val_acc, config.BEST_MODEL_PATH)
            print(f"  ✓ Best model saved  (val acc: {best_val_acc:.2f}%)")

    print(f"\n Training complete. Best Val Acc: {best_val_acc:.2f}%")
    plot_curves(history)


if __name__ == "__main__":
    train(resume=False)
