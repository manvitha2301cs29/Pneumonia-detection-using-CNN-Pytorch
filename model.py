# model.py — ResNet-50 Transfer Learning for Pneumonia Detection

import torch
import torch.nn as nn
from torchvision import models

import config


def build_model(freeze_backbone: bool = config.FREEZE_BACKBONE) -> nn.Module:
    """
    Loads a pretrained ResNet-50 and replaces its final fully-connected
    layer with a binary classifier (NORMAL vs PNEUMONIA).

    Strategy
    --------
    Phase 1 (freeze_backbone=True):
        All ResNet layers are frozen → only the new FC head is trained.
        Fast convergence, low risk of destroying pretrained features.

    Phase 2 (after FINE_TUNE_EPOCH epochs, freeze_backbone=False):
        Backbone is unfrozen with a smaller learning rate so the whole
        network adapts to chest X-ray features.
    """
    # Load ImageNet-pretrained ResNet-50
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

    # ── Phase 1: Freeze all backbone parameters ────────────────────────────────
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # ── Replace the final FC layer ─────────────────────────────────────────────
    # ResNet-50's original FC: Linear(2048 → 1000)  [ImageNet classes]
    # We swap it for:          Linear(2048 → 2)      [NORMAL, PNEUMONIA]
    in_features = model.fc.in_features          # 2048 for ResNet-50
    model.fc = nn.Sequential(
        nn.Dropout(p=0.5),                      # regularisation
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.3),
        nn.Linear(256, config.NUM_CLASSES),     # 2 output logits
    )

    return model


def unfreeze_backbone(model: nn.Module, fine_tune_lr: float = config.FINE_TUNE_LR):
    """
    Unfreezes all ResNet layers for fine-tuning.
    Call this after FINE_TUNE_EPOCH epochs of head-only training.
    Returns an optimizer that uses a lower LR for backbone layers.
    """
    for param in model.parameters():
        param.requires_grad = True

    # Separate param groups: backbone gets lower LR, head gets higher LR
    backbone_params = [p for name, p in model.named_parameters()
                       if "fc" not in name]
    head_params     = list(model.fc.parameters())

    optimizer = torch.optim.Adam([
        {"params": backbone_params, "lr": fine_tune_lr},
        {"params": head_params,     "lr": config.LEARNING_RATE},
    ], weight_decay=config.WEIGHT_DECAY)

    return optimizer


def get_loss_function():
    """
    Weighted CrossEntropyLoss to handle class imbalance.
    Higher weight on NORMAL class forces the model to not ignore it.
    """
    weights = config.CLASS_WEIGHTS.to(config.DEVICE)
    return nn.CrossEntropyLoss(weight=weights)


def count_parameters(model: nn.Module):
    """Prints total and trainable parameter counts."""
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters    : {total:,}")
    print(f"Trainable parameters: {trainable:,}")


# ── Quick test ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model = build_model(freeze_backbone=True)
    model = model.to(config.DEVICE)
    count_parameters(model)

    # Forward pass sanity check
    dummy = torch.randn(4, 3, 224, 224).to(config.DEVICE)
    out   = model(dummy)
    print(f"\nInput  shape : {dummy.shape}")   # [4, 3, 224, 224]
    print(f"Output shape : {out.shape}")       # [4, 2]
    print("Model built successfully ✓")
