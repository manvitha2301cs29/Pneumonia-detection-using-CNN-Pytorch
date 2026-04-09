# data.py — Data loading, preprocessing, and augmentation

import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import config


def get_transforms():
    """
    Returns a dict of torchvision transforms for each split.

    Training  → augmentation + normalization
    Val/Test  → only resize + normalization (no augmentation)

    ResNet-50 was pretrained on ImageNet, so we use ImageNet
    mean & std for normalization.
    """
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std  = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.Grayscale(num_output_channels=config.CHANNELS),  # X-rays are grayscale
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.Grayscale(num_output_channels=config.CHANNELS),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    return {
        "train": train_transform,
        "val":   val_test_transform,
        "test":  val_test_transform,
    }


def get_datasets(transforms_dict):
    """
    Loads train / val / test datasets using torchvision ImageFolder.
    ImageFolder expects this folder structure:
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
    """
    datasets_dict = {
        "train": datasets.ImageFolder(root=config.TRAIN_DIR,
                                      transform=transforms_dict["train"]),
        "val":   datasets.ImageFolder(root=config.VAL_DIR,
                                      transform=transforms_dict["val"]),
        "test":  datasets.ImageFolder(root=config.TEST_DIR,
                                      transform=transforms_dict["test"]),
    }
    return datasets_dict


def get_dataloaders(datasets_dict):
    """
    Wraps datasets in DataLoaders for batched, parallel loading.
    Training set is shuffled; val and test are not.
    """
    dataloaders = {
        "train": DataLoader(
            datasets_dict["train"],
            batch_size=config.BATCH_SIZE,
            shuffle=True,
            num_workers=config.NUM_WORKERS,
            pin_memory=config.PIN_MEMORY,
        ),
        "val": DataLoader(
            datasets_dict["val"],
            batch_size=config.BATCH_SIZE,
            shuffle=False,
            num_workers=config.NUM_WORKERS,
            pin_memory=config.PIN_MEMORY,
        ),
        "test": DataLoader(
            datasets_dict["test"],
            batch_size=config.BATCH_SIZE,
            shuffle=False,
            num_workers=config.NUM_WORKERS,
            pin_memory=config.PIN_MEMORY,
        ),
    }
    return dataloaders


def print_dataset_info(datasets_dict):
    """Utility — prints class distribution for each split."""
    for split, dataset in datasets_dict.items():
        total = len(dataset)
        class_counts = {cls: 0 for cls in dataset.classes}
        for _, label in dataset.samples:
            class_counts[dataset.classes[label]] += 1
        print(f"\n[{split.upper()}]  Total: {total}")
        for cls, count in class_counts.items():
            print(f"  {cls:12s}: {count:5d}  ({100*count/total:.1f}%)")


# ── Quick test ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    tfms     = get_transforms()
    dsets    = get_datasets(tfms)
    loaders  = get_dataloaders(dsets)
    print_dataset_info(dsets)

    # Inspect one batch
    imgs, labels = next(iter(loaders["train"]))
    print(f"\nBatch shape : {imgs.shape}")    # [32, 3, 224, 224]
    print(f"Label shape : {labels.shape}")   # [32]
    print(f"Classes     : {dsets['train'].classes}")
