# predict.py — Run inference on a single X-ray image

import sys
from PIL import Image
import torch
from torchvision import transforms

import config
from model import build_model
from utils import load_checkpoint, predict_single_image


def load_image(image_path: str) -> torch.Tensor:
    """Loads and preprocesses a single image for inference."""
    transform = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.Grayscale(num_output_channels=config.CHANNELS),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    image = Image.open(image_path).convert("RGB")
    return transform(image)


def predict(image_path: str):
    """
    Loads the best saved model and predicts on a given X-ray image.

    Usage:
        python predict.py path/to/xray.jpg
    """
    # Load model
    model = build_model(freeze_backbone=False).to(config.DEVICE)
    load_checkpoint(model, optimizer=None, path=config.BEST_MODEL_PATH)

    # Preprocess image
    image_tensor = load_image(image_path)

    # Predict
    pred_class, confidence = predict_single_image(
        model, image_tensor, config.CLASSES, config.DEVICE)

    print(f"\nImage      : {image_path}")
    print(f"Prediction : {pred_class}")
    print(f"Confidence : {confidence:.2f}%")

    if pred_class == "PNEUMONIA":
        print("⚠️  Model detected signs of Pneumonia.")
    else:
        print("✓  Model classified X-ray as Normal.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_xray_image>")
        sys.exit(1)
    predict(sys.argv[1])
