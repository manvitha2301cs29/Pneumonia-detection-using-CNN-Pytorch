# Pneumonia-detection-using-CNN-Pytorch
This project focuses on automated pneumonia detection from chest X-ray images using Deep Learning and Convolutional Neural Networks (CNNs) implemented in PyTorch. The goal is to classify chest X-ray images into Pneumonia and Normal categories with high accuracy by leveraging transfer learning with pre-trained CNN models.
Pneumonia is a serious lung infection that can be life-threatening if not diagnosed early. Chest X-ray imaging is one of the most common diagnostic tools used by clinicians, but manual interpretation can be time-consuming and subjective.

This project implements an end-to-end Deep Learning pipeline using PyTorch and Convolutional Neural Networks (CNNs) to automatically classify chest X-ray images into Pneumonia and Normal categories.
The solution leverages transfer learning with pre-trained CNN architectures to achieve strong performance on a medically validated dataset.

🎯 Objectives

Build a robust binary image classification model for pneumonia detection

Apply transfer learning to medical imaging data

Perform data preprocessing and augmentation to improve generalization

Train, evaluate, save, and reload PyTorch models

Demonstrate a complete real-world deep learning workflow

📂 Dataset

Source: Kaggle – Chest X-Ray Pneumonia Dataset

Total Images: 5,863

Classes: Pneumonia, Normal

Image Type: Chest X-ray (Anterior–Posterior)

Patients: Pediatric (1–5 years old)

Validation: Diagnoses confirmed by multiple expert radiologists

🧠 Model Architecture

Base Model: Pre-trained CNN (Transfer Learning)

Framework: PyTorch

Loss Function: Cross-Entropy Loss

Optimizer: Adam

Evaluation Metrics: Accuracy, Loss

Transfer learning enables faster convergence and better generalization on limited medical imaging data.

🔄 Project Pipeline

Dataset download and extraction from Kaggle

Data exploration and class distribution analysis

Image preprocessing and normalization

Data augmentation (rotation, flipping, resizing)

Data loading using PyTorch DataLoader

Model building using pre-trained CNN

Training and validation

Model evaluation on test data

Saving and loading trained model

🛠 Tech Stack

Programming Language: Python

Deep Learning Framework: PyTorch

Libraries: torchvision, NumPy, Matplotlib

Hardware: GPU (recommended)

📊 Results
Metric	                      Value

Test Accuracy (Overall)     	 83%


Class-wise Test Accuracy: 

Class                        	Accuracy

Normal (Class 0)	             64% (127 / 196)
Pneumonia (Class 1)            94% (300 / 316)

📌 Key Learnings

Practical implementation of CNNs using PyTorch

Importance of data augmentation in medical imaging

Effective use of transfer learning

End-to-end ML project structuring for production readiness

🔮 Future Improvements

Add Grad-CAM for model explainability

Extend to multi-class classification (viral vs bacterial pneumonia)

Deploy model using Flask/FastAPI

Hyperparameter tuning for improved performance

📚 References

Deep Learning with PyTorch: Zero to GANs

PyTorch Official Documentation

Kaggle Chest X-Ray Pneumonia Dataset

Analytics Vidhya PyTorch CNN Tutorials
