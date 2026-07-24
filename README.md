# Handwritten Digit Classifier (CNN)

A deep learning project that classifies handwritten digits (0-9) using a
Convolutional Neural Network built with TensorFlow/Keras.

## Overview
This project demonstrates an end-to-end deep learning pipeline:
- Data loading and normalization
- CNN architecture design (Conv2D, BatchNorm, MaxPooling, Dropout)
- Model training with early stopping to prevent overfitting
- Evaluation with accuracy, classification report, and confusion matrix
- Visualization of training curves
- Saving the trained model for reuse

## Dataset
The [Digits dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#digits-dataset)
built into scikit-learn: 1,797 grayscale images (8x8 pixels) of handwritten
digits 0-9. Chosen so the project runs fully offline with no external
downloads required.

## Results
- **Test Accuracy: 99.44%**
- **Test Loss: 0.0199**
- Macro-averaged F1-score: 0.99 across all 10 digit classes

See `training_curves.png` for accuracy/loss over epochs and
`confusion_matrix.png` for per-class performance.

## Architecture
```
Input (8x8x1)
 -> Conv2D(32, 3x3) -> BatchNorm
 -> Conv2D(64, 3x3) -> MaxPooling2D -> Dropout(0.25)
 -> Flatten -> Dense(128) -> Dropout(0.4)
 -> Dense(10, softmax)
```

## How to Run
```bash
pip install -r requirements.txt
python train_model.py
```

This trains the model, prints evaluation metrics, and saves:
- `digit_cnn_model.keras` — the trained model
- `training_curves.png` — accuracy/loss plots
- `confusion_matrix.png` — per-class prediction breakdown

## Tech Stack
Python, TensorFlow/Keras, scikit-learn, NumPy, Matplotlib, Seaborn

## Possible Extensions
- Scale up to the full MNIST dataset (28x28, 60,000 images)
- Add data augmentation (rotation, shifting) for robustness
- Deploy as a simple web app where users draw a digit and get a live prediction
