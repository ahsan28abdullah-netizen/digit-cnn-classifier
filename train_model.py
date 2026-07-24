"""
Handwritten Digit Classifier (CNN)
------------------------------------
A deep learning project that classifies handwritten digits (0-9)
using a Convolutional Neural Network built with TensorFlow/Keras.

Dataset: sklearn's built-in Digits dataset (1,797 images, 8x8 pixels,
grayscale). Small and fast to train, so it works fully offline -
no external downloads required.

Pipeline: data loading -> preprocessing -> train/test split ->
CNN architecture (Conv2D + MaxPooling + Dropout) -> training ->
evaluation -> save model.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns


def load_data():
    """Load and preprocess the digits dataset."""
    digits = load_digits()
    X = digits.images  # shape: (1797, 8, 8)
    y = digits.target

    # Normalize pixel values to [0, 1]
    X = X / 16.0

    # Reshape for CNN input: (samples, height, width, channels)
    X = X.reshape(-1, 8, 8, 1)

    print(f"Loaded dataset: {X.shape[0]} images, shape {X.shape[1:]}")
    return X, y


def build_model():
    """Build a small CNN architecture suited to 8x8 grayscale images."""
    model = models.Sequential([
        layers.Input(shape=(8, 8, 1)),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(10, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_history(history):
    """Save training curves as an image."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(history.history["accuracy"], label="train")
    axes[0].plot(history.history["val_accuracy"], label="val")
    axes[0].set_title("Accuracy over epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="train")
    axes[1].plot(history.history["val_loss"], label="val")
    axes[1].set_title("Loss over epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=120)
    print("Saved training_curves.png")


def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=120)
    print("Saved confusion_matrix.png")


def main():
    X, y = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_model()
    model.summary()

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True
    )

    history = model.fit(
        X_train, y_train,
        validation_split=0.15,
        epochs=60,
        batch_size=32,
        callbacks=[early_stop],
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest accuracy: {test_acc:.4f}")
    print(f"Test loss: {test_loss:.4f}")

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    plot_history(history)
    plot_confusion_matrix(y_test, y_pred)

    model.save("digit_cnn_model.keras")
    print("Saved model to digit_cnn_model.keras")


if __name__ == "__main__":
    main()
