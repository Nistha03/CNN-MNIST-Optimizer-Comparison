"""
Comparative Analysis of Gradient Descent Optimization Algorithms
for CNN-Based MNIST Digit Classification.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow import keras
from tensorflow.keras import layers

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 42
EPOCHS = 10
BATCH_SIZE = 128
VALIDATION_SPLIT = 0.1
LEARNING_RATE = 0.001
MOMENTUM = 0.9

RESULTS_DIR = Path(__file__).resolve().parent / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

OPTIMIZER_CONFIGS = {
    "SGD": lambda: keras.optimizers.SGD(learning_rate=LEARNING_RATE),
    "SGD + Momentum": lambda: keras.optimizers.SGD(
        learning_rate=LEARNING_RATE, momentum=MOMENTUM
    ),
    "RMSprop": lambda: keras.optimizers.RMSprop(learning_rate=LEARNING_RATE),
    "Adam": lambda: keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    "Adagrad": lambda: keras.optimizers.Adagrad(learning_rate=LEARNING_RATE),
}


def set_seeds(seed: int = SEED) -> None:
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_cnn() -> keras.Model:
    """Build the required CNN architecture (same for every optimizer)."""
    model = keras.Sequential(
        [
            layers.Input(shape=(28, 28, 1)),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(10, activation="softmax"),
        ],
        name="MNIST_CNN",
    )
    return model


def load_mnist_data():
    """Load and normalize MNIST to [0, 1]."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)
    return (x_train, y_train), (x_test, y_test)


def train_with_optimizer(
    optimizer_name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Train a fresh CNN with the given optimizer and collect metrics."""
    set_seeds(SEED)
    model = build_cnn()
    optimizer = OPTIMIZER_CONFIGS[optimizer_name]()
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    start_time = time.perf_counter()
    history = model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        verbose=1,
    )
    training_time = time.perf_counter() - start_time

    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)

    precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    return {
        "optimizer": optimizer_name,
        "model": model,
        "history": history.history,
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "training_time": float(training_time),
        "y_pred": y_pred,
        "classification_report": classification_report(
            y_test, y_pred, digits=4, zero_division=0
        ),
    }


def plot_training_curves(all_results: list[dict]) -> None:
    """Generate plots A–D: training/validation accuracy and loss curves."""
    metrics = [
        ("accuracy", "Training Accuracy vs. Epoch", "A_training_accuracy.png"),
        ("val_accuracy", "Validation Accuracy vs. Epoch", "B_validation_accuracy.png"),
        ("loss", "Training Loss vs. Epoch", "C_training_loss.png"),
        ("val_loss", "Validation Loss vs. Epoch", "D_validation_loss.png"),
    ]

    for key, title, filename in metrics:
        plt.figure(figsize=(10, 6))
        for result in all_results:
            history = result["history"]
            epochs = range(1, len(history[key]) + 1)
            plt.plot(epochs, history[key], marker="o", markersize=4, label=result["optimizer"])
        plt.xlabel("Epoch")
        plt.ylabel(key.replace("_", " ").title())
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / filename, dpi=150)
        plt.close()


def plot_test_accuracy_bar(df: pd.DataFrame) -> None:
    """Plot E: Final test accuracy comparison."""
    plt.figure(figsize=(10, 6))
    colors = sns.color_palette("viridis", len(df))
    bars = plt.bar(df["Optimizer"], df["Test Accuracy"], color=colors)
    plt.ylabel("Test Accuracy")
    plt.title("Final Test Accuracy Comparison")
    plt.ylim(0, 1.05)
    for bar, acc in zip(bars, df["Test Accuracy"]):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{acc:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "E_test_accuracy_comparison.png", dpi=150)
    plt.close()


def plot_training_time_bar(df: pd.DataFrame) -> None:
    """Plot F: Training time comparison."""
    plt.figure(figsize=(10, 6))
    colors = sns.color_palette("magma", len(df))
    bars = plt.bar(df["Optimizer"], df["Training Time (s)"], color=colors)
    plt.ylabel("Training Time (seconds)")
    plt.title("Training Time Comparison")
    for bar, t in zip(bars, df["Training Time (s)"]):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{t:.1f}s",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "F_training_time_comparison.png", dpi=150)
    plt.close()


def plot_precision_recall_f1(df: pd.DataFrame) -> None:
    """Plot G: Grouped bar chart for precision, recall, and F1-score."""
    metrics = ["Precision", "Recall", "F1-Score"]
    x = np.arange(len(df))
    width = 0.25

    plt.figure(figsize=(12, 6))
    for i, metric in enumerate(metrics):
        plt.bar(x + i * width, df[metric], width, label=metric)

    plt.xlabel("Optimizer")
    plt.ylabel("Score")
    plt.title("Precision, Recall and F1-Score Comparison")
    plt.xticks(x + width, df["Optimizer"], rotation=15)
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "G_precision_recall_f1_comparison.png", dpi=150)
    plt.close()


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, optimizer: str) -> None:
    """Plot H: Confusion matrix for the best optimizer."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(9, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=range(10),
        yticklabels=range(10),
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(f"Confusion Matrix - Best Optimizer: {optimizer}")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "H_confusion_matrix_best.png", dpi=150)
    plt.close()


def plot_per_class_accuracy(
    y_true: np.ndarray, y_pred: np.ndarray, optimizer: str
) -> None:
    """Plot I: Per-class accuracy for the best model."""
    per_class_acc = []
    for digit in range(10):
        mask = y_true == digit
        acc = np.mean(y_pred[mask] == y_true[mask]) if np.any(mask) else 0.0
        per_class_acc.append(acc)

    plt.figure(figsize=(10, 6))
    bars = plt.bar(range(10), per_class_acc, color=sns.color_palette("crest", 10))
    plt.xlabel("Digit Class")
    plt.ylabel("Classification Accuracy")
    plt.title(f"Per-Class Accuracy - Best Optimizer: {optimizer}")
    plt.xticks(range(10))
    plt.ylim(0, 1.05)
    for bar, acc in zip(bars, per_class_acc):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{acc:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "I_per_class_accuracy_best.png", dpi=150)
    plt.close()

    return per_class_acc


def build_comparison_table(all_results: list[dict]) -> pd.DataFrame:
    """Build the final comparison table."""
    rows = []
    for r in all_results:
        rows.append(
            {
                "Optimizer": r["optimizer"],
                "Test Loss": round(r["test_loss"], 4),
                "Test Accuracy": round(r["test_accuracy"], 4),
                "Precision": round(r["precision"], 4),
                "Recall": round(r["recall"], 4),
                "F1-Score": round(r["f1_score"], 4),
                "Training Time (s)": round(r["training_time"], 2),
            }
        )
    return pd.DataFrame(rows)


def save_architecture_summary() -> None:
    """Save CNN architecture summary to a text file."""
    model = build_cnn()
    summary_path = RESULTS_DIR / "cnn_architecture_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        model.summary(print_fn=lambda line: f.write(line + "\n"))
        f.write("\n\nTotal trainable parameters: ")
        f.write(f"{model.count_params():,}\n")


def save_training_config() -> None:
    """Save training and optimizer configurations."""
    config = {
        "dataset": "MNIST",
        "image_size": "28x28x1",
        "normalization": "[0, 1]",
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "validation_split": VALIDATION_SPLIT,
        "loss": "sparse_categorical_crossentropy",
        "random_seed": SEED,
        "optimizers": {
            "SGD": {"learning_rate": LEARNING_RATE},
            "SGD + Momentum": {"learning_rate": LEARNING_RATE, "momentum": MOMENTUM},
            "RMSprop": {"learning_rate": LEARNING_RATE},
            "Adam": {"learning_rate": LEARNING_RATE},
            "Adagrad": {"learning_rate": LEARNING_RATE},
        },
    }
    with open(RESULTS_DIR / "training_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def main() -> None:
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    set_seeds(SEED)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")
    print("=" * 70)
    print("CNN-Based MNIST Digit Classification - Optimizer Comparison")
    print("=" * 70)

    save_architecture_summary()
    save_training_config()

    (x_train, y_train), (x_test, y_test) = load_mnist_data()
    print(f"\nTraining samples: {len(x_train):,} | Test samples: {len(x_test):,}")

    all_results = []
    for name in OPTIMIZER_CONFIGS:
        print(f"\n{'-' * 70}\nTraining with optimizer: {name}\n{'-' * 70}")
        result = train_with_optimizer(name, x_train, y_train, x_test, y_test)
        all_results.append(result)
        print(
            f"  Test Accuracy: {result['test_accuracy']:.4f} | "
            f"Test Loss: {result['test_loss']:.4f} | "
            f"Time: {result['training_time']:.2f}s"
        )

    comparison_df = build_comparison_table(all_results)
    comparison_df.to_csv(RESULTS_DIR / "comparison_table.csv", index=False)

    print("\n" + "=" * 70)
    print("FINAL COMPARISON TABLE")
    print("=" * 70)
    print(comparison_df.to_string(index=False))

    best_result = max(all_results, key=lambda r: r["test_accuracy"])
    best_name = best_result["optimizer"]
    print(f"\nBest-performing optimizer: {best_name} "
          f"(Test Accuracy: {best_result['test_accuracy']:.4f})")

    print("\nGenerating plots...")
    plot_training_curves(all_results)
    plot_test_accuracy_bar(comparison_df)
    plot_training_time_bar(comparison_df)
    plot_precision_recall_f1(comparison_df)
    plot_confusion_matrix(y_test, best_result["y_pred"], best_name)
    per_class_acc = plot_per_class_accuracy(y_test, best_result["y_pred"], best_name)

    with open(RESULTS_DIR / "best_optimizer_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Best Optimizer: {best_name}\n")
        f.write(f"Test Accuracy: {best_result['test_accuracy']:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(best_result["classification_report"])
        f.write("\nPer-Class Accuracy:\n")
        for digit, acc in enumerate(per_class_acc):
            f.write(f"  Digit {digit}: {acc:.4f}\n")

    print(f"\nAll results saved to: {RESULTS_DIR}")
    print(f"Plots saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
