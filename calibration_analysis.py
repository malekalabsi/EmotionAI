
import os
from pathlib import Path

# Limit the number of threads
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import log_loss


# =====================================
# 1. Configuration
# =====================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_PATH = BASE_DIR / "models" / "emotion_model.keras"
REPORTS_DIR = BASE_DIR / "reports"

NUM_CLASSES = 6
MAX_LENGTH = 41
NUMBER_OF_BINS = 10

CLASS_LABELS = list(range(NUM_CLASSES))


# Limit TensorFlow threads
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)


# =====================================
# 2. Validate Required Files
# =====================================

required_files = [
    PROCESSED_DIR / "X_test.npy",
    PROCESSED_DIR / "y_test.npy",
    MODEL_PATH
]

for file_path in required_files:

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )


# =====================================
# 3. Load Test Data
# =====================================

print("Loading test data...")

X_test = np.load(PROCESSED_DIR / "X_test.npy")
y_test = np.load(PROCESSED_DIR / "y_test.npy")

if X_test.ndim != 2 or X_test.shape[1] != MAX_LENGTH:
    raise ValueError(
        f"X_test must have shape (samples, {MAX_LENGTH})."
    )

if y_test.ndim != 1:
    raise ValueError("y_test must be a 1D array.")

if len(X_test) != len(y_test):
    raise ValueError(
        "X_test and y_test must contain the same number of samples."
    )

if len(y_test) == 0:
    raise ValueError("Test dataset is empty.")

if not np.isin(y_test, CLASS_LABELS).all():
    raise ValueError(
        "y_test contains invalid class labels."
    )

print("Test data loaded successfully!")


# =====================================
# 4. Load Trained Model
# =====================================

print("\nLoading trained model...")

model = tf.keras.models.load_model(MODEL_PATH)

if model.input_shape[-1] != MAX_LENGTH:
    raise ValueError(
        f"Model input length must be {MAX_LENGTH}."
    )

if model.output_shape[-1] != NUM_CLASSES:
    raise ValueError(
        f"Model must output {NUM_CLASSES} classes."
    )

print("Model loaded successfully!")


# =====================================
# 5. Get Prediction Probabilities
# =====================================

print("\nMaking predictions...")

probabilities = model.predict(X_test, verbose=0)

if probabilities.shape != (len(y_test), NUM_CLASSES):
    raise ValueError(
        "Model predictions have an unexpected shape."
    )

if not np.isfinite(probabilities).all():
    raise ValueError(
        "Model predictions contain invalid values."
    )

if not np.allclose(
    probabilities.sum(axis=1),
    1.0,
    atol=1e-5
):
    raise ValueError(
        "Prediction probabilities must sum to 1."
    )

y_pred = np.argmax(probabilities, axis=1)

confidence = np.max(probabilities, axis=1)

correct = (y_pred == y_test).astype(int)

print("Predictions completed!")


# =====================================
# 6. Calculate Calibration Data
# =====================================

bin_edges = np.linspace(0, 1, NUMBER_OF_BINS + 1)

bin_confidences = []
bin_accuracies = []
bin_counts = []

for i in range(NUMBER_OF_BINS):

    lower = bin_edges[i]
    upper = bin_edges[i + 1]

    if i == NUMBER_OF_BINS - 1:
        mask = (confidence >= lower) & (confidence <= upper)
    else:
        mask = (confidence >= lower) & (confidence < upper)

    if np.sum(mask) == 0:
        continue

    average_confidence = np.mean(confidence[mask])

    average_accuracy = np.mean(correct[mask])

    count = np.sum(mask)

    bin_confidences.append(average_confidence)
    bin_accuracies.append(average_accuracy)
    bin_counts.append(count)


# =====================================
# 7. Calculate Expected Calibration Error
# =====================================

ece = 0

for conf, acc, count in zip(
    bin_confidences,
    bin_accuracies,
    bin_counts
):

    ece += (count / len(y_test)) * abs(acc - conf)


# =====================================
# 8. Calculate Log Loss
# =====================================

test_log_loss = log_loss(
    y_test,
    probabilities,
    labels=CLASS_LABELS
)


# =====================================
# 9. Print Results
# =====================================

print("\nCalibration Results")
print("=" * 50)

print("Expected Calibration Error (ECE):", round(ece, 4))
print("Log Loss:", round(test_log_loss, 4))

print("\nCalibration by Confidence Group:")
print("-" * 50)

for conf, acc, count in zip(
    bin_confidences,
    bin_accuracies,
    bin_counts
):

    print(
        f"Confidence: {conf:.3f} | "
        f"Accuracy: {acc:.3f} | "
        f"Samples: {count}"
    )


# =====================================
# 10. Create Reliability Diagram
# =====================================

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

plt.figure(figsize=(8, 6))

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

plt.plot(
    bin_confidences,
    bin_accuracies,
    marker="o",
    label="Model Calibration"
)

plt.xlabel("Average Confidence")
plt.ylabel("Actual Accuracy")

plt.title("Model Reliability Diagram")

plt.legend()
plt.grid(True)

diagram_path = REPORTS_DIR / "reliability_diagram.png"

plt.savefig(
    diagram_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nReliability diagram saved successfully!")
print("File:", diagram_path)


# =====================================
# 11. Save Calibration Results
# =====================================

report_path = REPORTS_DIR / "calibration_results.txt"

with open(
    report_path,
    "w",
    encoding="utf-8"
) as file:

    file.write("MODEL CALIBRATION RESULTS\n")
    file.write("=" * 50 + "\n\n")

    file.write(f"ECE: {ece:.4f}\n")
    file.write(f"Log Loss: {test_log_loss:.4f}\n\n")

    file.write("CONFIDENCE GROUPS\n")
    file.write("-" * 50 + "\n")

    for conf, acc, count in zip(
        bin_confidences,
        bin_accuracies,
        bin_counts
    ):

        file.write(
            f"Confidence: {conf:.3f} | "
            f"Accuracy: {acc:.3f} | "
            f"Samples: {count}\n"
        )

print("Calibration results saved successfully!")
print("File:", report_path)
