import os

# Limit the number of threads
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve
from sklearn.metrics import log_loss


# Limit TensorFlow threads
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)


# =====================================
# 1. Load Test Data
# =====================================

print("Loading test data...")

X_test = np.load("data/processed/X_test.npy")
y_test = np.load("data/processed/y_test.npy")

print("Test data loaded successfully!")


# =====================================
# 2. Load Trained Model
# =====================================

print("\nLoading trained model...")

model = tf.keras.models.load_model(
    "models/emotion_model.keras"
)

print("Model loaded successfully!")


# =====================================
# 3. Get Prediction Probabilities
# =====================================

print("\nMaking predictions...")

probabilities = model.predict(X_test, verbose=1)

y_pred = np.argmax(probabilities, axis=1)

confidence = np.max(probabilities, axis=1)

correct = (y_pred == y_test).astype(int)

print("Predictions completed!")


# =====================================
# 4. Calculate Calibration Data
# =====================================

number_of_bins = 10

bin_edges = np.linspace(0, 1, number_of_bins + 1)

bin_confidences = []
bin_accuracies = []
bin_counts = []

for i in range(number_of_bins):

    lower = bin_edges[i]
    upper = bin_edges[i + 1]

    if i == number_of_bins - 1:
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
# 5. Calculate Expected Calibration Error
# =====================================

ece = 0

for conf, acc, count in zip(
    bin_confidences,
    bin_accuracies,
    bin_counts
):

    ece += (count / len(y_test)) * abs(acc - conf)


# =====================================
# 6. Calculate Log Loss
# =====================================

test_log_loss = log_loss(
    y_test,
    probabilities,
    labels=[0, 1, 2, 3, 4, 5]
)


# =====================================
# 7. Print Results
# =====================================

print("\nCalibration Results")
print("=" * 50)

print("Expected Calibration Error (ECE):", round(ece, 4))
print("Log Loss:", round(test_log_loss, 4))

print("\nCalibration by Confidence Group:")
print("-" * 50)

for i in range(len(bin_confidences)):

    print(
        f"Confidence: {bin_confidences[i]:.3f} | "
        f"Accuracy: {bin_accuracies[i]:.3f} | "
        f"Samples: {bin_counts[i]}"
    )


# =====================================
# 8. Create Reliability Diagram
# =====================================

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

os.makedirs("reports", exist_ok=True)

plt.savefig(
    "reports/reliability_diagram.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nReliability diagram saved successfully!")
print("File: reports/reliability_diagram.png")


# =====================================
# 9. Save Calibration Results
# =====================================

with open(
    "reports/calibration_results.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("MODEL CALIBRATION RESULTS\n")
    file.write("=" * 50 + "\n\n")

    file.write(f"ECE: {ece:.4f}\n")
    file.write(f"Log Loss: {test_log_loss:.4f}\n\n")

    file.write("CONFIDENCE GROUPS\n")
    file.write("-" * 50 + "\n")

    for i in range(len(bin_confidences)):

        file.write(
            f"Confidence: {bin_confidences[i]:.3f} | "
            f"Accuracy: {bin_accuracies[i]:.3f} | "
            f"Samples: {bin_counts[i]}\n"
        )

print("Calibration results saved successfully!")