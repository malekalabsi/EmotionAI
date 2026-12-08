import os

# Limit the number of threads to reduce memory usage
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from pathlib import Path

import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Limit TensorFlow threads
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)


# =====================================
# 1. Project Paths
# =====================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_PATH = BASE_DIR / "models" / "emotion_model.keras"
REPORTS_DIR = BASE_DIR / "reports"

X_TEST_PATH = PROCESSED_DIR / "X_test.npy"
Y_TEST_PATH = PROCESSED_DIR / "y_test.npy"


# =====================================
# 2. Load Test Data
# =====================================

print("Loading test data...")

for file_path in [X_TEST_PATH, Y_TEST_PATH, MODEL_PATH]:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )

X_test = np.load(X_TEST_PATH)
y_test = np.load(Y_TEST_PATH)

print("Test data loaded successfully!")
print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)


# =====================================
# 3. Validate Test Data
# =====================================

if X_test.ndim != 2 or X_test.shape[1] != 41:
    raise ValueError("X_test must have shape (samples, 41).")

if y_test.ndim != 1:
    raise ValueError("y_test must be a one-dimensional array.")

if len(X_test) != len(y_test):
    raise ValueError("X_test and y_test sample counts do not match.")

if len(y_test) == 0:
    raise ValueError("Test dataset is empty.")

if not np.isin(y_test, range(6)).all():
    raise ValueError("y_test contains invalid emotion labels.")


# =====================================
# 4. Load Trained Model
# =====================================

print("\nLoading trained model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")

if model.input_shape[-1] != X_test.shape[1]:
    raise ValueError("Model input shape does not match test data.")

if model.output_shape[-1] != 6:
    raise ValueError("Model must output exactly 6 emotion classes.")


# =====================================
# 5. Evaluate Model
# =====================================

print("\nEvaluating model...")

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print("\nTest Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_accuracy, 4))


# =====================================
# 6. Make Predictions
# =====================================

print("\nMaking predictions...")

predictions = model.predict(X_test, verbose=1)

y_pred = np.argmax(predictions, axis=1)

print("Predictions completed!")


# =====================================
# 7. Calculate Accuracy
# =====================================

accuracy = accuracy_score(y_test, y_pred)

print("\nFinal Accuracy:", round(accuracy, 4))

if not np.isclose(test_accuracy, accuracy, atol=1e-4):
    print("Warning: Evaluation accuracy and prediction accuracy differ.")


# =====================================
# 8. Classification Report
# =====================================

emotion_names = [
    "Sadness",
    "Joy",
    "Love",
    "Anger",
    "Fear",
    "Surprise"
]

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1, 2, 3, 4, 5],
    target_names=emotion_names,
    zero_division=0
)

print("\nClassification Report:")
print(report)


# =====================================
# 9. Confusion Matrix
# =====================================

matrix = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1, 2, 3, 4, 5]
)

print("\nConfusion Matrix:")
print(matrix)


# =====================================
# 10. Save Evaluation Results
# =====================================

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

report_path = REPORTS_DIR / "evaluation_results.txt"

with open(report_path, "w", encoding="utf-8") as file:

    file.write("EMOTION DETECTION MODEL - EVALUATION RESULTS\n")
    file.write("=" * 50 + "\n\n")

    file.write(f"Test Loss: {test_loss:.4f}\n")
    file.write(f"Test Accuracy: {test_accuracy:.4f}\n")
    file.write(f"Final Accuracy: {accuracy:.4f}\n\n")

    file.write("CLASSIFICATION REPORT\n")
    file.write("-" * 50 + "\n")
    file.write(report)

    file.write("\nCONFUSION MATRIX\n")
    file.write("-" * 50 + "\n")
    file.write(str(matrix))

print("\nEvaluation results saved successfully!")
print(f"File location: {report_path}")
