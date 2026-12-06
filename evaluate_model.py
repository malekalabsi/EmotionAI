import os

# Limit the number of threads to reduce memory usage
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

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
# 1. Load Test Data
# =====================================

print("Loading test data...")

X_test = np.load("data/processed/X_test.npy")
y_test = np.load("data/processed/y_test.npy")

print("Test data loaded successfully!")
print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)


# =====================================
# 2. Load Trained Model
# =====================================

print("\nLoading trained model...")

model = tf.keras.models.load_model("models/emotion_model.keras")

print("Model loaded successfully!")


# =====================================
# 3. Evaluate Model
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
# 4. Make Predictions
# =====================================

print("\nMaking predictions...")

predictions = model.predict(X_test, verbose=1)

y_pred = np.argmax(predictions, axis=1)

print("Predictions completed!")


# =====================================
# 5. Calculate Accuracy
# =====================================

accuracy = accuracy_score(y_test, y_pred)

print("\nFinal Accuracy:", round(accuracy, 4))


# =====================================
# 6. Classification Report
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
# 7. Confusion Matrix
# =====================================

matrix = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1, 2, 3, 4, 5]
)

print("\nConfusion Matrix:")
print(matrix)


# =====================================
# 8. Save Evaluation Results
# =====================================

os.makedirs("reports", exist_ok=True)

with open("reports/evaluation_results.txt", "w", encoding="utf-8") as file:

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
print("File location: reports/evaluation_results.txt")
