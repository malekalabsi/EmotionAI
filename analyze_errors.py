import os

# Limit the number of threads
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import tensorflow as tf

# Limit TensorFlow threads
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)


# =====================================
# 1. Load Test Data
# =====================================

print("Loading test data...")

X_test = np.load("data/processed/X_test.npy")
y_test = np.load("data/processed/y_test.npy")

# Load original test texts
test_df = pd.read_csv("data/test_clean.csv")

if len(test_df) != len(y_test):
    raise ValueError(
        "Test texts and prepared test labels do not match. "
        "Run prepare_data.py again after confirming the cleaned test CSV."
    )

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
# 3. Make Predictions
# =====================================

print("\nMaking predictions...")

predictions = model.predict(X_test, verbose=1)

y_pred = np.argmax(predictions, axis=1)

print("Predictions completed!")


# =====================================
# 4. Define Emotion Names
# =====================================

emotion_names = {
    0: "Sadness",
    1: "Joy",
    2: "Love",
    3: "Anger",
    4: "Fear",
    5: "Surprise"
}


# =====================================
# 5. Find Incorrect Predictions
# =====================================

print("\nAnalyzing prediction errors...")

wrong_indices = np.where(y_test != y_pred)[0]

errors_df = pd.DataFrame({
    "Actual Emotion": [
        emotion_names[label] for label in y_test[wrong_indices]
    ],
    "Predicted Emotion": [
        emotion_names[label] for label in y_pred[wrong_indices]
    ],
    "Text": test_df.iloc[wrong_indices]["text"].values
})

print("\nTotal test samples:", len(y_test))
print("Incorrect predictions:", len(errors_df))
print("Correct predictions:", len(y_test) - len(errors_df))


# =====================================
# 6. Analyze Most Common Errors
# =====================================

print("\nMost Common Classification Errors:")

error_counts = errors_df.groupby(
    ["Actual Emotion", "Predicted Emotion"]
).size().sort_values(ascending=False)

print(error_counts)


# =====================================
# 7. Save Error Analysis
# =====================================

os.makedirs("reports", exist_ok=True)

errors_df.to_csv(
    "reports/incorrect_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

error_counts.to_csv(
    "reports/common_errors.csv",
    header=["Count"],
    encoding="utf-8-sig"
)

print("\nError analysis saved successfully!")
print("Files:")
print("- reports/incorrect_predictions.csv")
print("- reports/common_errors.csv")
