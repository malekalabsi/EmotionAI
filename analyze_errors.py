
import os
from pathlib import Path

# Limit the number of threads
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import tensorflow as tf


# =====================================
# 1. Configuration
# =====================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_PATH = BASE_DIR / "models" / "emotion_model.keras"
TEST_CSV_PATH = BASE_DIR / "data" / "test_clean.csv"

REPORTS_DIR = BASE_DIR / "reports"

NUM_CLASSES = 6
MAX_LENGTH = 41

EMOTION_NAMES = {
    0: "Sadness",
    1: "Joy",
    2: "Love",
    3: "Anger",
    4: "Fear",
    5: "Surprise"
}


# =====================================
# 2. TensorFlow Configuration
# =====================================

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)


# =====================================
# 3. Load Test Data
# =====================================

print("Loading test data...")

required_files = [
    PROCESSED_DIR / "X_test.npy",
    PROCESSED_DIR / "y_test.npy",
    TEST_CSV_PATH,
    MODEL_PATH
]

for file_path in required_files:
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )

X_test = np.load(PROCESSED_DIR / "X_test.npy")
y_test = np.load(PROCESSED_DIR / "y_test.npy")

test_df = pd.read_csv(TEST_CSV_PATH)

required_columns = {"text", "label"}

if not required_columns.issubset(test_df.columns):
    raise ValueError(
        "Test CSV must contain 'text' and 'label' columns."
    )

if test_df.empty:
    raise ValueError("Test dataset is empty.")

if test_df[["text", "label"]].isnull().any().any():
    raise ValueError("Test dataset contains missing values.")

if X_test.ndim != 2 or X_test.shape[1] != MAX_LENGTH:
    raise ValueError(
        f"Test input must have shape (samples, {MAX_LENGTH})."
    )

if y_test.ndim != 1:
    raise ValueError("Test labels must be a 1D array.")

if len(X_test) != len(y_test):
    raise ValueError(
        "Test inputs and labels do not match."
    )

if len(test_df) != len(y_test):
    raise ValueError(
        "Test texts and prepared test labels do not match. "
        "Run prepare_data.py again after confirming the cleaned test CSV."
    )

if len(y_test) == 0:
    raise ValueError("Test data is empty.")

if not np.isin(y_test, range(NUM_CLASSES)).all():
    raise ValueError("Test labels must be between 0 and 5.")

if not np.isin(test_df["label"], range(NUM_CLASSES)).all():
    raise ValueError("CSV labels must be between 0 and 5.")

if not np.array_equal(
    test_df["label"].to_numpy(),
    y_test
):
    raise ValueError(
        "CSV labels and prepared test labels do not match."
    )

print("Test data loaded successfully!")
print("Test input shape:", X_test.shape)
print("Test labels shape:", y_test.shape)


# =====================================
# 4. Load Trained Model
# =====================================

print("\nLoading trained model...")

model = tf.keras.models.load_model(MODEL_PATH)

if model.input_shape[-1] != MAX_LENGTH:
    raise ValueError("Model input length does not match test data.")

if model.output_shape[-1] != NUM_CLASSES:
    raise ValueError("Model must output six emotion classes.")

print("Model loaded successfully!")


# =====================================
# 5. Make Predictions
# =====================================

print("\nMaking predictions...")

predictions = model.predict(
    X_test,
    verbose=1
)

if predictions.shape != (len(y_test), NUM_CLASSES):
    raise ValueError("Unexpected model prediction shape.")

y_pred = np.argmax(predictions, axis=1)

print("Predictions completed!")


# =====================================
# 6. Find Incorrect Predictions
# =====================================

print("\nAnalyzing prediction errors...")

wrong_indices = np.where(y_test != y_pred)[0]

errors_df = pd.DataFrame({
    "Actual Emotion": [
        EMOTION_NAMES[int(label)]
        for label in y_test[wrong_indices]
    ],
    "Predicted Emotion": [
        EMOTION_NAMES[int(label)]
        for label in y_pred[wrong_indices]
    ],
    "Text": test_df.iloc[wrong_indices]["text"].values
})

print("\nTotal test samples:", len(y_test))
print("Incorrect predictions:", len(errors_df))
print("Correct predictions:", len(y_test) - len(errors_df))


# =====================================
# 7. Analyze Most Common Errors
# =====================================

print("\nMost Common Classification Errors:")

error_counts = errors_df.groupby(
    ["Actual Emotion", "Predicted Emotion"]
).size().sort_values(ascending=False)

print(error_counts)


# =====================================
# 8. Save Error Analysis
# =====================================

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

errors_df.to_csv(
    REPORTS_DIR / "incorrect_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

error_counts.to_csv(
    REPORTS_DIR / "common_errors.csv",
    header=["Count"],
    encoding="utf-8-sig"
)

print("\nError analysis saved successfully!")
print("Files:")
print("- reports/incorrect_predictions.csv")
print("- reports/common_errors.csv")
