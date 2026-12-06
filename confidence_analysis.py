import os

# Limit the number of threads to reduce memory usage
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

test_df = pd.read_csv("data/test_clean.csv")

if len(test_df) != len(y_test):
    raise ValueError("Test data and original texts do not match!")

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

probabilities = model.predict(X_test, verbose=1)

# Get the predicted emotion
y_pred = np.argmax(probabilities, axis=1)

# Get the highest probability for each prediction
confidence = np.max(probabilities, axis=1)

print("Predictions completed!")


# =====================================
# 4. Define Emotion Names
# =====================================

emotion_names = [
    "Sadness",
    "Joy",
    "Love",
    "Anger",
    "Fear",
    "Surprise"
]


# =====================================
# 5. Get Top Two Probabilities
# =====================================

sorted_probabilities = np.sort(probabilities, axis=1)

highest_probability = sorted_probabilities[:, -1]
second_highest_probability = sorted_probabilities[:, -2]

# Difference between the top two probabilities
confidence_gap = highest_probability - second_highest_probability


# =====================================
# 6. Create Results DataFrame
# =====================================

results_df = pd.DataFrame({
    "Actual Emotion": [
        emotion_names[label] for label in y_test
    ],
    "Predicted Emotion": [
        emotion_names[label] for label in y_pred
    ],
    "Confidence": confidence,
    "Second Highest Probability": second_highest_probability,
    "Confidence Gap": confidence_gap,
    "Correct Prediction": y_test == y_pred,
    "Text": test_df["text"].values
})

# Add probability for each emotion
for index, emotion in enumerate(emotion_names):
    results_df[f"{emotion} Probability"] = probabilities[:, index]


# =====================================
# 7. Analyze Correct and Incorrect Predictions
# =====================================

print("\nConfidence Analysis")
print("=" * 50)

correct_df = results_df[
    results_df["Correct Prediction"] == True
]

incorrect_df = results_df[
    results_df["Correct Prediction"] == False
]

print("\nTotal predictions:", len(results_df))
print("Correct predictions:", len(correct_df))
print("Incorrect predictions:", len(incorrect_df))

print("\nAverage Confidence:")
print("Correct predictions:",
      round(correct_df["Confidence"].mean(), 4))

print("Incorrect predictions:",
      round(incorrect_df["Confidence"].mean(), 4))

print("\nAverage Confidence Gap:")
print("Correct predictions:",
      round(correct_df["Confidence Gap"].mean(), 4))

print("Incorrect predictions:",
      round(incorrect_df["Confidence Gap"].mean(), 4))


# =====================================
# 8. Analyze High-Confidence Errors
# =====================================

high_confidence_errors = incorrect_df[
    incorrect_df["Confidence"] >= 0.80
]

low_confidence_errors = incorrect_df[
    incorrect_df["Confidence"] < 0.50
]

print("\nHigh-Confidence Errors (80% or more):",
      len(high_confidence_errors))

print("Low-Confidence Errors (less than 50%):",
      len(low_confidence_errors))


# =====================================
# 9. Display Most Confusing Examples
# =====================================

print("\nExamples of High-Confidence Errors:")
print("-" * 50)

print(
    high_confidence_errors[
        [
            "Actual Emotion",
            "Predicted Emotion",
            "Confidence",
            "Confidence Gap",
            "Text"
        ]
    ].head(10).to_string(index=False)
)


print("\nExamples of Low-Confidence Errors:")
print("-" * 50)

print(
    low_confidence_errors[
        [
            "Actual Emotion",
            "Predicted Emotion",
            "Confidence",
            "Confidence Gap",
            "Text"
        ]
    ].head(10).to_string(index=False)
)


# =====================================
# 10. Save Results
# =====================================

os.makedirs("reports", exist_ok=True)

incorrect_df.to_csv(
    "reports/incorrect_predictions_with_confidence.csv",
    index=False,
    encoding="utf-8-sig"
)

summary = (
    "CONFIDENCE ANALYSIS RESULTS\n"
    + "=" * 50 + "\n\n"
    + f"Total predictions: {len(results_df)}\n"
    + f"Correct predictions: {len(correct_df)}\n"
    + f"Incorrect predictions: {len(incorrect_df)}\n\n"
    + f"Average confidence - Correct: {correct_df['Confidence'].mean():.4f}\n"
    + f"Average confidence - Incorrect: {incorrect_df['Confidence'].mean():.4f}\n\n"
    + f"Average confidence gap - Correct: {correct_df['Confidence Gap'].mean():.4f}\n"
    + f"Average confidence gap - Incorrect: {incorrect_df['Confidence Gap'].mean():.4f}\n\n"
    + f"High-confidence errors (>= 0.80): {len(high_confidence_errors)}\n"
    + f"Low-confidence errors (< 0.50): {len(low_confidence_errors)}\n"
)

with open(
    "reports/confidence_summary.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(summary)

print("\nConfidence analysis saved successfully!")
print("Files:")
print("- reports/incorrect_predictions_with_confidence.csv")
print("- reports/confidence_summary.txt")
