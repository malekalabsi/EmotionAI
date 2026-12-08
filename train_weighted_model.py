
import os
from pathlib import Path

# Limit the number of threads to reduce memory usage
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report


# =====================================
# 1. Configuration
# =====================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

BASELINE_MODEL_PATH = MODEL_DIR / "emotion_model.keras"
WEIGHTED_MODEL_PATH = MODEL_DIR / "emotion_model_weighted.keras"

REPORT_PATH = REPORTS_DIR / "weighted_model_comparison.txt"

NUM_CLASSES = 6
MAX_LENGTH = 41

EMOTION_NAMES = [
    "Sadness",
    "Joy",
    "Love",
    "Anger",
    "Fear",
    "Surprise"
]

EXPECTED_CLASSES = np.arange(NUM_CLASSES)


# =====================================
# 2. Reproducibility and Thread Limits
# =====================================

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

tf.keras.utils.set_random_seed(42)


# =====================================
# 3. Load Training and Validation Data
# =====================================

print("Loading datasets...")

required_files = [
    PROCESSED_DIR / "X_train.npy",
    PROCESSED_DIR / "y_train.npy",
    PROCESSED_DIR / "X_val.npy",
    PROCESSED_DIR / "y_val.npy",
    BASELINE_MODEL_PATH
]

for file_path in required_files:
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )

X_train = np.load(PROCESSED_DIR / "X_train.npy")
y_train = np.load(PROCESSED_DIR / "y_train.npy")

X_val = np.load(PROCESSED_DIR / "X_val.npy")
y_val = np.load(PROCESSED_DIR / "y_val.npy")

print("Datasets loaded successfully!")

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)


# Validate dataset dimensions

if X_train.ndim != 2 or X_val.ndim != 2:
    raise ValueError("Input datasets must be 2D arrays.")

if y_train.ndim != 1 or y_val.ndim != 1:
    raise ValueError("Label datasets must be 1D arrays.")

if X_train.shape[1] != MAX_LENGTH or X_val.shape[1] != MAX_LENGTH:
    raise ValueError(f"Sequence length must be {MAX_LENGTH}.")

if len(X_train) != len(y_train):
    raise ValueError("Training samples and labels do not match.")

if len(X_val) != len(y_val):
    raise ValueError("Validation samples and labels do not match.")

if len(X_train) == 0 or len(X_val) == 0:
    raise ValueError("Datasets must not be empty.")

if not np.isin(y_train, EXPECTED_CLASSES).all():
    raise ValueError("Training labels must be between 0 and 5.")

if not np.isin(y_val, EXPECTED_CLASSES).all():
    raise ValueError("Validation labels must be between 0 and 5.")

if not np.array_equal(np.unique(y_train), EXPECTED_CLASSES):
    raise ValueError("All six emotion classes must exist in training data.")


# =====================================
# 4. Calculate Class Weights
# =====================================

print("\nCalculating class weights...")

weights = compute_class_weight(
    class_weight="balanced",
    classes=EXPECTED_CLASSES,
    y=y_train
)

class_weights = {
    int(class_id): float(weight)
    for class_id, weight in zip(EXPECTED_CLASSES, weights)
}

print("\nClass Weights:")

for class_id, weight in class_weights.items():
    print(f"{EMOTION_NAMES[class_id]}: {weight:.4f}")


# =====================================
# 5. Load Original Model
# =====================================

print("\nLoading original model...")

baseline_model = tf.keras.models.load_model(
    BASELINE_MODEL_PATH
)

if baseline_model.input_shape[-1] != MAX_LENGTH:
    raise ValueError("Baseline model input length does not match.")

if baseline_model.output_shape[-1] != NUM_CLASSES:
    raise ValueError("Baseline model must output six classes.")

print("Original model loaded successfully!")


# =====================================
# 6. Evaluate Original Model on Validation
# =====================================

print("\nEvaluating original model on validation data...")

baseline_predictions = baseline_model.predict(
    X_val,
    verbose=1
)

baseline_y_pred = np.argmax(
    baseline_predictions,
    axis=1
)

baseline_report = classification_report(
    y_val,
    baseline_y_pred,
    labels=EXPECTED_CLASSES,
    target_names=EMOTION_NAMES,
    digits=4,
    zero_division=0
)

print("\nOriginal Model - Validation Report")
print(baseline_report)


# =====================================
# 7. Create a New Model
# =====================================

print("\nCreating a new model...")

# Clone architecture without copying trained weights
weighted_model = tf.keras.models.clone_model(
    baseline_model
)

weighted_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("New model created successfully!")


# =====================================
# 8. Train with Class Weights
# =====================================

print("\nTraining weighted model...")

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

weighted_model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=10,
    batch_size=16,
    class_weight=class_weights,
    callbacks=[early_stopping],
    verbose=1
)


# =====================================
# 9. Save New Model
# =====================================

MODEL_DIR.mkdir(parents=True, exist_ok=True)

weighted_model.save(
    WEIGHTED_MODEL_PATH
)

print("\nWeighted model saved successfully!")


# =====================================
# 10. Evaluate Weighted Model on Validation
# =====================================

print("\nEvaluating weighted model on validation data...")

weighted_predictions = weighted_model.predict(
    X_val,
    verbose=1
)

weighted_y_pred = np.argmax(
    weighted_predictions,
    axis=1
)

weighted_report = classification_report(
    y_val,
    weighted_y_pred,
    labels=EXPECTED_CLASSES,
    target_names=EMOTION_NAMES,
    digits=4,
    zero_division=0
)

print("\nWeighted Model - Validation Report")
print(weighted_report)


# =====================================
# 11. Compare Both Models
# =====================================

baseline_metrics = classification_report(
    y_val,
    baseline_y_pred,
    labels=EXPECTED_CLASSES,
    target_names=EMOTION_NAMES,
    output_dict=True,
    zero_division=0
)

weighted_metrics = classification_report(
    y_val,
    weighted_y_pred,
    labels=EXPECTED_CLASSES,
    target_names=EMOTION_NAMES,
    output_dict=True,
    zero_division=0
)

print("\nModel Comparison")
print("=" * 60)

print(
    f"{'Metric':<20}"
    f"{'Original':<20}"
    f"{'Weighted':<20}"
)

print("-" * 60)

metrics_to_compare = [
    ("Accuracy", "accuracy"),
    ("Macro Precision", "macro avg", "precision"),
    ("Macro Recall", "macro avg", "recall"),
    ("Macro F1-score", "macro avg", "f1-score"),
    ("Weighted F1-score", "weighted avg", "f1-score")
]

for item in metrics_to_compare:

    metric_name = item[0]

    if len(item) == 2:
        baseline_value = baseline_metrics[item[1]]
        weighted_value = weighted_metrics[item[1]]

    else:
        category = item[1]
        metric = item[2]

        baseline_value = baseline_metrics[category][metric]
        weighted_value = weighted_metrics[category][metric]

    print(
        f"{metric_name:<20}"
        f"{baseline_value:<20.4f}"
        f"{weighted_value:<20.4f}"
    )


# =====================================
# 12. Save Comparison Results
# =====================================

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as file:

    file.write("ORIGINAL MODEL - VALIDATION REPORT\n")
    file.write("=" * 60 + "\n")
    file.write(baseline_report)

    file.write("\n\nWEIGHTED MODEL - VALIDATION REPORT\n")
    file.write("=" * 60 + "\n")
    file.write(weighted_report)

print("\nComparison report saved successfully!")
print(f"File: {REPORT_PATH}")
