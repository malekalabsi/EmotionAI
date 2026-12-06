
import os

# Limit the number of threads to reduce memory usage
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report


# Limit TensorFlow threads
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

# Set random seed for reproducibility
tf.keras.utils.set_random_seed(42)


# =====================================
# 1. Load Training and Validation Data
# =====================================

print("Loading datasets...")

X_train = np.load("data/processed/X_train.npy")
y_train = np.load("data/processed/y_train.npy")

X_val = np.load("data/processed/X_val.npy")
y_val = np.load("data/processed/y_val.npy")

print("Datasets loaded successfully!")

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)


# =====================================
# 2. Calculate Class Weights
# =====================================

print("\nCalculating class weights...")

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(class_id): float(weight)
    for class_id, weight in zip(classes, weights)
}

emotion_names = [
    "Sadness",
    "Joy",
    "Love",
    "Anger",
    "Fear",
    "Surprise"
]

print("\nClass Weights:")

for class_id, weight in class_weights.items():

    print(
        f"{emotion_names[class_id]}: {weight:.4f}"
    )


# =====================================
# 3. Load Original Model
# =====================================

print("\nLoading original model...")

baseline_model = tf.keras.models.load_model(
    "models/emotion_model.keras"
)

print("Original model loaded successfully!")


# =====================================
# 4. Evaluate Original Model on Validation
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
    labels=[0, 1, 2, 3, 4, 5],
    target_names=emotion_names,
    digits=4,
    zero_division=0
)

print("\nOriginal Model - Validation Report")
print(baseline_report)


# =====================================
# 5. Create a New Model
# =====================================

print("\nCreating a new model...")

# Clone the original architecture without copying its trained weights
weighted_model = tf.keras.models.clone_model(
    baseline_model
)

# Compile the new model
weighted_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("New model created successfully!")


# =====================================
# 6. Train with Class Weights
# =====================================

print("\nTraining weighted model...")

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

history = weighted_model.fit(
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
# 7. Save New Model
# =====================================

os.makedirs("models", exist_ok=True)

weighted_model.save(
    "models/emotion_model_weighted.keras"
)

print("\nWeighted model saved successfully!")


# =====================================
# 8. Evaluate Weighted Model on Validation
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
    labels=[0, 1, 2, 3, 4, 5],
    target_names=emotion_names,
    digits=4,
    zero_division=0
)

print("\nWeighted Model - Validation Report")
print(weighted_report)


# =====================================
# 9. Compare Both Models
# =====================================

baseline_metrics = classification_report(
    y_val,
    baseline_y_pred,
    labels=[0, 1, 2, 3, 4, 5],
    target_names=emotion_names,
    output_dict=True,
    zero_division=0
)

weighted_metrics = classification_report(
    y_val,
    weighted_y_pred,
    labels=[0, 1, 2, 3, 4, 5],
    target_names=emotion_names,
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
# 10. Save Comparison Results
# =====================================

os.makedirs("reports", exist_ok=True)

with open(
    "reports/weighted_model_comparison.txt",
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
print("File: reports/weighted_model_comparison.txt")