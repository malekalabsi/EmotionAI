
from pathlib import Path

import numpy as np


# =====================================
# 1. Configuration
# =====================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"

NUM_CLASSES = 6

EMOTION_NAMES = {
    0: "Sadness",
    1: "Joy",
    2: "Love",
    3: "Anger",
    4: "Fear",
    5: "Surprise"
}


# =====================================
# 2. Load and Validate Labels
# =====================================

def load_labels(file_name, dataset_name):

    file_path = PROCESSED_DIR / file_name

    if not file_path.is_file():
        raise FileNotFoundError(
            f"{dataset_name} labels not found: {file_path}"
        )

    labels = np.load(file_path)

    if labels.ndim != 1:
        raise ValueError(
            f"{dataset_name} labels must be a 1D array."
        )

    if len(labels) == 0:
        raise ValueError(
            f"{dataset_name} labels are empty."
        )

    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(
            f"{dataset_name} labels must contain integers."
        )

    if not np.isin(labels, range(NUM_CLASSES)).all():
        raise ValueError(
            f"{dataset_name} contains invalid emotion labels."
        )

    return labels


# =====================================
# 3. Load All Datasets
# =====================================

datasets = {
    "Training": load_labels("y_train.npy", "Training"),
    "Validation": load_labels("y_val.npy", "Validation"),
    "Test": load_labels("y_test.npy", "Test")
}


# =====================================
# 4. Analyze Class Distribution
# =====================================

print("=" * 45)
print("EMOTION CLASS DISTRIBUTION")
print("=" * 45)

for dataset_name, labels in datasets.items():

    print("\n" + "=" * 35)
    print(dataset_name)
    print("=" * 35)

    unique_labels, counts = np.unique(
        labels,
        return_counts=True
    )

    # Create a dictionary containing all class counts
    class_counts = dict(zip(unique_labels, counts))

    for label, emotion_name in EMOTION_NAMES.items():

        count = class_counts.get(label, 0)

        percentage = (count / len(labels)) * 100

        print(
            f"{emotion_name}: {count} "
            f"({percentage:.2f}%)"
        )

    print("\nTotal samples:", len(labels))

    print("Unique labels:", unique_labels)

    print("All labels valid: Yes")

    print(
        "All six classes present:",
        len(unique_labels) == NUM_CLASSES
    )

print("\nClass distribution verification completed!")
