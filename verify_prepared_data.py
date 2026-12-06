import numpy as np

# Load labels
y_train = np.load("data/processed/y_train.npy")
y_val = np.load("data/processed/y_val.npy")
y_test = np.load("data/processed/y_test.npy")

# Emotion labels
emotion_names = {
    0: "Sadness",
    1: "Joy",
    2: "Love",
    3: "Anger",
    4: "Fear",
    5: "Surprise"
}

# Check each dataset
datasets = {
    "Training": y_train,
    "Validation": y_val,
    "Test": y_test
}

for dataset_name, labels in datasets.items():

    print("\n" + "=" * 35)
    print(dataset_name)
    print("=" * 35)

    unique_labels, counts = np.unique(
        labels,
        return_counts=True
    )

    for label, count in zip(unique_labels, counts):
        print(
            label,
            emotion_names.get(int(label), "Unknown"),
            ":",
            count
        )

    print("Total samples:", len(labels))

    print("Unique labels:", unique_labels)

    print("All labels valid:",
          all(label in emotion_names for label in unique_labels))
