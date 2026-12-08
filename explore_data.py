
from pathlib import Path

import pandas as pd


# =====================================
# 1. Configuration
# =====================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"

NUM_CLASSES = 6


# =====================================
# 2. Load and Validate Dataset
# =====================================

def load_dataset(file_name, dataset_name):

    file_path = DATA_DIR / file_name

    if not file_path.is_file():
        raise FileNotFoundError(
            f"{dataset_name} dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    required_columns = {"text", "label"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"{dataset_name} must contain 'text' and 'label' columns."
        )

    if df.empty:
        raise ValueError(
            f"{dataset_name} dataset is empty."
        )

    if df["text"].isnull().any():
        raise ValueError(
            f"{dataset_name} contains missing texts."
        )

    if df["label"].isnull().any():
        raise ValueError(
            f"{dataset_name} contains missing labels."
        )

    if df["text"].astype(str).str.strip().eq("").any():
        raise ValueError(
            f"{dataset_name} contains empty texts."
        )

    # Validate label values
    labels = pd.to_numeric(df["label"], errors="raise")

    if not labels.isin(range(NUM_CLASSES)).all():
        raise ValueError(
            f"{dataset_name} contains invalid labels."
        )

    # Create normalized text for comparison
    df = df.copy()

    df["_normalized_text"] = (
        df["text"].astype(str).str.strip()
    )

    return df


# =====================================
# 3. Inspect Duplicates
# =====================================

def inspect_duplicates(name, df):

    print("\n" + "=" * 50)
    print(f"Duplicate Text Analysis: {name}")
    print("=" * 50)

    # Count repeated text occurrences
    print("Repeated Text Rows:")
    print(df["_normalized_text"].duplicated().sum())

    # Find texts that have more than one label
    label_counts = (
        df.groupby("_normalized_text")["label"].nunique()
    )

    conflicting_texts = label_counts[
        label_counts > 1
    ].index

    print("\nTexts With Different Labels:")
    print(len(conflicting_texts))

    if len(conflicting_texts) > 0:

        print(
            df[df["_normalized_text"].isin(conflicting_texts)]
            [["text", "label"]]
            .sort_values("text")
            .to_string(index=False)
        )


# =====================================
# 4. Inspect Overlap Between Datasets
# =====================================

def inspect_overlap(df_a, df_b, name_a, name_b):

    print("\n" + "=" * 50)
    print(f"{name_a} vs {name_b}")
    print("=" * 50)

    # Find shared normalized texts
    overlap_texts = (
        set(df_a["_normalized_text"])
        & set(df_b["_normalized_text"])
    )

    print("Number of Shared Texts:")
    print(len(overlap_texts))

    if len(overlap_texts) > 0:

        # Get matching rows from both datasets
        rows_a = (
            df_a[
                df_a["_normalized_text"].isin(overlap_texts)
            ][["_normalized_text", "label"]]
            .drop_duplicates()
        )

        rows_b = (
            df_b[
                df_b["_normalized_text"].isin(overlap_texts)
            ][["_normalized_text", "label"]]
            .drop_duplicates()
        )

        # Compare labels for the same text
        comparison = rows_a.merge(
            rows_b,
            on="_normalized_text",
            suffixes=(f"_{name_a}", f"_{name_b}")
        )

        comparison["Same Label"] = (
            comparison[f"label_{name_a}"]
            == comparison[f"label_{name_b}"]
        )

        comparison = comparison.rename(
            columns={"_normalized_text": "Text"}
        )

        print("\nShared Texts and Their Labels:")
        print(comparison.to_string(index=False))


# =====================================
# 5. Load All Datasets
# =====================================

train_df = load_dataset(
    "training.csv",
    "Training"
)

validation_df = load_dataset(
    "validation.csv",
    "Validation"
)

test_df = load_dataset(
    "test.csv",
    "Test"
)


# =====================================
# 6. Inspect Duplicates Inside Datasets
# =====================================

inspect_duplicates("Training", train_df)

inspect_duplicates("Validation", validation_df)

inspect_duplicates("Test", test_df)


# =====================================
# 7. Inspect Overlap Between Datasets
# =====================================

inspect_overlap(
    train_df,
    validation_df,
    "Training",
    "Validation"
)

inspect_overlap(
    train_df,
    test_df,
    "Training",
    "Test"
)

inspect_overlap(
    validation_df,
    test_df,
    "Validation",
    "Test"
)
