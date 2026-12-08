
from pathlib import Path

import pandas as pd


# =====================================
# 1. Configuration
# =====================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"

MAX_LENGTH = 41


# =====================================
# 2. Dataset Analysis Function
# =====================================

def analyze_dataset(file_path, dataset_name):

    # Check whether the dataset exists
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    # Load dataset
    df = pd.read_csv(file_path)

    # Validate required column
    if "text" not in df.columns:
        raise ValueError(
            f"{dataset_name} dataset must contain a 'text' column."
        )

    # Check for empty datasets
    if df.empty:
        raise ValueError(
            f"{dataset_name} dataset is empty."
        )

    # Check for missing or empty texts
    if df["text"].isnull().any():
        raise ValueError(
            f"{dataset_name} contains missing texts."
        )

    if df["text"].astype(str).str.strip().eq("").any():
        raise ValueError(
            f"{dataset_name} contains empty texts."
        )

    # Calculate the number of words in each text
    text_lengths = df["text"].apply(
        lambda text: len(str(text).split())
    )

    # Count texts longer than MAX_LENGTH
    long_texts = text_lengths[text_lengths > MAX_LENGTH]

    # Calculate percentage
    affected_count = len(long_texts)
    total_count = len(df)

    affected_percentage = (
        affected_count / total_count
    ) * 100

    # Display results
    print("\n" + "=" * 40)
    print(dataset_name)
    print("=" * 40)

    print("Total texts:", total_count)
    print("Minimum length:", text_lengths.min())
    print("Maximum length:", text_lengths.max())
    print("Average length:", round(text_lengths.mean(), 2))
    print("Median length:", text_lengths.median())
    print("95th percentile:", text_lengths.quantile(0.95))

    print("\nTruncation Analysis")
    print(
        f"Texts longer than {MAX_LENGTH}:",
        affected_count
    )
    print(
        "Percentage affected:",
        round(affected_percentage, 2),
        "%"
    )


# =====================================
# 3. Analyze All Datasets
# =====================================

analyze_dataset(
    DATA_DIR / "training_clean.csv",
    "TRAINING"
)

analyze_dataset(
    DATA_DIR / "validation_clean.csv",
    "VALIDATION"
)

analyze_dataset(
    DATA_DIR / "test_clean.csv",
    "TEST"
)
