from pathlib import Path
import pandas as pd


# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


# Load and validate original datasets
def load_dataset(file_name):

    file_path = DATA_DIR / file_name

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    required_columns = {"text", "label"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"{file_name} must contain columns: text, label"
        )

    return df


train_df = load_dataset("training.csv")
validation_df = load_dataset("validation.csv")
test_df = load_dataset("test.csv")


# Remove texts that have different labels
def remove_conflicting_labels(df, name):

    label_counts = df.groupby("text")["label"].nunique()

    conflicting_texts = label_counts[label_counts > 1].index

    cleaned_df = df[
        ~df["text"].isin(conflicting_texts)
    ].copy()

    print(f"\n{name} - Conflicting Labels:")
    print("Conflicting Texts:", len(conflicting_texts))
    print("Removed Rows:", len(df) - len(cleaned_df))

    return cleaned_df


# Step 1: Remove conflicting labels inside each dataset
train_clean = remove_conflicting_labels(train_df, "Training")
validation_clean = remove_conflicting_labels(
    validation_df, "Validation"
)
test_clean = remove_conflicting_labels(test_df, "Test")


# Step 2: Remove exact duplicate rows
def remove_duplicates(df, name):

    before = len(df)

    df = df.drop_duplicates(
        subset=["text", "label"],
        keep="first"
    ).copy()

    print(f"\n{name} - Exact Duplicates Removed:")
    print(before - len(df))

    return df


train_clean = remove_duplicates(train_clean, "Training")
validation_clean = remove_duplicates(
    validation_clean, "Validation"
)
test_clean = remove_duplicates(test_clean, "Test")


# Step 3: Keep Test independent
test_texts = set(test_clean["text"])

validation_clean = validation_clean[
    ~validation_clean["text"].isin(test_texts)
].copy()


# Step 4: Keep Validation independent from Test
# and Training independent from both
protected_texts = (
    set(test_clean["text"])
    | set(validation_clean["text"])
)

train_clean = train_clean[
    ~train_clean["text"].isin(protected_texts)
].copy()


# Step 5: Save cleaned datasets
train_clean.to_csv(DATA_DIR / "training_clean.csv", index=False)
validation_clean.to_csv(
    DATA_DIR / "validation_clean.csv", index=False
)
test_clean.to_csv(DATA_DIR / "test_clean.csv", index=False)


# Step 6: Display final results
print("\n" + "=" * 45)
print("FINAL CLEANED DATASETS")
print("=" * 45)

print("Training:", train_clean.shape)
print("Validation:", validation_clean.shape)
print("Test:", test_clean.shape)

print("\nRemaining Duplicate Texts:")

print("Training:", train_clean["text"].duplicated().sum())
print("Validation:", validation_clean["text"].duplicated().sum())
print("Test:", test_clean["text"].duplicated().sum())

print("\nRemaining Text Overlap:")

print(
    "Training & Validation:",
    len(set(train_clean["text"]) & set(validation_clean["text"]))
)

print(
    "Training & Test:",
    len(set(train_clean["text"]) & set(test_clean["text"]))
)

print(
    "Validation & Test:",
    len(set(validation_clean["text"]) & set(test_clean["text"]))
)

print("\nCleaning Completed Successfully!")
