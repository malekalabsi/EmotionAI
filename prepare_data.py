from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


# -----------------------------------
# 1. Project settings
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"

MAX_LENGTH = 41

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------
# 2. Load datasets
# -----------------------------------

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

    if df.empty:
        raise ValueError(
            f"{file_name} is empty."
        )

    if df["text"].isna().any() or df["label"].isna().any():
        raise ValueError(
            f"{file_name} contains missing values."
        )

    return df


train_df = load_dataset("training_clean.csv")
val_df = load_dataset("validation_clean.csv")
test_df = load_dataset("test_clean.csv")

# Extract texts and labels

train_texts = train_df["text"].astype(str).tolist()
val_texts = val_df["text"].astype(str).tolist()
test_texts = test_df["text"].astype(str).tolist()

y_train = train_df["label"].to_numpy()
y_val = val_df["label"].to_numpy()
y_test = test_df["label"].to_numpy()

# -----------------------------------
# 3. Create and train Tokenizer
# -----------------------------------

tokenizer = Tokenizer(oov_token="<OOV>")

tokenizer.fit_on_texts(train_texts)


# -----------------------------------
# 4. Convert texts into sequences
# -----------------------------------

train_sequences = tokenizer.texts_to_sequences(train_texts)
val_sequences = tokenizer.texts_to_sequences(val_texts)
test_sequences = tokenizer.texts_to_sequences(test_texts)


# -----------------------------------
# 5. Apply Padding
# -----------------------------------

X_train = pad_sequences(
    train_sequences,
    maxlen=MAX_LENGTH,
    padding="post",
    truncating="post"
)

X_val = pad_sequences(
    val_sequences,
    maxlen=MAX_LENGTH,
    padding="post",
    truncating="post"
)

X_test = pad_sequences(
    test_sequences,
    maxlen=MAX_LENGTH,
    padding="post",
    truncating="post"
)


# -----------------------------------
# 6. Save prepared data
# -----------------------------------

np.save(PROCESSED_DIR / "X_train.npy", X_train)
np.save(PROCESSED_DIR / "X_val.npy", X_val)
np.save(PROCESSED_DIR / "X_test.npy", X_test)

np.save(PROCESSED_DIR / "y_train.npy", y_train)
np.save(PROCESSED_DIR / "y_val.npy", y_val)
np.save(PROCESSED_DIR / "y_test.npy", y_test)


# Save Tokenizer

with open(PROCESSED_DIR / "tokenizer.pkl", "wb") as file:
    pickle.dump(tokenizer, file)


# -----------------------------------
# 7. Display results
# -----------------------------------

print("=" * 45)
print("DATA PREPARATION COMPLETED")
print("=" * 45)

print("\nDataset Shapes:")

print("X_train:", X_train.shape)
print("X_val:", X_val.shape)
print("X_test:", X_test.shape)

print("\nLabel Shapes:")

print("y_train:", y_train.shape)
print("y_val:", y_val.shape)
print("y_test:", y_test.shape)

print("\nVocabulary Size:", len(tokenizer.word_index))

print("\nMaximum Sequence Length:", MAX_LENGTH)

print("\nSample Numerical Sequence:")
print(X_train[0])

print(f"\nFiles saved successfully in {PROCESSED_DIR}")
