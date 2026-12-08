# Limit numerical-library threads before importing NumPy.
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from pathlib import Path
import pickle

import numpy as np


# =====================================
# 1. Configuration
# =====================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
TOKENIZER_PATH = PROCESSED_DIR / "tokenizer.pkl"

MAX_LENGTH = 41
NUM_CLASSES = 6

CLASS_LABELS = list(range(NUM_CLASSES))


# =====================================
# 2. Validate Required Files
# =====================================

required_files = [
    PROCESSED_DIR / "X_train.npy",
    PROCESSED_DIR / "X_val.npy",
    PROCESSED_DIR / "X_test.npy",
    PROCESSED_DIR / "y_train.npy",
    PROCESSED_DIR / "y_val.npy",
    PROCESSED_DIR / "y_test.npy",
    TOKENIZER_PATH
]

for file_path in required_files:

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )


# =====================================
# 3. Load Prepared Datasets
# =====================================

X_train = np.load(PROCESSED_DIR / "X_train.npy")
X_val = np.load(PROCESSED_DIR / "X_val.npy")
X_test = np.load(PROCESSED_DIR / "X_test.npy")

y_train = np.load(PROCESSED_DIR / "y_train.npy")
y_val = np.load(PROCESSED_DIR / "y_val.npy")
y_test = np.load(PROCESSED_DIR / "y_test.npy")

with open(TOKENIZER_PATH, "rb") as file:
    tokenizer = pickle.load(file)


# =====================================
# 4. Validate Tokenizer
# =====================================

if not hasattr(tokenizer, "word_index"):
    raise ValueError(
        "Tokenizer does not contain a word_index attribute."
    )

if not isinstance(tokenizer.word_index, dict):
    raise ValueError(
        "Tokenizer word_index must be a dictionary."
    )

if not tokenizer.word_index:
    raise ValueError(
        "Tokenizer vocabulary is empty."
    )

vocab_size = len(tokenizer.word_index) + 1

token_indices = list(tokenizer.word_index.values())

if not all(
    isinstance(index, (int, np.integer)) and index > 0
    for index in token_indices
):
    raise ValueError(
        "Tokenizer contains invalid word indices."
    )


# =====================================
# 5. Check Dataset Dimensions
# =====================================

datasets = {
    "Training": (X_train, y_train),
    "Validation": (X_val, y_val),
    "Test": (X_test, y_test)
}

print("=" * 45)
print("PREPARED DATA VERIFICATION")
print("=" * 45)

for name, (features, labels) in datasets.items():

    print(f"\n{name}")

    print("X shape:", features.shape)
    print("y shape:", labels.shape)

    # Check dimensions
    if features.ndim != 2:
        raise ValueError(
            f"{name}: X must be a 2D array."
        )

    if labels.ndim != 1:
        raise ValueError(
            f"{name}: y must be a 1D array."
        )

    # Check empty datasets
    if len(features) == 0 or len(labels) == 0:
        raise ValueError(
            f"{name}: dataset is empty."
        )

    # Check matching sample counts
    if len(features) != len(labels):
        raise ValueError(
            f"{name}: X and y sample counts do not match."
        )

    # Check sequence length
    if features.shape[1] != MAX_LENGTH:
        raise ValueError(
            f"{name}: expected sequence length {MAX_LENGTH}."
        )

    # Check data types
    if not np.issubdtype(features.dtype, np.integer):
        raise ValueError(
            f"{name}: X must contain integer token indices."
        )

    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(
            f"{name}: y must contain integer labels."
        )

    # Check token indices
    if np.any(features < 0) or np.any(features >= vocab_size):
        raise ValueError(
            f"{name}: token index is outside the tokenizer vocabulary."
        )

    # Check emotion labels
    if not np.isin(labels, CLASS_LABELS).all():
        raise ValueError(
            f"{name}: found an invalid emotion label."
        )

    print("Sample counts match: Yes")
    print(f"Sequence length is {MAX_LENGTH}: Yes")
    print("Token indices are valid: Yes")
    print("Labels are valid: Yes")


# =====================================
# 6. Check Tokenizer Compatibility
# =====================================

print("\nTokenizer vocabulary size:", len(tokenizer.word_index))
print("Model embedding input size should be:", vocab_size)

print("\nAll prepared-data checks passed!")
